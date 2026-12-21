# Adapted for the PanoFix distribution of DiffSynth-Studio.
import os, json, torch, importlib, tempfile, time, sys
from tqdm import tqdm
from accelerate import Accelerator
from .training_module import DiffusionTrainingModule
from .logger import ModelLogger
from .training_state import TrainingState
from diffsynth.utils import cache_startup_trace
from diffsynth.core import OffloadTrainingManager


def collate_first(batch):
    """Return the single item used by diffusion training's batch-size-one loaders."""
    return batch[0]


def collate_cache_batch(batch):
    return batch


class CacheTqdmLogStream:
    """Preserve every tqdm refresh when cloud logs only collect newline-delimited output."""
    encoding = "utf-8"

    def write(self, text):
        text = text.replace("\r", "").replace("\x1b[A", "").strip("\n")
        if text:
            sys.stdout.write(text + "\n")

    def flush(self):
        sys.stdout.flush()


def dataset_dataloader_kwargs(dataset, num_workers):
    context = getattr(dataset, "multiprocessing_context", None)
    if context is None or num_workers == 0:
        return {}
    return {"multiprocessing_context": context}


def cache_file_name(data, cache_file_key):
    """Return a stable cache filename from a dataset field.

    Generic datasets keep the legacy rank/local-index layout by leaving
    ``cache_file_key`` unset.  Datasets with a stable identifier (for example
    a ``clip_id``) can use that identifier directly, making cache files
    independent of the distributed world size.
    """
    value = data.get(cache_file_key)
    if not isinstance(value, str) or not value:
        raise ValueError(
            f"Cache filename field {cache_file_key!r} must be a non-empty string, "
            f"got {value!r}"
        )
    if value in (".", "..") or os.path.basename(value) != value or "\\" in value:
        raise ValueError(f"Unsafe cache filename field {cache_file_key!r}: {value!r}")
    return f"{value}.pth"


def atomic_torch_save(data, save_path):
    """Write a cache entry atomically so concurrent readers never see a partial file."""
    folder = os.path.dirname(save_path)
    os.makedirs(folder, exist_ok=True)
    file_descriptor, temporary_path = tempfile.mkstemp(
        prefix=f".{os.path.basename(save_path)}.", suffix=".tmp", dir=folder
    )
    os.close(file_descriptor)
    try:
        torch.save(data, temporary_path)
        os.replace(temporary_path, save_path)
    finally:
        if os.path.exists(temporary_path):
            os.unlink(temporary_path)


def get_optimizer_class(customized_optimizer=None):
    if customized_optimizer is None:
        return torch.optim.AdamW
    else:
        module_name, class_name = customized_optimizer.rsplit(".", 1)
        module = importlib.import_module(module_name)
        print(f"Customized opimizer `{customized_optimizer}` imported.")
        return getattr(module, class_name)


def save_training_args(args):
    output_path = getattr(args, "output_path", None) if args is not None else None
    if output_path is None:
        return
    try:
        os.makedirs(args.output_path, exist_ok=True)
        save_path = os.path.join(args.output_path, "training_args.json")
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(vars(args), f, indent=4, ensure_ascii=False, default=str)
        print(f"Training arguments saved to `{save_path}`.")
    except Exception as e:
        print(f"Warning: failed to save training arguments: {e}")


def exclude_quantized_params_from_ddp_sync(accelerator: Accelerator, model: DiffusionTrainingModule):
    """DDP broadcasts every parameter when it is constructed, but a quantized weight backed by a
    tensor subclass cannot be flattened into a broadcast bucket. Such weights are frozen and every
    rank loads them from the same checkpoint, so let DDP skip them."""
    try:
        from torch.utils._python_dispatch import is_traceable_wrapper_subclass
        quant_configs = [module.quantize_config for module in model.modules() if getattr(module, "quantize_config", None) is not None]
        ignored = [
            f"{name}.weight" for name, module in model.named_modules()
            if any(quantize.is_quantized_linear(module) for quantize in quant_configs)
            and not module.weight.requires_grad and is_traceable_wrapper_subclass(module.weight)
        ]
        if len(ignored) > 0:
            model._ddp_params_and_buffers_to_ignore = ignored
            if accelerator.is_main_process:
                print(f"{len(ignored)} quantized weights are excluded from DDP state synchronization.")
    except Exception as e:
        print(f"Warning: failed to exclude quantized weights from DDP state synchronization: {e}")


def launch_training_task(
    accelerator: Accelerator,
    dataset: torch.utils.data.Dataset,
    model: DiffusionTrainingModule,
    model_logger: ModelLogger,
    learning_rate: float = 1e-5,
    weight_decay: float = 1e-2,
    num_workers: int = 1,
    save_steps: int = None,
    num_epochs: int = 1,
    enable_model_cpu_offload: bool = False,
    enable_optimizer_cpu_offload: bool = False,
    cpu_offload_split_threshold: int = None,
    customized_optimizer: str = None,
    args = None,
    **kwargs,
):
    if args is not None:
        learning_rate = args.learning_rate
        weight_decay = args.weight_decay
        num_workers = args.dataset_num_workers
        save_steps = args.save_steps
        num_epochs = args.num_epochs
        enable_model_cpu_offload = args.enable_model_cpu_offload
        enable_optimizer_cpu_offload = args.enable_optimizer_cpu_offload
        cpu_offload_split_threshold = args.cpu_offload_split_threshold
        customized_optimizer = args.customized_optimizer

    if accelerator.is_main_process:
        save_training_args(args)

    optimizer_class = get_optimizer_class(customized_optimizer)
    if getattr(args, "save_training_state", False) or getattr(args, "resume_training_state", None):
        if hasattr(dataset, "cached_data"):
            dataset.cached_data.sort()
    optimizer = optimizer_class(model.trainable_modules(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer)
    data_generator = torch.Generator()
    data_seed = getattr(args, "training_data_seed", 1234)
    data_generator.manual_seed(data_seed)
    dataloader = torch.utils.data.DataLoader(
        dataset,
        shuffle=True,
        generator=data_generator,
        collate_fn=collate_first,
        num_workers=num_workers,
        **dataset_dataloader_kwargs(dataset, num_workers),
    )

    if enable_model_cpu_offload:
        optimizer, dataloader, scheduler = accelerator.prepare(optimizer, dataloader, scheduler)
        model.pipe.device = accelerator.device
        offload_manager = OffloadTrainingManager(model, accelerator.device, enable_optimizer_cpu_offload, cpu_offload_split_threshold)
    else:
        # DeepSpeed ZeRO-3 must receive the CPU-initialized model before any
        # whole-model CUDA transfer; moving a 60+ GiB H3 DiT onto each L20 first
        # defeats parameter partitioning and OOMs before prepare() can shard it.
        if getattr(accelerator.state, "deepspeed_plugin", None) is None:
            model.to(device=accelerator.device)
        else:
            # Keep parameters on CPU for ZeRO-3 initialization, but record the
            # actual compute device.  Training modules use pipe.device to move
            # cached inputs and create timestep tensors inside forward().
            model.pipe.device = accelerator.device
        exclude_quantized_params_from_ddp_sync(accelerator, model)
        model, optimizer, dataloader, scheduler = accelerator.prepare(model, optimizer, dataloader, scheduler)

    initialize_deepspeed_gradient_checkpointing(accelerator)
    training_state = None
    if getattr(args, "save_training_state", False) or getattr(args, "resume_training_state", None):
        training_state = TrainingState(accelerator, optimizer, scheduler, model_logger, args, dataset)
        model_logger.training_state_saver = training_state.save
        if getattr(args, "resume_training_state", None):
            training_state.load(args.resume_training_state)
            if training_state.progress["epoch"] >= num_epochs:
                if accelerator.is_main_process:
                    print("Saved training state has already completed the requested epochs.", flush=True)
                return
    if getattr(args, "save_at_step_zero", False) and not getattr(args, "resume_training_state", None):
        model_logger.save_model(accelerator, model, "step-0.safetensors")
        ready_marker = getattr(args, "step_zero_ready_marker", None)
        if ready_marker is not None and accelerator.is_main_process:
            ready_marker_dir = os.path.dirname(ready_marker)
            if ready_marker_dir:
                os.makedirs(ready_marker_dir, exist_ok=True)
            with open(ready_marker, "w", encoding="utf-8"):
                pass
        accelerator.wait_for_everyone()

    step_zero_eval_marker = getattr(args, "step_zero_eval_marker", None)
    if step_zero_eval_marker is not None and not getattr(args, "resume_training_state", None):
        failed_marker = getattr(args, "step_zero_eval_failed_marker", None)
        timeout = getattr(args, "step_zero_eval_timeout", 14400)
        if accelerator.is_main_process:
            print(
                f"Waiting for step-0 eval before training: {step_zero_eval_marker}",
                flush=True,
            )
        deadline = time.monotonic() + timeout
        while not os.path.isfile(step_zero_eval_marker):
            if failed_marker is not None and os.path.isfile(failed_marker):
                raise RuntimeError(f"Step-0 eval failed; marker: {failed_marker}")
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Step-0 eval did not finish within {timeout} seconds: {step_zero_eval_marker}"
                )
            time.sleep(2)
        if accelerator.is_main_process:
            print("STEP0_EVAL_VERIFIED; starting optimizer step 1.", flush=True)
        accelerator.wait_for_everyone()

    start_epoch = training_state.progress["epoch"] if training_state else 0
    start_batch = training_state.progress["next_batch"] if training_state else 0
    for epoch_id in range(start_epoch, num_epochs):
        data_generator.manual_seed(data_seed + epoch_id)
        if hasattr(dataloader, "set_epoch"):
            dataloader.set_epoch(epoch_id)
        skipped = start_batch if epoch_id == start_epoch else 0
        epoch_loader = accelerator.skip_first_batches(dataloader, skipped) if skipped else dataloader
        for batch_id, data in enumerate(tqdm(epoch_loader, disable=not accelerator.is_local_main_process, dynamic_ncols=True), start=skipped):
            if training_state:
                training_state.restore_rng()
            with accelerator.accumulate(model):
                if dataset.load_from_cache:
                    loss = model({}, inputs=data)
                else:
                    loss = model(data)
                accelerator.backward(loss)
                if enable_model_cpu_offload:
                    offload_manager.after_backward()
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                if training_state:
                    end_of_epoch = batch_id + 1 == len(dataloader)
                    training_state.progress.update(
                        epoch=epoch_id + 1 if end_of_epoch else epoch_id,
                        next_batch=0 if end_of_epoch else batch_id + 1,
                    )
                if accelerator.sync_gradients:
                    model_logger.on_step_end(accelerator, model, save_steps, loss=loss)
        if save_steps is None:
            model_logger.on_epoch_end(accelerator, model, epoch_id)

    model_logger.on_training_end(accelerator, model, save_steps)


def launch_data_process_task(
    accelerator: Accelerator,
    dataset: torch.utils.data.Dataset,
    model: DiffusionTrainingModule,
    model_logger: ModelLogger,
    num_workers: int = 8,
    args = None,
    **kwargs,
):
    if args is not None:
        num_workers = args.dataset_num_workers
        enable_model_cpu_offload = args.enable_model_cpu_offload
        enable_optimizer_cpu_offload = args.enable_optimizer_cpu_offload
        cpu_offload_split_threshold = args.cpu_offload_split_threshold
        input_cache_path = getattr(args, "input_cache_path", None)
        cache_file_key = getattr(args, "cache_file_key", None)
        skip_existing_cache = getattr(args, "skip_existing_cache", False)
    else:
        input_cache_path = None
        cache_file_key = None
        skip_existing_cache = False
    cache_batch_size = getattr(args, "cache_batch_size", 1)
    cache_startup_trace.start(model_logger.output_path, accelerator)
    if cache_batch_size > 1 and (not cache_file_key or input_cache_path is not None):
        raise ValueError("Batched text caching requires clip-keyed output and no preceding-stage cache")
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=cache_batch_size,
        shuffle=False,
        collate_fn=collate_cache_batch if cache_batch_size > 1 else collate_first,
        num_workers=num_workers,
        **dataset_dataloader_kwargs(dataset, num_workers),
    )
    with cache_startup_trace.phase("accelerator_prepare"):
        if enable_model_cpu_offload:
            dataloader = accelerator.prepare(dataloader)
            offload_manager = OffloadTrainingManager(model, accelerator.device, enable_optimizer_cpu_offload, cpu_offload_split_threshold)
            model.pipe.device = accelerator.device
        else:
            model.to(device=accelerator.device)
            exclude_quantized_params_from_ddp_sync(accelerator, model)
            model, dataloader = accelerator.prepare(model, dataloader)
    
    stage = "text" if getattr(args, "task", "") == "sft:text:data_process" else "cache"
    interactive_progress = sys.stdout.isatty()
    progress = tqdm(
        total=len(dataloader),
        desc=f"{stage} GPU{accelerator.local_process_index} rank{accelerator.process_index} B{cache_batch_size}",
        position=accelerator.local_process_index if interactive_progress else 0,
        file=sys.stdout if interactive_progress else CacheTqdmLogStream(),
        disable=False, dynamic_ncols=False, ncols=150,
        mininterval=0, miniters=1, unit="batch", leave=True,
    )
    written_items = 0

    def advance_progress(written):
        nonlocal written_items
        written_items += written
        peak = (torch.cuda.max_memory_allocated(accelerator.device) / 2**30
                if accelerator.device.type == "cuda" else 0)
        progress.set_postfix(written=written_items, peak_GiB=f"{peak:.1f}", refresh=False)
        progress.update(1)

    for data_id, data in enumerate(cache_startup_trace.batches(dataloader)):
        with accelerator.accumulate(model):
            with torch.no_grad():
                if cache_batch_size > 1:
                    pending, paths = [], []
                    os.makedirs(model_logger.output_path, exist_ok=True)
                    for item in data:
                        path = os.path.join(model_logger.output_path, cache_file_name(item, cache_file_key))
                        if skip_existing_cache and os.path.isfile(path):
                            continue
                        pending.append(item)
                        paths.append(path)
                    if not pending:
                        advance_progress(0)
                        continue
                    with cache_startup_trace.phase("model_forward"):
                        outputs = model(pending)
                    if len(outputs) != len(paths):
                        raise RuntimeError("Batched cache output count does not match input count")
                    with cache_startup_trace.phase("copy_to_cpu_and_save"):
                        for output, path in zip(outputs, paths):
                            atomic_torch_save(model.transfer_data_to_device(output, "cpu"), path)
                    cache_startup_trace.finish(saved=True)
                    del outputs
                    if enable_model_cpu_offload:
                        offload_manager.after_backward()
                    advance_progress(len(paths))
                    continue
                if cache_file_key is None:
                    folder = os.path.join(model_logger.output_path, str(accelerator.process_index))
                    file_name = f"{data_id}.pth"
                else:
                    folder = model_logger.output_path
                    file_name = cache_file_name(data, cache_file_key)
                os.makedirs(folder, exist_ok=True)
                save_path = os.path.join(folder, file_name)
                if skip_existing_cache and os.path.isfile(save_path):
                    advance_progress(0)
                    continue
                if input_cache_path is not None:
                    if cache_file_key is None:
                        input_path = os.path.join(input_cache_path, str(accelerator.process_index), f"{data_id}.pth")
                    else:
                        input_path = os.path.join(input_cache_path, file_name)
                    if not os.path.isfile(input_path):
                        raise FileNotFoundError(
                            f"Missing preceding-stage cache {input_path}."
                        )
                    data["_input_cache"] = torch.load(input_path, map_location="cpu", weights_only=False)
                with cache_startup_trace.phase("model_forward"):
                    data = model(data)
                with cache_startup_trace.phase("copy_to_cpu_and_save"):
                    data = model.transfer_data_to_device(data, "cpu")
                    atomic_torch_save(data, save_path)
                cache_startup_trace.finish(saved=True)
                if enable_model_cpu_offload:
                    offload_manager.after_backward()
                advance_progress(1)
    progress.close()
    # Every node must finish text caches before any node starts the video stage.
    accelerator.wait_for_everyone()

def initialize_deepspeed_gradient_checkpointing(accelerator: Accelerator):
    if getattr(accelerator.state, "deepspeed_plugin", None) is not None:
        ds_config = accelerator.state.deepspeed_plugin.deepspeed_config
        if "activation_checkpointing" in ds_config:
            import deepspeed
            act_config = ds_config["activation_checkpointing"]
            deepspeed.checkpointing.configure(
                mpu_=None, 
                partition_activations=act_config.get("partition_activations", False),
                checkpoint_in_cpu=act_config.get("cpu_checkpointing", False),
                contiguous_checkpointing=act_config.get("contiguous_memory_optimization", False)
            )
            if accelerator.is_main_process:
                print("DeepSpeed activation checkpointing is enabled.")
        else:
            print("Do not find activation_checkpointing config in deepspeed config, skip initializing deepspeed gradient checkpointing.")
