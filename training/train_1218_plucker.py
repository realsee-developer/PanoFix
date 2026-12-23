import argparse
from functools import partial
import os
import torch
import accelerate
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from PIL import Image
from tqdm import tqdm
from diffsynth.core import UnifiedDataset
from diffsynth.diffusion import *
from prompts import NORMAL_DEGRADED_PROMPT, SCAFFOLD_ONLY_PROMPT
from train import Flux2ImageTrainingModule, flux2_parser
from wandb_callbacks_1218 import WandbTrainer1218
from loss_denoising_plucker import FlowMatchSFTLossPlucker
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), "../../../"))
from diffsynth.models.plucker_embedding import generate_plucker_map, convert_path_to_cam

os.environ["TOKENIZERS_PARALLELISM"] = "false"

DROPPED_DEGRADED_PROMPT = (
    "Generate a high-quality panoramic image for the target camera/viewpoint. "
    "The first image is intentionally blacked out and contains no usable visual content. "
    "Ignore the first image appearance. "
    "Use the second image as the clean visual reference for texture, color, lighting, and details."
)


class Flux2ImageTrainingModulePlucker(Flux2ImageTrainingModule):
    """1218 training entry with plucker residual fusion before single-stream blocks."""

    def __init__(
        self,
        *args,
        use_plucker=True,
        use_cue_adapter=True,
        plucker_adapter_dim=128,
        cue_adapter_dim=256,
        cue_adapter_blocks=[15, 30, 45],
        degrade_drop_prob=0.0,
        reference_drop_prob=0.1,
        **kwargs
    ):
        if not 0 <= reference_drop_prob <= 1 or not 0 <= degrade_drop_prob <= 1:
            raise ValueError("Dropout probabilities must be between 0 and 1")
        kwargs.setdefault("use_pixel_loss", True)
        super().__init__(*args, **kwargs)
        self.reference_drop_prob = reference_drop_prob
        self.use_plucker = use_plucker
        self.degrade_drop_prob = degrade_drop_prob
        self.task_to_loss["sft"] = self._loss_fn
        self.task_to_loss["sft:train"] = self._loss_fn
        if self.use_pixel_loss and self.use_gradient_checkpointing and self.pipe.vae is not None:
            # Preserve gradients through the frozen decoder without retaining all 2K activations.
            decoder = self.pipe.vae.decoder
            decoder.gradient_checkpointing = True
            decoder._gradient_checkpointing_func = partial(checkpoint, use_reentrant=False)
        if self.use_plucker:
            self.pipe.dit.enable_plucker_residual_adapters(
                plucker_dim=6,
                adapter_dim=plucker_adapter_dim,
            )
            self.pipe.dit.plucker_residual_adapters.to(
                device=self.pipe.device,
                dtype=self.pipe.torch_dtype,
            )
            for param in self.pipe.dit.plucker_residual_adapters.parameters():
                param.requires_grad = True

        # Enable cue adapter
        self.use_cue_adapter = use_cue_adapter
        if self.use_cue_adapter:
            self.pipe.dit.enable_cue_adapters(
                adapter_dim=cue_adapter_dim,
                block_indices=cue_adapter_blocks
            )
            self.pipe.dit.cue_adapters.to(
                device=self.pipe.device,
                dtype=self.pipe.torch_dtype,
            )
            for param in self.pipe.dit.cue_adapters.parameters():
                param.requires_grad = True

    def _loss_fn(self, pipe, inputs_shared, inputs_posi, inputs_nega):
        return FlowMatchSFTLossPlucker(
            pipe,
            **inputs_shared,
            **inputs_posi,
        )

    def get_edit_image_embedder(self):
        for unit in self.pipe.units:
            if unit.__class__.__name__ == "Flux2Unit_EditImageEmbedder":
                return unit
        raise RuntimeError("Flux2Unit_EditImageEmbedder not found in pipeline units")

    def build_single_plucker_tokens(self, raw_path, height, width):
        if raw_path is None:
            return None
        if not os.path.isabs(raw_path):
            raw_path = os.path.join("/datasets", raw_path)
        cam_path = convert_path_to_cam(raw_path)
        plucker_map = generate_plucker_map(cam_path, H=height, W=width)
        plucker_map = plucker_map.permute(2, 0, 1).unsqueeze(0).to(
            device=self.pipe.device,
            dtype=self.pipe.torch_dtype,
        )
        plucker_latents = F.interpolate(
            plucker_map,
            size=(height // 16, width // 16),
            mode="bilinear",
            align_corners=False,
        )
        return plucker_latents.flatten(2).transpose(1, 2)

    def build_plucker_image_tokens(self, data, edit_images):
        if not self.use_plucker:
            return None

        raw_paths = data.get("edit_image_raw_paths")
        if raw_paths is None:
            return None
        if not isinstance(raw_paths, (list, tuple)):
            raw_paths = [raw_paths]
        if len(raw_paths) != len(edit_images):
            raise ValueError(
                f"edit_image_raw_paths count {len(raw_paths)} does not match edit_images count {len(edit_images)}"
            )

        all_tokens = []

        degraded_raw_path = raw_paths[0]
        input_tokens = self.build_single_plucker_tokens(
            degraded_raw_path,
            data["image"].size[1],
            data["image"].size[0],
        )
        if input_tokens is not None:
            all_tokens.append(input_tokens)

        edit_embedder = self.get_edit_image_embedder()
        for i, (image, raw_path) in enumerate(zip(edit_images, raw_paths)):
            resized_image = edit_embedder.edit_image_auto_resize(
                image, preserve_extent=self.use_cue_adapter and i == 0
            )
            width, height = resized_image.size
            tokens = self.build_single_plucker_tokens(raw_path, height, width)
            if tokens is not None:
                all_tokens.append(tokens)

        if len(all_tokens) == 0:
            return None
        return torch.cat(all_tokens, dim=1)

    def get_pipeline_inputs(self, data):
        images = data["edit_image"]
        edit_images = list(images) if isinstance(images, (list, tuple)) else [images]
        if len(edit_images) not in (1, 2):
            raise ValueError("Expected a degraded panorama and an optional reference")

        # Drop the entire reference stream before VAE encoding and ray construction.
        if (self.training and len(edit_images) == 2 and self.reference_drop_prob > 0
                and torch.rand(()) < self.reference_drop_prob):
            edit_images = edit_images[:1]
            if isinstance(data.get("edit_image_raw_paths"), (tuple, list)):
                data = dict(data, edit_image_raw_paths=data["edit_image_raw_paths"][:1])

        prompt = SCAFFOLD_ONLY_PROMPT if len(edit_images) == 1 else NORMAL_DEGRADED_PROMPT
        # Optional scaffold ablation only when a reference is available.
        if (self.training and len(edit_images) == 2 and self.degrade_drop_prob > 0
                and torch.rand(()) < self.degrade_drop_prob):
            prompt = DROPPED_DEGRADED_PROMPT
            edit_images[0] = Image.new(edit_images[0].mode, edit_images[0].size, color=0)

        inputs_posi = {"prompt": prompt}
        inputs_nega = {"negative_prompt": ""}
        inputs_shared = {
            "input_image": data["image"],
            "edit_image": edit_images,
            "height": data["image"].size[1],
            "width": data["image"].size[0],
            "embedded_guidance": 1.0,
            "cfg_scale": 1,
            "rand_device": self.pipe.device,
            "use_gradient_checkpointing": self.use_gradient_checkpointing,
            "use_gradient_checkpointing_offload": self.use_gradient_checkpointing_offload,
            "use_pixel_loss": self.use_pixel_loss,
            "pixel_loss_weight": self.pixel_loss_weight,
            "lpips_weight": self.lpips_weight,
        }
        if self.use_plucker:
            inputs_shared["plucker_image_tokens"] = self.build_plucker_image_tokens(data, edit_images)
        return inputs_shared, inputs_posi, inputs_nega


def flux2_parser_plucker():
    parser = flux2_parser()
    parser.add_argument("--eval_metadata_path", type=str, default=None)
    parser.add_argument("--viz_interval", type=int, default=200)
    parser.add_argument("--eval_num_samples", type=int, default=50)
    parser.add_argument("--eval_viz_num", type=int, default=10)
    parser.add_argument("--num_inference_steps", type=int, default=4)
    parser.add_argument("--wandb_run_name", type=str, default=None)
    parser.add_argument("--start_epoch", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use_pixel_loss", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--pixel_loss_weight", type=float, default=0.1)
    parser.add_argument("--lpips_weight", type=float, default=0.1)
    parser.add_argument("--use_plucker", action="store_true", help="Enable plucker residual fusion before single-stream blocks.")
    parser.add_argument("--plucker_adapter_dim", type=int, default=128, help="Hidden width of the plucker residual adapter MLP.")
    parser.add_argument("--reference_drop_prob", type=float, default=0.1, help="Training probability of omitting the reference panorama and its rays.")
    parser.add_argument("--degrade_drop_prob", type=float, default=0.0, help="Probability of replacing the degraded edit image with a black image during training.")
    parser.add_argument(
        "--plucker_latent_channels",
        type=int,
        default=None,
        help="Deprecated alias for --plucker_adapter_dim. Kept for backward compatibility with existing scripts.",
    )
    parser.add_argument("--use_cue_adapter", action="store_true", help="Enable cue adapter.")
    parser.add_argument("--cue_adapter_dim", type=int, default=256, help="Cue adapter hidden dimension.")
    parser.add_argument("--cue_adapter_blocks", type=int, nargs="+", default=[15, 30, 45], help="Block indices to apply cue adapter.")
    return parser


def launch_training_task_1218(accelerator, dataset, model, trainer, args):
    from diffsynth.diffusion.runner import get_optimizer_class, initialize_deepspeed_gradient_checkpointing
    from diffsynth.core import OffloadTrainingManager

    optimizer_class = get_optimizer_class(args.customized_optimizer)
    optimizer = optimizer_class(model.trainable_modules(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0)
    dataloader = torch.utils.data.DataLoader(dataset, shuffle=True, collate_fn=lambda x: x[0], num_workers=args.dataset_num_workers)

    if args.enable_model_cpu_offload:
        optimizer, dataloader, scheduler = accelerator.prepare(optimizer, dataloader, scheduler)
        model.pipe.device = accelerator.device
        offload_manager = OffloadTrainingManager(model, accelerator.device, args.enable_optimizer_cpu_offload, args.cpu_offload_split_threshold)
    else:
        model.to(device=accelerator.device)
        model, optimizer, dataloader, scheduler = accelerator.prepare(model, optimizer, dataloader, scheduler)

    initialize_deepspeed_gradient_checkpointing(accelerator)
    for epoch_id in range(args.start_epoch, args.start_epoch + args.num_epochs):
        for data in tqdm(dataloader):
            with accelerator.accumulate(model):
                loss = model(data) if not dataset.load_from_cache else model({}, inputs=data)
                accelerator.backward(loss)
                if args.enable_model_cpu_offload:
                    offload_manager.after_backward()
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                trainer.on_step_end(accelerator, model, loss=loss, save_steps=args.save_steps, learning_rate=optimizer.param_groups[0]["lr"])
        if args.save_steps is None:
            trainer.on_epoch_end(accelerator, model, epoch_id)
    trainer.on_training_end(accelerator, model, save_steps=args.save_steps)


if __name__ == "__main__":
    parser = flux2_parser_plucker()
    args = parser.parse_args()
    if args.plucker_latent_channels is not None:
        args.plucker_adapter_dim = args.plucker_latent_channels
    if not args.enable_wandb_log:
        raise ValueError("train_1218_plucker.py requires --enable_wandb_log")
    if args.eval_metadata_path is None:
        raise ValueError("train_1218_plucker.py requires --eval_metadata_path")

    accelerator = accelerate.Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        kwargs_handlers=[accelerate.DistributedDataParallelKwargs(find_unused_parameters=args.find_unused_parameters)],
    )
    accelerate.utils.set_seed(args.seed)

    class DatasetWithPaths(UnifiedDataset):
        def __getitem__(self, data_id):
            data = super().__getitem__(data_id)
            raw_data = self.data[data_id % len(self.data)]
            if "edit_image" in raw_data:
                data["edit_image_raw_paths"] = raw_data["edit_image"]
            return data

    dataset = DatasetWithPaths(
        base_path=args.dataset_base_path,
        metadata_path=args.dataset_metadata_path,
        repeat=args.dataset_repeat,
        data_file_keys=args.data_file_keys.split(","),
        main_data_operator=UnifiedDataset.default_image_operator(
            base_path=args.dataset_base_path,
            max_pixels=args.max_pixels,
            height=args.height,
            width=args.width,
            height_division_factor=16,
            width_division_factor=16,
        ),
    )
    model = Flux2ImageTrainingModulePlucker(
        model_paths=args.model_paths,
        model_id_with_origin_paths=args.model_id_with_origin_paths,
        tokenizer_path=args.tokenizer_path,
        trainable_models=args.trainable_models,
        lora_base_model=args.lora_base_model,
        lora_target_modules=args.lora_target_modules,
        lora_rank=args.lora_rank,
        lora_checkpoint=args.lora_checkpoint,
        preset_lora_path=args.preset_lora_path,
        preset_lora_model=args.preset_lora_model,
        use_gradient_checkpointing=args.use_gradient_checkpointing,
        use_gradient_checkpointing_offload=args.use_gradient_checkpointing_offload,
        extra_inputs=args.extra_inputs,
        fp8_models=args.fp8_models,
        offload_models=args.offload_models,
        template_model_id_or_path=args.template_model_id_or_path,
        resume_from_checkpoint=args.resume_from_checkpoint,
        remove_prefix_in_ckpt=args.remove_prefix_in_ckpt,
        enable_lora_hot_loading=args.enable_lora_hot_loading,
        task=args.task,
        device="cpu" if (args.initialize_model_on_cpu or args.enable_model_cpu_offload) else accelerator.device,
        use_pixel_loss=args.use_pixel_loss,
        pixel_loss_weight=args.pixel_loss_weight,
        lpips_weight=args.lpips_weight,
        use_plucker=args.use_plucker,
        plucker_adapter_dim=args.plucker_adapter_dim,
        degrade_drop_prob=args.degrade_drop_prob,
        reference_drop_prob=args.reference_drop_prob,
        use_cue_adapter=args.use_cue_adapter,
        cue_adapter_dim=args.cue_adapter_dim,
        cue_adapter_blocks=args.cue_adapter_blocks,
    )
    trainer = WandbTrainer1218(
        output_path=args.output_path,
        remove_prefix_in_ckpt=args.remove_prefix_in_ckpt,
        wandb_project=args.wandb_project,
        wandb_run_name=args.wandb_run_name,
        eval_metadata_path=args.eval_metadata_path,
        dataset_base_path=args.dataset_base_path,
        data_file_keys=args.data_file_keys,
        height=args.height,
        width=args.width,
        max_pixels=args.max_pixels,
        viz_interval=args.viz_interval,
        eval_num_samples=args.eval_num_samples,
        eval_viz_num=args.eval_viz_num,
        num_inference_steps=args.num_inference_steps,
        train_dataset=dataset,
        seed=args.seed,
    )
    launch_training_task_1218(accelerator, dataset, model, trainer, args=args)
