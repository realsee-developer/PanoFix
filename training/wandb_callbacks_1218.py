import os
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image, ImageDraw
from accelerate import Accelerator
from diffsynth.core import UnifiedDataset
from diffsynth.diffusion.training_module import DiffusionTrainingModule
from diffsynth.metrics.lpips import LPIPSMetric


def _to_scalar(value):
    if isinstance(value, torch.Tensor):
        return value.detach().float().item()
    return float(value)


def _pil_to_tensor(image: Image.Image) -> torch.Tensor:
    return TF.to_tensor(image.convert("RGB"))


def compute_l2_loss(image_a: Image.Image, image_b: Image.Image) -> float:
    tensor_a = _pil_to_tensor(image_a)
    tensor_b = _pil_to_tensor(image_b)
    if tensor_a.shape != tensor_b.shape:
        tensor_b = TF.resize(tensor_b, tensor_a.shape[-2:])
    return F.mse_loss(tensor_a, tensor_b).item()


def make_comparison_grid(
    input_image: Image.Image,
    gt_image: Image.Image,
    ref_image: Image.Image,
    output_image: Image.Image,
) -> Image.Image:
    target_size = gt_image.size
    images = [
        ("Input", input_image),
        ("GT", gt_image),
        ("Ref", ref_image),
        ("Output", output_image),
    ]
    resized = []
    for label, image in images:
        resized.append((label, image.convert("RGB").resize(target_size, Image.BILINEAR)))

    tile_w, tile_h = target_size
    label_h = 28
    grid = Image.new("RGB", (tile_w * 2, (tile_h + label_h) * 2), color=(32, 32, 32))
    draw = ImageDraw.Draw(grid)
    positions = [(0, 0), (tile_w, 0), (0, tile_h + label_h), (tile_w, tile_h + label_h)]
    for (label, image), (x, y) in zip(resized, positions):
        draw.rectangle((x, y, x + tile_w, y + label_h), fill=(48, 48, 48))
        draw.text((x + 8, y + 6), label, fill=(255, 255, 255))
        grid.paste(image, (x, y + label_h))
    return grid


class WandbTrainer1218:
    def __init__(
        self,
        output_path: str,
        remove_prefix_in_ckpt: str,
        wandb_project: str,
        wandb_run_name: str = None,
        eval_metadata_path: str = None,
        dataset_base_path: str = "/",
        data_file_keys: str = "image,edit_image",
        height: int = 512,
        width: int = 1024,
        max_pixels: int = 1048576,
        viz_interval: int = 200,
        eval_num_samples: int = 50,
        eval_viz_num: int = 10,
        num_inference_steps: int = 4,
        train_dataset: torch.utils.data.Dataset = None,
    ):
        import wandb

        self.wandb = wandb
        self.output_path = output_path
        self.remove_prefix_in_ckpt = remove_prefix_in_ckpt
        self.viz_interval = viz_interval
        self.eval_num_samples = eval_num_samples
        self.eval_viz_num = eval_viz_num
        self.num_inference_steps = num_inference_steps
        self.height = height
        self.width = width
        self.num_steps = 0
        self.loss_history = []
        self.lpips_metric = None
        self.train_dataset = train_dataset

        self.run = self.wandb.init(
            project=os.environ.get("WANDB_PROJECT", wandb_project),
            name=wandb_run_name,
            dir=os.path.join(output_path, "wandb_log"),
            config={
                "viz_interval": viz_interval,
                "eval_num_samples": eval_num_samples,
                "eval_viz_num": eval_viz_num,
                "num_inference_steps": num_inference_steps,
                "height": height,
                "width": width,
            },
        )
        print(f"WandB enabled. Project: {self.run.project}, run: {self.run.name}")

        image_operator = UnifiedDataset.default_image_operator(
            base_path=dataset_base_path,
            max_pixels=max_pixels,
            height=height,
            width=width,
            height_division_factor=16,
            width_division_factor=16,
        )
        if eval_metadata_path is not None:
            class DatasetWithPaths(UnifiedDataset):
                def __getitem__(self, data_id):
                    data = super().__getitem__(data_id)
                    raw_data = self.data[data_id % len(self.data)]
                    if "edit_image" in raw_data:
                        data["edit_image_raw_paths"] = raw_data["edit_image"]
                    return data

            self.eval_dataset = DatasetWithPaths(
                base_path=dataset_base_path,
                metadata_path=eval_metadata_path,
                repeat=1,
                data_file_keys=data_file_keys.split(","),
                main_data_operator=image_operator,
                max_data_items=eval_num_samples,
            )
        else:
            self.eval_dataset = None

    def _get_lpips_metric(self, device):
        if self.lpips_metric is None:
            self.lpips_metric = LPIPSMetric.from_pretrained(device=device)
        return self.lpips_metric

    def _restore_training_scheduler(self, pipe):
        pipe.scheduler.set_timesteps(1000, training=True)

    @torch.no_grad()
    def _run_inference(self, model: DiffusionTrainingModule, data: dict) -> Image.Image:
        pipe = model.pipe
        was_training = pipe.dit.training
        pipe.dit.eval()
        pipe.scheduler.set_timesteps(self.num_inference_steps)

        edit_image = data["edit_image"]
        if not isinstance(edit_image, list):
            edit_image = [edit_image]

        inputs_posi = {
            "prompt": data.get("prompt", "remove the degradation"),
            "kv_cache": None,
            "extra_text_embedding": None,
        }
        inputs_nega = {
            "negative_prompt": "",
            "kv_cache": None,
            "extra_text_embedding": None,
        }
        inputs_shared = {
            "cfg_scale": 1,
            "embedded_guidance": 1.0,
            "input_image": None,
            "denoising_strength": 1.0,
            "edit_image": edit_image,
            "edit_image_auto_resize": True,
            "height": self.height,
            "width": self.width,
            "seed": 0,
            "rand_device": pipe.device,
            "initial_noise": None,
            "num_inference_steps": self.num_inference_steps,
            "positive_only_lora": None,
            "negative_only_lora": None,
            "inpaint_mask": None,
            "inpaint_blur_size": None,
            "inpaint_blur_sigma": None,
        }
        for unit in pipe.units:
            inputs_shared, inputs_posi, inputs_nega = pipe.unit_runner(
                unit, pipe, inputs_shared, inputs_posi, inputs_nega
            )
        if hasattr(model, "build_plucker_image_tokens") and getattr(model, "use_plucker", False):
            try:
                inputs_shared["plucker_image_tokens"] = model.build_plucker_image_tokens(data, edit_image)
            except Exception as e:
                print(f"Warning: Failed to build Plucker tokens for viz/eval: {e}")
                inputs_shared["plucker_image_tokens"] = None

        pipe.load_models_to_device(pipe.in_iteration_models)
        models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
        for progress_id, timestep in enumerate(pipe.scheduler.timesteps):
            timestep = timestep.unsqueeze(0).to(dtype=pipe.torch_dtype, device=pipe.device)
            noise_pred = pipe.cfg_guided_model_fn(
                pipe.model_fn,
                inputs_shared["cfg_scale"],
                inputs_shared,
                inputs_posi,
                inputs_nega,
                **models,
                timestep=timestep,
                progress_id=progress_id,
            )
            inputs_shared["latents"] = pipe.step(
                pipe.scheduler,
                progress_id=progress_id,
                noise_pred=noise_pred,
                **inputs_shared,
            )

        from einops import rearrange

        pipe.load_models_to_device(["vae"])
        h, w = inputs_shared["height"] // 16, inputs_shared["width"] // 16
        pred_latents_2d = rearrange(inputs_shared["latents"], "B (H W) C -> B C H W", H=h, W=w)
        output = pipe.vae.decode(pred_latents_2d)
        output = pipe.vae_output_to_image(output)

        if was_training:
            pipe.dit.train()
        self._restore_training_scheduler(pipe)
        return output

    def _split_sample(self, data: dict):
        gt_image = data["image"]
        edit_images = data["edit_image"]
        if not isinstance(edit_images, list):
            edit_images = [edit_images]
        input_image = edit_images[0]
        ref_image = edit_images[1] if len(edit_images) > 1 else edit_images[0]
        return input_image, gt_image, ref_image

    def on_step_end(self, accelerator: Accelerator, model: DiffusionTrainingModule, loss, save_steps=None, learning_rate=None):
        self.num_steps += 1
        if not accelerator.is_main_process:
            return

        loss_value = _to_scalar(loss)
        self.loss_history.append(loss_value)
        log_dict = {"train/loss": loss_value}
        if learning_rate is not None:
            log_dict["train/lr"] = learning_rate
        # Log individual loss components if available
        if hasattr(loss, '_loss_components'):
            log_dict["train/noise_loss"] = loss._loss_components.get('noise', 0)
            log_dict["train/l2_loss"] = loss._loss_components.get('l2', 0)
            log_dict["train/lpips_loss"] = loss._loss_components.get('lpips', 0)
        self.wandb.log(log_dict, step=self.num_steps)

        if self.num_steps % 10 == 0:
            recent = self.loss_history[-10:]
            print(f"[step {self.num_steps}] train/loss={loss_value:.6f}, recent_avg={sum(recent)/len(recent):.6f}")

        if (
            self.viz_interval > 0
            and (self.num_steps == 1 or self.num_steps % self.viz_interval == 0)
            and self.train_dataset is not None
            and len(self.train_dataset) > 0
        ):
            sample_idx = self.num_steps % len(self.train_dataset)
            viz_sample = self.train_dataset[sample_idx]
            unwrapped = accelerator.unwrap_model(model)
            input_image, gt_image, ref_image = self._split_sample(viz_sample)
            output_image = self._run_inference(unwrapped, viz_sample)
            grid = make_comparison_grid(input_image, gt_image, ref_image, output_image)
            self.wandb.log(
                {
                    "train/sample_grid": self.wandb.Image(
                        grid,
                        caption=(
                            f"step={self.num_steps} train_sample={sample_idx} "
                            f"| Input | GT | Ref | Output"
                        ),
                    )
                },
                step=self.num_steps,
            )
            print(
                f"[step {self.num_steps}] logged train/sample_grid "
                f"(train_sample={sample_idx}) to WandB"
            )

        if save_steps is not None and self.num_steps % save_steps == 0:
            self._save_model(accelerator, model, f"step-{self.num_steps}.safetensors")

    @torch.no_grad()
    def on_epoch_end(self, accelerator: Accelerator, model: DiffusionTrainingModule, epoch_id: int):
        self._save_model(accelerator, model, f"epoch-{epoch_id}.safetensors")
        if not accelerator.is_main_process or self.eval_dataset is None:
            return

        unwrapped = accelerator.unwrap_model(model)
        lpips_metric = self._get_lpips_metric(unwrapped.pipe.device)

        l2_scores = []
        lpips_scores = []
        viz_logs = {}
        print(f"[epoch {epoch_id}] running eval on first {self.eval_num_samples} test samples...")

        for sample_id in range(self.eval_num_samples):
            data = self.eval_dataset[sample_id]
            input_image, gt_image, ref_image = self._split_sample(data)
            output_image = self._run_inference(unwrapped, data)

            l2 = compute_l2_loss(output_image, gt_image)
            lpips = lpips_metric.compute(output_image, gt_image)
            l2_scores.append(l2)
            lpips_scores.append(lpips)

            if sample_id < self.eval_viz_num:
                grid = make_comparison_grid(input_image, gt_image, ref_image, output_image)
                viz_logs[f"eval/sample_{sample_id}"] = self.wandb.Image(
                    grid,
                    caption=f"epoch={epoch_id} sample={sample_id} l2={l2:.4f} lpips={lpips:.4f}",
                )

        mean_l2 = sum(l2_scores) / len(l2_scores)
        mean_lpips = sum(lpips_scores) / len(lpips_scores)
        eval_log = {
            "eval/l2_loss": mean_l2,
            "eval/lpips_loss": mean_lpips,
            "eval/epoch": epoch_id,
            **viz_logs,
        }
        self.wandb.log(eval_log, step=self.num_steps)
        print(f"[epoch {epoch_id}] eval/l2_loss={mean_l2:.6f}, eval/lpips_loss={mean_lpips:.6f}")

    def on_training_end(self, accelerator: Accelerator, model: DiffusionTrainingModule, save_steps=None):
        if save_steps is not None and self.num_steps % save_steps != 0:
            self._save_model(accelerator, model, f"step-{self.num_steps}.safetensors")
        if accelerator.is_main_process:
            self.wandb.finish()

    def _save_model(self, accelerator: Accelerator, model: DiffusionTrainingModule, file_name: str):
        accelerator.wait_for_everyone()
        state_dict = accelerator.get_state_dict(model)
        if accelerator.is_main_process:
            state_dict = accelerator.unwrap_model(model).export_trainable_state_dict(
                state_dict, remove_prefix=self.remove_prefix_in_ckpt
            )
            os.makedirs(self.output_path, exist_ok=True)
            path = os.path.join(self.output_path, file_name)
            accelerator.save(state_dict, path, safe_serialization=True)
