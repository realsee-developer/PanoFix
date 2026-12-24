"""PanoFix restoration of one equirectangular panorama with an optional posed reference."""
import argparse
from functools import partial
import hashlib
import math
from pathlib import Path

from PIL import Image, ImageChops
import torch
import torch.nn.functional as F

from training.prompts import NORMAL_DEGRADED_PROMPT as PROMPT, SCAFFOLD_ONLY_PROMPT

TACA20_SHA256 = "9fa1ddccb3482d02b889c7798ee343bb15c2848712ce069d1b375c0d424855fe"
CHECKPOINT_SHA256 = "514bf85fb9b6e76d1cf343f4900bcf596721dbab2a5718b8c6e9c1919494041e"


def load_pipeline(base, checkpoint):
    """Load Klein and the exact LoRA, Plücker and cue adapter tensors."""
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU with BF16 support is required")
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if digest == TACA20_SHA256:
        block_indices, expected_tensors = None, 480
    elif digest == CHECKPOINT_SHA256:
        # Keep the original module slots so step-9000 tensors retain their names.
        block_indices, expected_tensors = [15, 30, 45], 310
    else:
        raise ValueError("Expected panofix-taca20.safetensors or step-9000.safetensors")
    from safetensors.torch import load_file
    from peft import LoraConfig, inject_adapter_in_model
    from diffsynth.pipelines.flux2_image import Flux2ImagePipeline, ModelConfig

    torch.set_num_threads(4)
    device = "cuda"
    pipe = Flux2ImagePipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device=device,
        model_configs=[
            ModelConfig(
                path=[
                    str(base / "text_encoder/model-00001-of-00002.safetensors"),
                    str(base / "text_encoder/model-00002-of-00002.safetensors"),
                ]
            ),
            ModelConfig(
                path=str(base / "transformer/diffusion_pytorch_model.safetensors")
            ),
            ModelConfig(path=str(base / "vae/diffusion_pytorch_model.safetensors")),
        ],
        tokenizer_config=ModelConfig(path=str(base / "tokenizer")),
    )
    state = load_file(str(checkpoint))
    targets = sorted(
        key.split(".lora_A.default.weight")[0]
        for key in state
        if ".lora_A.default.weight" in key
    )
    pipe.dit = inject_adapter_in_model(
        LoraConfig(r=32, lora_alpha=32, target_modules=targets), pipe.dit
    )
    pipe.dit.enable_plucker_residual_adapters(plucker_dim=6, adapter_dim=128)
    pipe.dit.enable_cue_adapters(adapter_dim=256, block_indices=block_indices)
    if digest == TACA20_SHA256 and pipe.dit.cue_adapter_indices != list(range(20)):
        raise ValueError("Expected all 20 Klein 4B single-stream blocks")
    pipe.dit.to(device=device, dtype=torch.bfloat16)
    missing, unexpected = pipe.dit.load_state_dict(state, strict=False)
    missing_adapters = [
        key for key in missing
        if key.startswith(("cue_adapters.", "plucker_residual_adapters.")) or ".lora_" in key
    ]
    if missing_adapters or unexpected or len(state) != expected_tensors:
        raise ValueError("Unexpected adapter state")
    current = pipe.dit.state_dict()
    if any(not torch.equal(current[k].cpu(), v) for k, v in state.items()):
        raise RuntimeError("Loaded adapter tensors differ from the checkpoint")
    pipe.requires_grad_(False)
    for name in ["dit", "vae", "text_encoder", "text_encoder_qwen3"]:
        module = getattr(pipe, name, None)
        if module is not None:
            module.eval()
    pipe.cue_calls = 0

    def check_grid(module, args):
        # Count one pass per longitude, regardless of the number of active blocks.
        if module is pipe.dit.cue_adapters[0]:
            pipe.cue_calls += 1
        if args[0].shape != args[1].shape or args[0].shape[1] != 8192:
            raise RuntimeError("Incompatible cue token layout")

    for adapter in pipe.dit.cue_adapters:
        adapter.register_forward_pre_hook(check_grid)

    def check_finite(module, args, output):
        if not torch.isfinite(output).all():
            raise RuntimeError("Nonfinite model prediction")

    pipe.dit.register_forward_hook(check_finite)
    return pipe


def roll_tokens(x, rows, cols):
    assert x.ndim == 3 and x.shape[1] == rows * cols and cols % 2 == 0
    return x.unflatten(1, (rows, cols)).roll(cols // 2, 2).flatten(1, 2)


def add_seam_support(pipe):
    from diffsynth.pipelines.flux2_image import Flux2Unit_EditImageEmbedder

    embedder = next(u for u in pipe.units if isinstance(u, Flux2Unit_EditImageEmbedder))
    encode = embedder.process
    predict = pipe.model_fn
    decode = pipe.vae.decode
    state = {}

    def both_edits(pipe, edit_image, edit_image_auto_resize):
        assert edit_image_auto_resize and len(edit_image) in (1, 2)
        # Rotate both full panoramas before encoding either view.
        shifted = [ImageChops.offset(im, im.width // 2, 0) for im in edit_image]
        second = encode(pipe, shifted, True)
        first = encode(pipe, edit_image, True)
        assert torch.equal(first["edit_image_ids"], second["edit_image_ids"])
        assert first["edit_grid_sizes"] == second["edit_grid_sizes"]
        state.clear()
        state.update(edit=second["edit_latents"], count=0)
        return first

    embedder.process = both_edits

    def two_views(latents, edit_latents, plucker_image_tokens, **kw):
        assert kw["progress_id"] == state["count"]
        if state["count"] == 0:
            grids = (kw["target_grid_size"], *kw["edit_grid_sizes"])
            rays = plucker_image_tokens.split([h * w for h, w in grids], dim=1)
            state["rays"] = torch.cat(
                [roll_tokens(tokens, h, w) for tokens, (h, w) in zip(rays, grids)],
                1,
            )
            assert torch.equal(
                roll_tokens(roll_tokens(latents, 64, 128), 64, 128), latents
            )
            # Raised cosine in ERP longitude. Keep full weight on the
            # counterpart inside 96 pixels; reach zero at 320 pixels.
            col = torch.arange(128, device=latents.device).float() + 0.5
            dist = torch.minimum(col, 128 - col)
            mask = 0.5 + 0.5 * torch.cos(math.pi * ((dist - 6) / 14).clamp(0, 1))
            state["w"] = mask.repeat(64)[None, :, None]
        # Coordinates (RoPE IDs) stay in the current viewport. The image
        # content and its physical Plucker rays move together.
        v0 = predict(
            latents=latents,
            edit_latents=edit_latents,
            plucker_image_tokens=plucker_image_tokens,
            **kw,
        )
        v180 = predict(
            latents=roll_tokens(latents, 64, 128),
            edit_latents=state["edit"],
            plucker_image_tokens=state["rays"],
            **kw,
        )
        state["count"] += 1
        return torch.lerp(
            v0.float(), roll_tokens(v180, 64, 128).float(), state["w"]
        ).to(v0.dtype)

    pipe.model_fn = two_views

    def circular_decode(z, *args, **kwargs):
        assert state["count"] == 50 and pipe.cue_calls == 100
        pad = 12
        out = decode(
            torch.cat([z[..., -pad:], z, z[..., :pad]], dim=-1), *args, **kwargs
        )
        assert out.shape[-1] == (128 + 2 * pad) * 16
        return out[..., pad * 16 : -pad * 16].contiguous()

    pipe.vae.decode = circular_decode


@torch.inference_mode()
def restore(pipe, raw, reference, target_cam, reference_cam):
    from diffsynth.models.plucker_embedding import generate_plucker_map
    from diffsynth.pipelines.flux2_image import Flux2Unit_EditImageEmbedder

    size = (2048, 1024)
    if (reference is None) != (reference_cam is None):
        raise ValueError("Supply both the reference and its camera, or omit both")
    images = []
    paths = (raw,) if reference is None else (raw, reference)
    for path in paths:
        with Image.open(path) as im:
            images.append(im.convert("RGB").resize(size, Image.Resampling.BILINEAR))
    unit = Flux2Unit_EditImageEmbedder()
    sizes = [size] + [unit.edit_image_auto_resize(im, preserve_extent=i == 0).size
                      for i, im in enumerate(images)]
    geometry = []
    for cam, (w, h) in zip((target_cam, target_cam, reference_cam), sizes):
        rays = (
            generate_plucker_map(cam, H=h, W=w)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to("cuda")
            .bfloat16()
        )
        tokens = F.interpolate(
            rays, size=(h // 16, w // 16), mode="bilinear", align_corners=False
        )
        geometry.append(tokens.flatten(2).transpose(1, 2).contiguous())
    predict = pipe.model_fn
    pipe.model_fn = partial(predict, plucker_image_tokens=torch.cat(geometry, dim=1))
    pipe.cue_calls = 0
    try:
        result = pipe(
            prompt=SCAFFOLD_ONLY_PROMPT if reference is None else PROMPT,
            input_image=None,
            edit_image=images,
            height=size[1],
            width=size[0],
            edit_image_auto_resize=True,
            seed=42,
            rand_device="cuda",
            num_inference_steps=50,
            cfg_scale=1,
            embedded_guidance=1.0,
        )
    finally:
        pipe.model_fn = predict
    if result.size != size or pipe.cue_calls != 100:
        raise RuntimeError("Incomplete two-longitude restoration")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "base",
        "checkpoint",
        "raw",
        "target-cam",
        "output",
    ):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--reference-cam", type=Path)
    args = parser.parse_args()
    if (args.reference is None) != (args.reference_cam is None):
        parser.error("--reference and --reference-cam must be provided together")
    if args.output.suffix.lower() != ".png" or args.output.exists():
        parser.error("--output must be a new PNG file")
    for path in (
        args.checkpoint,
        args.raw,
        args.reference,
        args.target_cam,
        args.reference_cam,
    ):
        if path is not None and not path.is_file():
            parser.error(f"Missing input {path}")
    pipe = load_pipeline(args.base, args.checkpoint)
    add_seam_support(pipe)
    result = restore(
        pipe, args.raw, args.reference, args.target_cam, args.reference_cam
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.save(args.output)
    print(f"Saved {args.output} at {result.size}, {pipe.cue_calls} cue calls")


if __name__ == "__main__":
    main()
