"""Flow matching and image-space supervision for PanoFix."""
import torch
import torch.nn.functional as F
from einops import rearrange

from diffsynth.diffusion.base_pipeline import BasePipeline


def FlowMatchSFTLossPlucker(pipe: BasePipeline, **inputs):
    if "lora" in inputs:
        pipe.clear_lora(verbose=0)
        pipe.load_lora(pipe.dit, state_dict=inputs["lora"], hotload=True, verbose=0)

    # Paper time runs from noise to data. FLUX.2 uses sigma = 1 - t and
    # predicts the opposite velocity, so convert at the model boundary.
    clean = inputs["input_latents"].float()
    t = torch.rand(1, device=clean.device)
    noise = torch.randn_like(clean)
    noisy = (1 - t) * noise + t * clean
    inputs["latents"] = noisy.to(pipe.torch_dtype)
    models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
    velocity = -pipe.model_fn(**models, **inputs, timestep=(1 - t) * 1000).float()
    flow_loss = F.mse_loss(velocity, clean - noise)
    if not inputs.get("use_pixel_loss", True):
        return flow_loss

    # Decode only the prediction. Both auxiliary targets are the original RGB.
    estimate = noisy + (1 - t) * velocity
    h, w = inputs["height"] // 16, inputs["width"] // 16
    latent = rearrange(estimate, "b (h w) c -> b c h w", h=h, w=w)
    pipe.load_models_to_device(["vae"])
    prediction = pipe.vae.decode(latent.to(pipe.torch_dtype)).float()
    target = pipe.preprocess_image(inputs["input_image"], torch_dtype=torch.float32)
    if target.shape != prediction.shape:
        raise ValueError("Target RGB and decoded prediction must have identical shapes")

    if not hasattr(FlowMatchSFTLossPlucker, "lpips_fn"):
        import lpips
        FlowMatchSFTLossPlucker.lpips_fn = lpips.LPIPS(net="alex").eval().requires_grad_(False)
    metric = FlowMatchSFTLossPlucker.lpips_fn.to(prediction.device)
    with torch.autocast(device_type=prediction.device.type, enabled=False):
        l2_loss = F.mse_loss(prediction, target)
        lpips_loss = metric(prediction, target).mean()
    loss = (flow_loss
            + inputs.get("pixel_loss_weight", 0.1) * l2_loss
            + inputs.get("lpips_weight", 0.1) * lpips_loss)
    loss._loss_components = {"noise": flow_loss.item(), "l2": l2_loss.item(), "lpips": lpips_loss.item()}
    return loss
