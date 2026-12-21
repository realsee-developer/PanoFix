"""DiffSynth-Studio (Apache-2.0), adapted for PanoFix pixel and perceptual supervision."""
from diffsynth.diffusion.base_pipeline import BasePipeline
import torch


def FlowMatchSFTLossPlucker(pipe: BasePipeline, **inputs):
    if "lora" in inputs:
        # Image-to-LoRA models need to load lora here.
        pipe.clear_lora(verbose=0)
        pipe.load_lora(pipe.dit, state_dict=inputs["lora"], hotload=True, verbose=0)

    max_timestep_boundary = int(inputs.get("max_timestep_boundary", 1) * len(pipe.scheduler.timesteps))
    min_timestep_boundary = int(inputs.get("min_timestep_boundary", 0) * len(pipe.scheduler.timesteps))

    timestep_id = torch.randint(min_timestep_boundary, max_timestep_boundary, (1,))
    timestep = pipe.scheduler.timesteps[timestep_id].to(dtype=pipe.torch_dtype, device=pipe.device)

    noise = torch.randn_like(inputs["input_latents"]) * inputs.get("noise_scale", 1.0)
    inputs["latents"] = pipe.scheduler.add_noise(inputs["input_latents"], noise, timestep)
    training_target = pipe.scheduler.training_target(inputs["input_latents"], noise, timestep)

    if "first_frame_latents" in inputs:
        inputs["latents"][:, :, 0:1] = inputs["first_frame_latents"]

    models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
    noise_pred = pipe.model_fn(**models, **inputs, timestep=timestep)

    if "first_frame_latents" in inputs:
        noise_pred = noise_pred[:, :, 1:]
        training_target = training_target[:, :, 1:]

    noise_loss = torch.nn.functional.mse_loss(noise_pred.float(), training_target.float())
    noise_loss = noise_loss * pipe.scheduler.training_weight(timestep)
    loss = noise_loss

    # 添加像素级loss
    use_pixel_loss = inputs.get("use_pixel_loss", False)
    if use_pixel_loss:
        from einops import rearrange
        import lpips

        if not hasattr(FlowMatchSFTLossPlucker, 'lpips_fn'):
            FlowMatchSFTLossPlucker.lpips_fn = lpips.LPIPS(net='alex').to(pipe.device)

        # 预测干净的latent (Flow Matching: x_0 = x_t - sigma * v_pred)
        timestep_id = torch.argmin((pipe.scheduler.timesteps - timestep.to(pipe.scheduler.timesteps.device)).abs())
        sigma = pipe.scheduler.sigmas[timestep_id]
        predicted_latent = inputs["latents"] - sigma * noise_pred

        # 解码到图像空间
        pipe.load_models_to_device(['vae'])
        h, w = inputs["height"] // 16, inputs["width"] // 16
        pred_latents_2d = rearrange(predicted_latent, "B (H W) C -> B C H W", H=h, W=w)
        target_latents_2d = rearrange(inputs["input_latents"], "B (H W) C -> B C H W", H=h, W=w)

        pred_image = pipe.vae.decode(pred_latents_2d)
        target_image = pipe.vae.decode(target_latents_2d)

        # 计算像素级loss
        l2_loss = torch.nn.functional.mse_loss(pred_image.float(), target_image.float())
        lpips_loss = FlowMatchSFTLossPlucker.lpips_fn(pred_image.float(), target_image.float()).mean()

        pixel_loss_weight = inputs.get("pixel_loss_weight", 0.1)
        lpips_weight = inputs.get("lpips_weight", 0.1)
        loss = loss + pixel_loss_weight * (l2_loss + lpips_weight * lpips_loss)
        loss._loss_components = {'noise': noise_loss.item(), 'l2': l2_loss.item(), 'lpips': lpips_loss.item()}

    return loss
