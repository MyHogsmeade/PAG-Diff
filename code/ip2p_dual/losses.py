from __future__ import annotations

import torch
import torch.nn.functional as F


def predict_original_sample(
    noisy_latents: torch.Tensor,
    model_output: torch.Tensor,
    timesteps: torch.Tensor,
    noise_scheduler,
) -> torch.Tensor:
    alphas = noise_scheduler.alphas_cumprod.to(
        device=noisy_latents.device, dtype=torch.float32
    )
    alpha = alphas[timesteps].view(-1, 1, 1, 1)
    noisy = noisy_latents.float()
    output = model_output.float()
    if noise_scheduler.config.prediction_type == "epsilon":
        return (noisy - (1.0 - alpha).sqrt() * output) / alpha.sqrt().clamp_min(
            1e-8
        )
    if noise_scheduler.config.prediction_type == "v_prediction":
        return alpha.sqrt() * noisy - (1.0 - alpha).sqrt() * output
    raise ValueError(
        f"Unsupported prediction type: {noise_scheduler.config.prediction_type}"
    )


def effective_warmup_weight(
    target_weight: float, global_step: int, warmup_steps: int
) -> float:
    if warmup_steps <= 0:
        return float(target_weight)
    progress = min(max(float(global_step) / float(warmup_steps), 0.0), 1.0)
    return float(target_weight) * progress


def decoded_overlay_contour_loss(
    *,
    model_output: torch.Tensor,
    noisy_latents: torch.Tensor,
    timesteps: torch.Tensor,
    image_timesteps: torch.Tensor,
    stream2_timesteps: torch.Tensor,
    post_images: torch.Tensor,
    post_overlays: torch.Tensor,
    post_contour_masks: torch.Tensor,
    noise_scheduler,
    vae,
    max_timestep: int,
    background_weight: float,
    mask_dilation: int,
) -> tuple[torch.Tensor, dict]:
    """Supervise decoded overlay-image residual against the true contour residual."""
    batch_size = image_timesteps.shape[0]
    eligible = torch.ones_like(image_timesteps, dtype=torch.bool)
    if max_timestep >= 0:
        eligible = (image_timesteps <= max_timestep) & (
            stream2_timesteps <= max_timestep
        )
    fraction = eligible.float().mean()
    if not torch.any(eligible):
        zero = model_output.float().sum() * 0.0
        return zero, {
            "foreground": zero.detach(),
            "background": zero.detach(),
            "eligible_fraction": fraction.detach(),
        }

    predicted_x0 = predict_original_sample(
        noisy_latents, model_output, timesteps, noise_scheduler
    )
    predicted_image = predicted_x0[:batch_size][eligible]
    predicted_overlay = predicted_x0[batch_size:][eligible]
    decode_latents = torch.cat([predicted_image, predicted_overlay], dim=0)
    vae_dtype = next(vae.parameters()).dtype
    decoded = vae.decode(
        decode_latents.to(dtype=vae_dtype) / vae.config.scaling_factor,
        return_dict=False,
    )[0].float().clamp(-1.0, 1.0)
    decoded_image, decoded_overlay = decoded.chunk(2, dim=0)

    ground_truth_residual = (
        post_overlays[eligible].float() - post_images[eligible].float()
    )
    predicted_residual = decoded_overlay - decoded_image
    contour_mask = post_contour_masks[eligible].float()
    if mask_dilation > 1:
        contour_mask = F.max_pool2d(
            contour_mask,
            kernel_size=mask_dilation,
            stride=1,
            padding=mask_dilation // 2,
        )
    contour_mask = contour_mask.clamp(0, 1).expand_as(predicted_residual)
    error = (predicted_residual - ground_truth_residual).abs()
    foreground = (error * contour_mask).sum() / contour_mask.sum().clamp_min(1.0)
    background_mask = 1.0 - contour_mask
    background = (
        predicted_residual.abs() * background_mask
    ).sum() / background_mask.sum().clamp_min(1.0)
    loss = foreground + float(background_weight) * background
    return loss, {
        "foreground": foreground.detach(),
        "background": background.detach(),
        "eligible_fraction": fraction.detach(),
    }
