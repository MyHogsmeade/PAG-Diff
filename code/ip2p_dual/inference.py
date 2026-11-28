from __future__ import annotations

from dataclasses import dataclass
import inspect
from typing import Optional, Sequence

import torch
from PIL import Image

from .modeling import ExtendedIP2PModel
from .plan_adapter import make_cfg_plan_tokens


@dataclass
class DualStreamOutput:
    image: list[Image.Image]
    stream2: list[Image.Image]
    final_latents: torch.Tensor
    latent_trace: Optional[list[torch.Tensor]] = None
    jca_diagnostics: Optional[list[dict]] = None


def tokenize_prompts(pipe, prompts: Sequence[str], device: torch.device) -> torch.Tensor:
    input_ids = pipe.tokenizer(
        list(prompts),
        max_length=pipe.tokenizer.model_max_length,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    ).input_ids.to(device)
    return pipe.text_encoder(input_ids, return_dict=False)[0]


def encode_condition_images(pipe, images: Sequence[Image.Image], device, dtype) -> torch.Tensor:
    pixels = pipe.image_processor.preprocess(list(images)).to(device=device, dtype=dtype)
    # Official InstructPix2Pix deliberately uses mode and no VAE scaling here.
    return pipe.vae.encode(pixels).latent_dist.mode()


def _cfg_text_embeddings(
    pipe,
    prompts: Sequence[str],
    *,
    device: torch.device,
    plan_adapter=None,
    scheme_features: Optional[torch.Tensor] = None,
    do_classifier_free_guidance: bool = True,
) -> torch.Tensor:
    positive = tokenize_prompts(pipe, prompts, device)
    if not do_classifier_free_guidance:
        if plan_adapter is None:
            return positive
        if scheme_features is None:
            raise ValueError("scheme_features are required for Plan Adapter inference.")
        adapter_dtype = next(plan_adapter.parameters()).dtype
        plan_tokens = plan_adapter(
            scheme_features.to(device=device, dtype=adapter_dtype)
        ).to(dtype=positive.dtype)
        return torch.cat([positive, plan_tokens], dim=1)
    negative = tokenize_prompts(pipe, [""] * len(prompts), device)
    text = torch.cat([positive, negative, negative], dim=0)
    if plan_adapter is None:
        return text
    if scheme_features is None:
        raise ValueError("scheme_features are required for Plan Adapter inference.")
    plan_tokens = make_cfg_plan_tokens(
        plan_adapter,
        scheme_features,
        dtype=text.dtype,
        device=device,
    )
    return torch.cat([text, plan_tokens], dim=1)


def make_initial_latents(
    batch_size: int,
    height: int,
    width: int,
    *,
    generator: torch.Generator,
    device: torch.device,
    dtype: torch.dtype,
    scheduler,
) -> torch.Tensor:
    latents = torch.randn(
        (2 * batch_size, 4, height // 8, width // 8),
        generator=generator,
        device=device,
        dtype=dtype,
    )
    return latents * scheduler.init_noise_sigma


# 这里是新定义的推理流程，包含了双流的推理
@torch.no_grad()
def run_extended_dual_stream(
    pipe,
    model: ExtendedIP2PModel,
    *,
    image_prompts: Sequence[str],
    stream2_prompts: Sequence[str],
    image_conditions: Sequence[Image.Image],
    stream2_conditions: Sequence[Image.Image],
    scheme_features: Optional[torch.Tensor] = None,
    region_priors: Optional[torch.Tensor] = None,
    num_inference_steps: int = 50,
    guidance_scale: float = 5.0,
    image_guidance_scale: float = 2.0,
    generator: torch.Generator,
    latents: Optional[torch.Tensor] = None,
    trace_latents: bool = False,
    trace_jca_diagnostics: bool = False,
    jca_diagnostics_every_n_steps: int = 1,
) -> DualStreamOutput:
    if jca_diagnostics_every_n_steps < 1:
        raise ValueError("jca_diagnostics_every_n_steps must be at least 1.")
    if not (
        len(image_prompts)
        == len(stream2_prompts)
        == len(image_conditions)
        == len(stream2_conditions)
    ):
        raise ValueError("Both streams must contain the same number of cases.")
    batch_size = len(image_prompts)
    if batch_size == 0:
        raise ValueError("At least one case is required.")
    device = pipe._execution_device
    dtype = next(pipe.unet.parameters()).dtype
    do_cfg = guidance_scale > 1.0 and image_guidance_scale >= 1.0

    image_text = _cfg_text_embeddings(
        pipe,
        image_prompts,
        device=device,
        plan_adapter=model.plan_adapter,
        scheme_features=scheme_features,
        do_classifier_free_guidance=do_cfg,
    )
    stream2_text = _cfg_text_embeddings(
        pipe,
        stream2_prompts,
        device=device,
        plan_adapter=model.plan_adapter,
        scheme_features=scheme_features,
        do_classifier_free_guidance=do_cfg,
    )
    encoder_hidden_states = torch.cat([image_text, stream2_text], dim=0)
    region_plan_tokens = None
    if model.plan_adapter is not None:
        adapter_dtype = next(model.plan_adapter.parameters()).dtype
        region_plan_tokens = model.plan_adapter(
            scheme_features.to(device=device, dtype=adapter_dtype)
        )

    image_condition = encode_condition_images(pipe, image_conditions, device, dtype)
    stream2_condition = encode_condition_images(pipe, stream2_conditions, device, dtype)
    image_cfg_condition = (
        torch.cat(
            [image_condition, image_condition, torch.zeros_like(image_condition)], dim=0
        )
        if do_cfg
        else image_condition
    )
    stream2_cfg_condition = (
        torch.cat(
            [stream2_condition, stream2_condition, torch.zeros_like(stream2_condition)],
            dim=0,
        )
        if do_cfg
        else stream2_condition
    )
    cfg_condition = torch.cat([image_cfg_condition, stream2_cfg_condition], dim=0)

    height, width = pipe.image_processor.preprocess(image_conditions[0]).shape[-2:]
    pipe.scheduler.set_timesteps(num_inference_steps, device=device)
    if latents is None:
        latents = make_initial_latents(
            batch_size,
            height,
            width,
            generator=generator,
            device=device,
            dtype=dtype,
            scheduler=pipe.scheduler,
        )
    else:
        expected = (2 * batch_size, 4, height // 8, width // 8)
        if tuple(latents.shape) != expected:
            raise ValueError(f"Expected initial latents {expected}, got {tuple(latents.shape)}.")
        latents = latents.to(device=device, dtype=dtype)

    latent_trace = []
    jca_diagnostics = []
    scheduler_timesteps = pipe.scheduler.timesteps
    for denoising_step, timestep in enumerate(pipe.progress_bar(scheduler_timesteps)):
        image_latents, stream2_latents = latents.chunk(2, dim=0)
        latent_model_input = (
            torch.cat(
                [
                    image_latents,
                    image_latents,
                    image_latents,
                    stream2_latents,
                    stream2_latents,
                    stream2_latents,
                ],
                dim=0,
            )
            if do_cfg
            else torch.cat([image_latents, stream2_latents], dim=0)
        )
        latent_model_input = pipe.scheduler.scale_model_input(
            latent_model_input, timestep
        )
        unet_input = torch.cat([latent_model_input, cfg_condition], dim=1)
        # CFG plan tokens were already appended above, so bypass the training helper.
        if model.jca is not None:
            model.jca.set_conditioning(
                timesteps=timestep,
                region_priors=(
                    region_priors.to(device=device, dtype=dtype)
                    if region_priors is not None
                    else None
                ),
                plan_tokens=region_plan_tokens,
            )
            should_trace_jca = trace_jca_diagnostics and (
                denoising_step % jca_diagnostics_every_n_steps == 0
                or denoising_step == len(scheduler_timesteps) - 1
            )
        noise_prediction = model.unet(
            unet_input,
            timestep,
            encoder_hidden_states=encoder_hidden_states,
            return_dict=False,
        )[0]
        if model.jca is not None and should_trace_jca:
            # Region Query diagnostics are produced inside the JCA forward,
            # so record all JCA diagnostics after the UNet call.
            jca_diagnostics.append(
                {
                    "denoising_step": denoising_step,
                    "scheduler_timestep": float(timestep.detach().float().cpu()),
                    **model.jca.modulation_statistics(),
                }
            )
        image_prediction, stream2_prediction = noise_prediction.chunk(2, dim=0)

        def combine_cfg(prediction):
            text_pred, image_pred, uncond_pred = prediction.chunk(3, dim=0)
            return (
                uncond_pred
                + guidance_scale * (text_pred - image_pred)
                + image_guidance_scale * (image_pred - uncond_pred)
            )

        guided = (
            torch.cat(
                [combine_cfg(image_prediction), combine_cfg(stream2_prediction)], dim=0
            )
            if do_cfg
            else noise_prediction
        )
        step_parameters = inspect.signature(pipe.scheduler.step).parameters
        extra_step_kwargs = {}
        if "generator" in step_parameters:
            extra_step_kwargs["generator"] = generator
        if "eta" in step_parameters:
            extra_step_kwargs["eta"] = 0.0
        latents = pipe.scheduler.step(
            guided,
            timestep,
            latents,
            return_dict=False,
            **extra_step_kwargs,
        )[0]
        if trace_latents:
            latent_trace.append(latents.detach().cpu())

    decoded = pipe.vae.decode(
        latents / pipe.vae.config.scaling_factor, return_dict=False
    )[0]
    images = pipe.image_processor.postprocess(decoded, output_type="pil")
    return DualStreamOutput(
        image=images[:batch_size],
        stream2=images[batch_size:],
        final_latents=latents,
        latent_trace=latent_trace if trace_latents else None,
        jca_diagnostics=jca_diagnostics if trace_jca_diagnostics else None,
    )


@torch.no_grad()
def run_official_independent_streams(
    pipe,
    *,
    image_prompt: str,
    stream2_prompt: str,
    image_condition: Image.Image,
    stream2_condition: Image.Image,
    num_inference_steps: int,
    guidance_scale: float,
    image_guidance_scale: float,
    image_generator: torch.Generator,
    stream2_generator: torch.Generator,
    image_latents: Optional[torch.Tensor] = None,
    stream2_latents: Optional[torch.Tensor] = None,
) -> DualStreamOutput:
    common = {
        "num_inference_steps": num_inference_steps,
        "guidance_scale": guidance_scale,
        "image_guidance_scale": image_guidance_scale,
    }
    image_output = pipe(
        prompt=image_prompt,
        image=image_condition,
        generator=image_generator,
        latents=image_latents,
        **common,
    )
    stream2_output = pipe(
        prompt=stream2_prompt,
        image=stream2_condition,
        generator=stream2_generator,
        latents=stream2_latents,
        **common,
    )
    return DualStreamOutput(
        image=image_output.images,
        stream2=stream2_output.images,
        final_latents=torch.empty(0),
        latent_trace=None,
    )
