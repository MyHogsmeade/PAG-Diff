#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from accelerate import Accelerator
from accelerate.utils import ProjectConfiguration, set_seed
from diffusers import DDPMScheduler
from PIL import Image, ImageChops, ImageDraw
from diffusers.optimization import get_scheduler
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from ip2p_dual.checkpointing import (
    load_jca_weights,
    load_plan_adapter_weights,
    read_extension_manifest,
    save_official_pipeline_with_unet,
    save_extensions,
)
from ip2p_dual.data import TPDualStreamDataset, dual_stream_collate
from ip2p_dual.jca import JCAController
from ip2p_dual.losses import (
    decoded_overlay_contour_loss,
    effective_warmup_weight,
)
from ip2p_dual.inference import (
    run_extended_dual_stream,
    run_official_independent_streams,
)
from ip2p_dual.modeling import (
    ExtendedIP2PModel,
    assert_frozen_unchanged,
    build_optimizer_groups,
    configure_trainable_parameters,
    frozen_version_snapshot,
    gradient_audit,
    parameter_status,
    sample_stream_timesteps,
)
from ip2p_dual.plan_adapter import SurgicalPlanAdapter, load_tag_vocab
from ip2p_dual.runtime import (
    assert_runtime_versions,
    inspect_loaded_unet,
    load_official_pipeline,
    resolve_dtype,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train official InstructPix2Pix as paired dual streams."
    )
    parser.add_argument("--pretrained_model_name_or_path", required=True)
    parser.add_argument(
        "--init_unet_from_pretrained",
        help=(
            "Optional Diffusers UNet directory, or an IP2P Accelerate checkpoint "
            "containing unet/. Other components come from "
            "--pretrained_model_name_or_path."
        ),
    )
    parser.add_argument("--data_root_path", required=True)
    parser.add_argument("--manifest_path")
    parser.add_argument("--split", default="train")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--stream2_mode", choices=["contour", "overlay"], default="overlay")
    parser.add_argument(
        "--stream_timestep_mode", choices=["same", "independent"], default="independent"
    )
    parser.add_argument("--image_text_prefix", default="postoperative xray: ")
    parser.add_argument(
        "--stream2_text_prefix",
        default="postoperative xray with white contour overlay: ",
    )
    parser.add_argument("--plan_text_key", default="canonical_surgical_prompt_v03")
    parser.add_argument("--overlay_color", default="white")
    parser.add_argument("--overlay_alpha", type=float, default=1.0)
    parser.add_argument("--overlay_threshold", type=int, default=128)

    parser.add_argument("--use_jca", action="store_true")
    parser.add_argument("--jca_stages", default="down1,down2,mid,up1,up2")
    parser.add_argument("--jca_scale", type=float, default=1.0)
    parser.add_argument(
        "--jca_scale_mode",
        choices=["fixed", "timestep", "region", "region_only", "region_query"],
        default="fixed",
    )
    parser.add_argument("--jca_timestep_embed_dim", type=int, default=128)
    parser.add_argument("--jca_timestep_hidden_dim", type=int, default=128)
    parser.add_argument("--region_dilate_radius", type=int, default=15)
    parser.add_argument("--region_blur_sigma", type=float, default=7.0)
    parser.add_argument("--region_gate_min", type=float, default=0.25)
    parser.add_argument("--region_gate_dropout", type=float, default=0.2)
    parser.add_argument("--region_adapter_channels", type=int, default=32)
    parser.add_argument("--region_hidden_dim", type=int, default=256)
    parser.add_argument("--region_jca_init_bias", type=float, default=-5.0)
    parser.add_argument("--region_query_scale", type=float, default=0.1)
    parser.add_argument("--region_query_dropout", type=float, default=0.0)
    parser.add_argument("--use_plan_adapter", action="store_true")
    parser.add_argument("--plan_adapter_vocab_path")
    parser.add_argument("--scheme_tags_key", default="scheme_tags_v03")
    parser.add_argument("--plan_adapter_num_tokens", type=int, default=8)
    parser.add_argument("--plan_adapter_hidden_dim", type=int, default=512)
    parser.add_argument(
        "--init_extensions_from",
        help=(
            "Initialize any JCA/Plan Adapter weights present in this extension "
            "checkpoint without restoring optimizer or training state."
        ),
    )
    parser.add_argument("--init_jca_from")
    parser.add_argument("--init_plan_adapter_from")
    parser.add_argument("--freeze_jca", action="store_true")
    parser.add_argument("--freeze_plan_adapter", action="store_true")

    parser.add_argument(
        "--unet_train_mode",
        choices=["full", "frozen", "jca_only", "unet_tail"],
        default="full",
    )
    parser.add_argument("--learning_rate", type=float, default=1e-6)
    parser.add_argument("--jca_learning_rate", type=float, default=5e-5)
    parser.add_argument("--plan_adapter_learning_rate", type=float, default=5e-5)
    parser.add_argument("--train_batch_size", type=int, default=2)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--max_train_steps", type=int, default=10000)
    parser.add_argument("--num_train_epochs", type=int, default=100)
    parser.add_argument("--dataloader_num_workers", type=int, default=4)
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--use_8bit_adam", action="store_true")
    parser.add_argument("--allow_tf32", action="store_true")
    parser.add_argument("--mixed_precision", choices=["no", "fp16", "bf16"], default="bf16")
    parser.add_argument("--conditioning_dropout_prob", type=float, default=0.05)
    parser.add_argument("--image_loss_weight", type=float, default=1.0)
    parser.add_argument("--stream2_loss_weight", type=float, default=1.0)
    parser.add_argument("--use_contour_loss", action="store_true")
    parser.add_argument("--contour_loss_weight", type=float, default=0.05)
    parser.add_argument("--contour_loss_background_weight", type=float, default=0.1)
    parser.add_argument("--contour_loss_max_timestep", type=int, default=500)
    parser.add_argument("--contour_loss_warmup_steps", type=int, default=500)
    parser.add_argument("--contour_loss_mask_dilation", type=int, default=3)
    parser.add_argument("--use_augmentation", action="store_true")
    parser.add_argument("--augmentation_hflip_prob", type=float, default=0.0)
    parser.add_argument("--augmentation_rotation_degrees", type=float, default=3.0)
    parser.add_argument("--augmentation_translate_fraction", type=float, default=0.02)
    parser.add_argument("--augmentation_scale_min", type=float, default=0.98)
    parser.add_argument("--augmentation_scale_max", type=float, default=1.02)
    parser.add_argument("--augmentation_brightness", type=float, default=0.05)
    parser.add_argument("--augmentation_contrast", type=float, default=0.05)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--lr_scheduler", default="constant")
    parser.add_argument("--lr_warmup_steps", type=int, default=0)
    parser.add_argument("--adam_beta1", type=float, default=0.9)
    parser.add_argument("--adam_beta2", type=float, default=0.999)
    parser.add_argument("--adam_weight_decay", type=float, default=1e-2)
    parser.add_argument("--adam_epsilon", type=float, default=1e-8)
    parser.add_argument("--checkpointing_steps", type=int, default=1000)
    parser.add_argument("--checkpoints_total_limit", type=int, default=3)
    parser.add_argument("--resume_from_checkpoint")
    parser.add_argument("--vis_manifest_path")
    parser.add_argument("--vis_split", default="valid")
    parser.add_argument("--vis_every_steps", type=int, default=0)
    parser.add_argument("--vis_num_samples", type=int, default=4)
    parser.add_argument("--vis_num_inference_steps", type=int, default=50)
    parser.add_argument("--vis_guidance_scale", type=float, default=5.0)
    parser.add_argument("--vis_image_guidance_scale", type=float, default=2.0)
    parser.add_argument(
        "--eval_every_steps",
        type=int,
        default=0,
        help="Run fixed-seed dual-stream contour evaluation every N optimizer steps (0 disables it).",
    )
    parser.add_argument(
        "--eval_manifest_path",
        help="Held-out manifest for checkpoint selection. Do not use the final test set here.",
    )
    parser.add_argument("--eval_split", default="valid")
    parser.add_argument("--eval_num_samples", type=int, default=8)
    parser.add_argument("--eval_num_inference_steps", type=int, default=30)
    parser.add_argument("--eval_guidance_scale", type=float, default=5.0)
    parser.add_argument("--eval_image_guidance_scale", type=float, default=2.0)
    parser.add_argument(
        "--eval_difference_threshold",
        type=float,
        default=0.10,
        help="Mean absolute RGB difference threshold in [0, 1] for a generated contour pixel.",
    )
    parser.add_argument(
        "--eval_contour_dilation_radius",
        type=int,
        default=2,
        help="Pixel tolerance used for the contour-selection Dice score.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--report_to", default="none")
    parser.add_argument("--logging_dir", default="logs")
    parser.add_argument("--local_files_only", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.use_plan_adapter and not args.plan_adapter_vocab_path:
        raise ValueError("--use_plan_adapter requires --plan_adapter_vocab_path.")
    if args.unet_train_mode == "jca_only" and not args.use_jca:
        raise ValueError("--unet_train_mode jca_only requires --use_jca.")
    if (
        args.unet_train_mode == "jca_only"
        and args.use_plan_adapter
        and not args.resume_from_checkpoint
        and not args.init_extensions_from
        and not args.init_plan_adapter_from
    ):
        raise ValueError(
            "jca_only would freeze a newly initialized Plan Adapter. "
            "Disable Plan Adapter or resume a checkpoint that already contains it."
        )
    initialization_requested = any(
        (
            args.init_extensions_from,
            args.init_jca_from,
            args.init_plan_adapter_from,
        )
    )
    if initialization_requested and args.resume_from_checkpoint:
        raise ValueError(
            "Extension initialization and --resume_from_checkpoint are mutually exclusive."
        )
    if args.init_extensions_from and (
        args.init_jca_from or args.init_plan_adapter_from
    ):
        raise ValueError(
            "Use either --init_extensions_from or the two component-specific "
            "initialization arguments."
        )
    if args.freeze_jca and not args.use_jca:
        raise ValueError("--freeze_jca requires --use_jca.")
    if args.freeze_plan_adapter and not args.use_plan_adapter:
        raise ValueError("--freeze_plan_adapter requires --use_plan_adapter.")
    if (
        args.freeze_jca
        and not (args.init_extensions_from or args.init_jca_from)
        and not args.resume_from_checkpoint
    ):
        raise ValueError("Do not freeze a newly initialized JCA.")
    if (
        args.freeze_plan_adapter
        and not (args.init_extensions_from or args.init_plan_adapter_from)
        and not args.resume_from_checkpoint
    ):
        raise ValueError("Do not freeze a newly initialized Plan Adapter.")
    if args.jca_scale_mode in {"region", "region_only", "region_query"} and not args.use_jca:
        raise ValueError(
            "Region-controlled --jca_scale_mode requires --use_jca."
        )
    if args.jca_scale_mode == "region" and args.stream_timestep_mode != "same":
        raise ValueError(
            "Region-modulated JCA currently requires --stream_timestep_mode same."
        )
    if not 0 <= args.region_gate_min <= 1:
        raise ValueError("region_gate_min must be in [0, 1].")
    if not 0 <= args.region_gate_dropout <= 1:
        raise ValueError("region_gate_dropout must be in [0, 1].")
    if args.region_query_scale < 0:
        raise ValueError("region_query_scale must be non-negative.")
    if not 0 <= args.region_query_dropout <= 1:
        raise ValueError("region_query_dropout must be in [0, 1].")
    if args.region_dilate_radius < 0 or args.region_blur_sigma < 0:
        raise ValueError("Region-prior dilation and blur must be non-negative.")
    if not 0 <= args.conditioning_dropout_prob <= 1 / 3:
        raise ValueError("conditioning_dropout_prob must be between 0 and 1/3.")
    if args.resolution % 8:
        raise ValueError("resolution must be divisible by 8.")
    if args.image_loss_weight < 0 or args.stream2_loss_weight < 0:
        raise ValueError("Loss weights must be non-negative.")
    if args.image_loss_weight + args.stream2_loss_weight == 0:
        raise ValueError("At least one loss weight must be positive.")
    if args.use_contour_loss and args.stream2_mode != "overlay":
        raise ValueError("Contour difference loss currently requires --stream2_mode overlay.")
    if args.contour_loss_weight < 0 or args.contour_loss_background_weight < 0:
        raise ValueError("Contour loss weights must be non-negative.")
    if args.contour_loss_warmup_steps < 0:
        raise ValueError("contour_loss_warmup_steps must be non-negative.")
    if args.contour_loss_mask_dilation < 0 or (
        args.contour_loss_mask_dilation > 1
        and args.contour_loss_mask_dilation % 2 == 0
    ):
        raise ValueError("contour_loss_mask_dilation must be 0, 1, or an odd integer.")
    if args.eval_every_steps < 0 or args.eval_num_samples < 1:
        raise ValueError("eval_every_steps must be non-negative and eval_num_samples positive.")
    if args.eval_num_inference_steps < 1:
        raise ValueError("eval_num_inference_steps must be positive.")
    if not 0 <= args.eval_difference_threshold <= 1:
        raise ValueError("eval_difference_threshold must be in [0, 1].")
    if args.eval_contour_dilation_radius < 0:
        raise ValueError("eval_contour_dilation_radius must be non-negative.")


def make_optimizer(groups: list[dict], args: argparse.Namespace):
    if args.use_8bit_adam:
        try:
            import bitsandbytes as bnb
        except ImportError as exc:
            raise ImportError("Install bitsandbytes to use --use_8bit_adam.") from exc
        optimizer_class = bnb.optim.AdamW8bit
    else:
        optimizer_class = torch.optim.AdamW
    return optimizer_class(
        groups,
        betas=(args.adam_beta1, args.adam_beta2),
        weight_decay=args.adam_weight_decay,
        eps=args.adam_epsilon,
    )


def print_json(title: str, payload) -> None:
    print(f"===== {title} =====")
    print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))
    print("=" * (len(title) + 12))


def runtime_config(args: argparse.Namespace) -> dict:
    return {
        "diffusers_version": "0.38.0",
        "pretrained_model_name_or_path": str(args.pretrained_model_name_or_path),
        "init_unet_from_pretrained": (
            str(args.init_unet_from_pretrained)
            if args.init_unet_from_pretrained
            else None
        ),
        "stream2_mode": args.stream2_mode,
        "stream_timestep_mode": args.stream_timestep_mode,
        "jca_stages": args.jca_stages if args.use_jca else [],
        "jca_scale": args.jca_scale if args.use_jca else 0.0,
        "jca_scale_mode": args.jca_scale_mode if args.use_jca else None,
        "jca_timestep_embed_dim": args.jca_timestep_embed_dim,
        "jca_timestep_hidden_dim": args.jca_timestep_hidden_dim,
        "region_dilate_radius": args.region_dilate_radius,
        "region_blur_sigma": args.region_blur_sigma,
        "region_gate_min": args.region_gate_min,
        "region_gate_dropout": args.region_gate_dropout,
        "region_adapter_channels": args.region_adapter_channels,
        "region_hidden_dim": args.region_hidden_dim,
        "region_jca_init_bias": args.region_jca_init_bias,
        "region_query_scale": args.region_query_scale,
        "region_query_dropout": args.region_query_dropout,
        "plan_adapter_num_tokens": (
            args.plan_adapter_num_tokens if args.use_plan_adapter else 0
        ),
        "scheme_tags_key": args.scheme_tags_key,
        "unet_train_mode": args.unet_train_mode,
        "freeze_jca": args.freeze_jca,
        "freeze_plan_adapter": args.freeze_plan_adapter,
        "use_contour_loss": args.use_contour_loss,
        "contour_loss_weight": args.contour_loss_weight,
        "contour_loss_background_weight": args.contour_loss_background_weight,
        "contour_loss_max_timestep": args.contour_loss_max_timestep,
        "contour_loss_warmup_steps": args.contour_loss_warmup_steps,
        "contour_loss_mask_dilation": args.contour_loss_mask_dilation,
        "use_augmentation": args.use_augmentation,
        "augmentation_hflip_prob": args.augmentation_hflip_prob,
        "augmentation_rotation_degrees": args.augmentation_rotation_degrees,
        "augmentation_translate_fraction": args.augmentation_translate_fraction,
        "augmentation_scale_min": args.augmentation_scale_min,
        "augmentation_scale_max": args.augmentation_scale_max,
        "augmentation_brightness": args.augmentation_brightness,
        "augmentation_contrast": args.augmentation_contrast,
        "condition_latent_mode": "mode",
        "target_latent_mode": "sample",
    }


def prune_checkpoints(output_dir: Path, limit: int) -> None:
    if limit <= 0:
        return
    checkpoints = sorted(
        output_dir.glob("checkpoint-*"),
        key=lambda path: int(path.name.split("-")[-1]),
    )
    while len(checkpoints) >= limit:
        import shutil

        shutil.rmtree(checkpoints.pop(0))


def save_checkpoint(
    accelerator: Accelerator,
    pipe,
    model: ExtendedIP2PModel,
    tag_vocab,
    args: argparse.Namespace,
    global_step: int,
) -> None:
    output_dir = Path(args.output_dir)
    checkpoint_dir = output_dir / f"checkpoint-{global_step}"
    if accelerator.is_main_process:
        prune_checkpoints(output_dir, args.checkpoints_total_limit)
    accelerator.wait_for_everyone()
    accelerator.save_state(checkpoint_dir / "accelerator_state")
    accelerator.wait_for_everyone()
    if not accelerator.is_main_process:
        return
    unwrapped = accelerator.unwrap_model(model)
    save_official_pipeline_with_unet(
        args.pretrained_model_name_or_path,
        checkpoint_dir / "pipeline",
        unwrapped.unet,
    )
    save_extensions(
        checkpoint_dir,
        jca=unwrapped.jca,
        plan_adapter=unwrapped.plan_adapter,
        tag_vocab=tag_vocab,
        runtime_config=runtime_config(args),
    )
    print(f"Saved strict checkpoint: {checkpoint_dir}")


def tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    array = (
        tensor.detach().float().cpu().clamp(-1, 1).add(1).mul(127.5)
        .round().to(torch.uint8).permute(1, 2, 0).numpy()
    )
    return Image.fromarray(array, mode="RGB")


def contour_mask_from_stream_difference(
    image: Image.Image,
    stream2: Image.Image,
    *,
    threshold: float,
) -> torch.Tensor:
    """Extract a binary contour proxy from the two generated RGB streams."""
    image_array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    stream2_array = np.asarray(stream2.convert("RGB"), dtype=np.float32) / 255.0
    difference = np.abs(stream2_array - image_array).mean(axis=-1)
    return torch.from_numpy((difference >= threshold).copy())


def dilate_binary_mask(mask: torch.Tensor, radius: int) -> torch.Tensor:
    if radius == 0:
        return mask.bool()
    kernel_size = 2 * radius + 1
    return (
        F.max_pool2d(
            mask.float().unsqueeze(0).unsqueeze(0),
            kernel_size=kernel_size,
            stride=1,
            padding=radius,
        )
        .squeeze(0)
        .squeeze(0)
        .bool()
    )


def binary_dice(prediction: torch.Tensor, target: torch.Tensor) -> float:
    prediction = prediction.bool()
    target = target.bool()
    numerator = 2 * torch.count_nonzero(prediction & target).item()
    denominator = torch.count_nonzero(prediction).item() + torch.count_nonzero(target).item()
    return float((numerator + 1e-6) / (denominator + 1e-6))


def contour_overlap_metrics(
    prediction: torch.Tensor,
    target: torch.Tensor,
    *,
    dilation_radius: int,
) -> dict[str, float]:
    """Return exact and position-tolerant Dice for thin, generated contours."""
    prediction = prediction.bool()
    target = target.bool()
    prediction_dilated = dilate_binary_mask(prediction, dilation_radius)
    target_dilated = dilate_binary_mask(target, dilation_radius)
    # Dilating both masks makes this score robust to the 1-2 pixel shifts that
    # are expected when a line is recovered from independently generated streams.
    return {
        "contour_dice": binary_dice(prediction, target),
        "contour_tolerant_dice": binary_dice(prediction_dilated, target_dilated),
        "prediction_area_fraction": float(prediction.float().mean()),
        "target_area_fraction": float(target.float().mean()),
    }


def save_best_contour_checkpoint(
    pipe,
    model: ExtendedIP2PModel,
    tag_vocab,
    args: argparse.Namespace,
    *,
    output_dir: Path,
    metrics: dict[str, float],
) -> Path:
    """Save an inference-ready best model; optimizer state remains in regular checkpoints."""
    best_dir = output_dir / "best_contour"
    if best_dir.exists():
        shutil.rmtree(best_dir)
    save_official_pipeline_with_unet(
        args.pretrained_model_name_or_path, best_dir / "pipeline", model.unet
    )
    save_extensions(
        best_dir,
        jca=model.jca,
        plan_adapter=model.plan_adapter,
        tag_vocab=tag_vocab,
        runtime_config=runtime_config(args),
    )
    with (best_dir / "contour_evaluation.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, ensure_ascii=False, indent=2)
    return best_dir


@torch.no_grad()
def run_contour_checkpoint_evaluation(
    pipe,
    model: ExtendedIP2PModel,
    dataset: TPDualStreamDataset,
    *,
    global_step: int,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate stream-difference contours on a fixed, held-out sample subset."""
    was_training = model.training
    model.eval()
    per_sample = []
    for index in range(min(args.eval_num_samples, len(dataset))):
        sample = dataset[index]
        features = (
            sample["scheme_feature"].unsqueeze(0)
            if model.plan_adapter is not None
            else None
        )
        result = run_extended_dual_stream(
            pipe,
            model,
            image_prompts=[sample["image_prompt"]],
            stream2_prompts=[sample["stream2_prompt"]],
            image_conditions=[tensor_to_pil(sample["pre_image"])],
            stream2_conditions=[tensor_to_pil(sample["pre_stream2"])],
            scheme_features=features,
            region_priors=sample["region_prior"].unsqueeze(0),
            num_inference_steps=args.eval_num_inference_steps,
            guidance_scale=args.eval_guidance_scale,
            image_guidance_scale=args.eval_image_guidance_scale,
            generator=torch.Generator(device=device).manual_seed(args.seed + index),
        )
        prediction = contour_mask_from_stream_difference(
            result.image[0], result.stream2[0], threshold=args.eval_difference_threshold
        )
        target = sample["post_contour_mask"].squeeze(0) >= 0.5
        metrics = contour_overlap_metrics(
            prediction,
            target,
            dilation_radius=args.eval_contour_dilation_radius,
        )
        metrics["case_id"] = sample["case_id"]
        per_sample.append(metrics)
    if was_training:
        model.train()
    if not per_sample:
        raise RuntimeError("Contour evaluation dataset is empty.")
    result = {
        "step": global_step,
        "num_samples": len(per_sample),
        "difference_threshold": args.eval_difference_threshold,
        "dilation_radius": args.eval_contour_dilation_radius,
    }
    for name in (
        "contour_dice",
        "contour_tolerant_dice",
        "prediction_area_fraction",
        "target_area_fraction",
    ):
        result[name] = sum(float(item[name]) for item in per_sample) / len(per_sample)
    result["samples"] = per_sample
    return result


@torch.no_grad()
def run_training_visualization(
    pipe,
    model: ExtendedIP2PModel,
    dataset: TPDualStreamDataset,
    *,
    output_dir: Path,
    global_step: int,
    args: argparse.Namespace,
    device: torch.device,
) -> None:
    output_dir = output_dir / "train_visualization" / f"step-{global_step}"
    output_dir.mkdir(parents=True, exist_ok=True)
    was_training = model.training
    model.eval()
    for index in range(min(args.vis_num_samples, len(dataset))):
        sample = dataset[index]
        image_condition = tensor_to_pil(sample["pre_image"])
        image_target = tensor_to_pil(sample["post_image"])
        stream2_condition = tensor_to_pil(sample["pre_stream2"])
        stream2_target = tensor_to_pil(sample["post_stream2"])
        seed = args.seed + index
        if model.jca is None and model.plan_adapter is None:
            result = run_official_independent_streams(
                pipe,
                image_prompt=sample["image_prompt"],
                stream2_prompt=sample["stream2_prompt"],
                image_condition=image_condition,
                stream2_condition=stream2_condition,
                num_inference_steps=args.vis_num_inference_steps,
                guidance_scale=args.vis_guidance_scale,
                image_guidance_scale=args.vis_image_guidance_scale,
                image_generator=torch.Generator(device=device).manual_seed(seed),
                stream2_generator=torch.Generator(device=device).manual_seed(seed),
            )
        else:
            features = (
                sample["scheme_feature"].unsqueeze(0)
                if model.plan_adapter is not None
                else None
            )
            result = run_extended_dual_stream(
                pipe,
                model,
                image_prompts=[sample["image_prompt"]],
                stream2_prompts=[sample["stream2_prompt"]],
                image_conditions=[image_condition],
                stream2_conditions=[stream2_condition],
                scheme_features=features,
                region_priors=sample["region_prior"].unsqueeze(0),
                num_inference_steps=args.vis_num_inference_steps,
                guidance_scale=args.vis_guidance_scale,
                image_guidance_scale=args.vis_image_guidance_scale,
                generator=torch.Generator(device=device).manual_seed(seed),
            )
        ground_truth_difference = ImageChops.difference(
            stream2_target.convert("RGB"), image_target.convert("RGB")
        )
        generated_difference = ImageChops.difference(
            result.stream2[0].convert("RGB"), result.image[0].convert("RGB")
        )
        tiles = [
            ("image condition", image_condition),
            ("image GT", image_target),
            ("image output", result.image[0]),
            ("GT |stream2-image|", ground_truth_difference),
            ("stream2 condition", stream2_condition),
            ("stream2 GT", stream2_target),
            ("stream2 output", result.stream2[0]),
            ("generated |stream2-image|", generated_difference),
        ]
        width, height = image_condition.size
        header = 36
        tile_height = height + header
        panel = Image.new("RGB", (4 * width, 2 * tile_height), "white")
        draw = ImageDraw.Draw(panel)
        for tile_index, (label, image) in enumerate(tiles):
            column = tile_index % 4
            row = tile_index // 4
            x = column * width
            y = row * tile_height
            draw.text((x + 8, y + 8), label, fill="black")
            panel.paste(image.resize((width, height)), (x, y + header))
        panel.save(output_dir / f"{index:04d}_{sample['case_id']}.png")
    if was_training:
        model.train()
    print(f"Saved training visualization: {output_dir}")


def main() -> None:
    args = parse_args()
    validate_args(args)
    assert_runtime_versions()
    set_seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        log_with=None if args.report_to == "none" else args.report_to,
        project_config=ProjectConfiguration(
            project_dir=args.output_dir,
            logging_dir=output_dir / args.logging_dir,
        ),
    )
    if args.allow_tf32 and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True

    # Trainable weights stay FP32; Accelerator applies autocast during forward.
    load_dtype = torch.float32
    pipe = load_official_pipeline(
        args.pretrained_model_name_or_path,
        init_unet_from_pretrained=args.init_unet_from_pretrained,
        torch_dtype=load_dtype,
        local_files_only=args.local_files_only,
    )
    tokenizer = pipe.tokenizer
    text_encoder = pipe.text_encoder
    vae = pipe.vae
    unet = pipe.unet
    print_json(
        "OFFICIAL UNET LOAD CHECK",
        inspect_loaded_unet(
            args.init_unet_from_pretrained or args.pretrained_model_name_or_path,
            unet,
        ),
    )
    text_encoder.requires_grad_(False)
    vae.requires_grad_(False)
    if args.gradient_checkpointing:
        unet.enable_gradient_checkpointing()

    tag_vocab = (
        load_tag_vocab(args.plan_adapter_vocab_path)
        if args.use_plan_adapter
        else None
    )
    plan_adapter = (
        SurgicalPlanAdapter(
            input_dim=len(tag_vocab),
            cross_attention_dim=int(unet.config.cross_attention_dim),
            num_tokens=args.plan_adapter_num_tokens,
            hidden_dim=args.plan_adapter_hidden_dim,
        )
        if args.use_plan_adapter
        else None
    )
    jca = (
        JCAController(
            unet,
            args.jca_stages,
            scale=args.jca_scale,
            scale_mode=args.jca_scale_mode,
            timestep_embed_dim=args.jca_timestep_embed_dim,
            timestep_hidden_dim=args.jca_timestep_hidden_dim,
            num_train_timesteps=1000,
        )
        if args.use_jca
        else None
    )
    model = ExtendedIP2PModel(unet, jca=jca, plan_adapter=plan_adapter)
    if jca is not None and args.jca_scale_mode == "region":
        jca.enable_region_modulation(
            plan_dim=int(unet.config.cross_attention_dim),
            hidden_dim=args.region_hidden_dim,
            base_channels=args.region_adapter_channels,
            gate_min=args.region_gate_min,
            init_bias=args.region_jca_init_bias,
            gate_dropout=args.region_gate_dropout,
        )
    if jca is not None and args.jca_scale_mode == "region_only":
        jca.enable_region_only_modulation(
            base_channels=args.region_adapter_channels,
            gate_min=args.region_gate_min,
            gate_dropout=args.region_gate_dropout,
        )
    if jca is not None and args.jca_scale_mode == "region_query":
        jca.enable_region_query(
            base_channels=args.region_adapter_channels,
            query_scale=args.region_query_scale,
            dropout=args.region_query_dropout,
        )
    if args.init_extensions_from or args.init_jca_from or args.init_plan_adapter_from:
        common_root = (
            Path(args.init_extensions_from) if args.init_extensions_from else None
        )
        jca_root = Path(args.init_jca_from) if args.init_jca_from else common_root
        plan_root = (
            Path(args.init_plan_adapter_from)
            if args.init_plan_adapter_from
            else common_root
        )
        loaded_extensions = []
        if jca is not None and jca_root is not None and (jca_root / "jca").is_dir():
            print_json(
                "INITIAL JCA LOAD CHECK",
                load_jca_weights(jca, jca_root),
            )
            loaded_extensions.append("jca")
        if (
            plan_adapter is not None
            and plan_root is not None
            and (plan_root / "plan_adapter").is_dir()
        ):
            print_json(
                "INITIAL PLAN ADAPTER LOAD CHECK",
                load_plan_adapter_weights(
                    plan_adapter, plan_root, tag_vocab
                ),
            )
            loaded_extensions.append("plan_adapter")
        if args.freeze_jca and "jca" not in loaded_extensions:
            raise RuntimeError("Frozen JCA was not found in --init_extensions_from.")
        if args.freeze_plan_adapter and "plan_adapter" not in loaded_extensions:
            raise RuntimeError(
                "Frozen Plan Adapter was not found in --init_extensions_from."
            )
        print_json(
            "EXTENSION INITIALIZATION",
            {
                "jca_source": str(jca_root) if jca_root else None,
                "plan_adapter_source": str(plan_root) if plan_root else None,
                "loaded": loaded_extensions,
                "newly_initialized": [
                    name
                    for name, module in (
                        ("jca", jca),
                        ("plan_adapter", plan_adapter),
                    )
                    if module is not None and name not in loaded_extensions
                ],
            },
        )
    configure_trainable_parameters(
        model,
        args.unet_train_mode,
        freeze_jca=args.freeze_jca,
        freeze_plan_adapter=args.freeze_plan_adapter,
    )
    weight_dtype = resolve_dtype(
        "fp32" if args.mixed_precision == "no" else args.mixed_precision
    )
    optimizer_groups, optimizer_report = build_optimizer_groups(
        model,
        unet_learning_rate=args.learning_rate,
        jca_learning_rate=args.jca_learning_rate,
        plan_adapter_learning_rate=args.plan_adapter_learning_rate,
    )
    print_json("OFFICIAL PIPELINE SOURCE", runtime_config(args))
    if jca is not None:
        print_json("JCA MODULE CHECK", jca.report())
    print_json("PARAMETER STATUS", parameter_status(model))
    print_json("OPTIMIZER GROUPS", optimizer_report)
    if args.report_to != "none":
        accelerator.init_trackers(
            "official_ip2p_dualstream",
            config={
                **runtime_config(args),
                "learning_rate": args.learning_rate,
                "jca_learning_rate": args.jca_learning_rate,
                "plan_adapter_learning_rate": args.plan_adapter_learning_rate,
                "train_batch_size": args.train_batch_size,
                "gradient_accumulation_steps": args.gradient_accumulation_steps,
            },
        )

    dataset = TPDualStreamDataset(
        args.data_root_path,
        tokenizer,
        split=args.split,
        manifest_path=args.manifest_path,
        resolution=args.resolution,
        stream2_mode=args.stream2_mode,
        image_text_prefix=args.image_text_prefix,
        stream2_text_prefix=args.stream2_text_prefix,
        plan_text_key=args.plan_text_key,
        tag_vocab=tag_vocab,
        scheme_tags_key=args.scheme_tags_key,
        overlay_color=args.overlay_color,
        overlay_alpha=args.overlay_alpha,
        overlay_threshold=args.overlay_threshold,
        use_augmentation=args.use_augmentation,
        augmentation_hflip_prob=args.augmentation_hflip_prob,
        augmentation_rotation_degrees=args.augmentation_rotation_degrees,
        augmentation_translate_fraction=args.augmentation_translate_fraction,
        augmentation_scale_min=args.augmentation_scale_min,
        augmentation_scale_max=args.augmentation_scale_max,
        augmentation_brightness=args.augmentation_brightness,
        augmentation_contrast=args.augmentation_contrast,
        use_region_jca=args.jca_scale_mode in {"region", "region_only", "region_query"},
        region_dilate_radius=args.region_dilate_radius,
        region_blur_sigma=args.region_blur_sigma,
    )
    visualization_dataset = None
    if args.vis_every_steps > 0:
        visualization_dataset = TPDualStreamDataset(
            args.data_root_path,
            tokenizer,
            split=args.vis_split,
            manifest_path=args.vis_manifest_path,
            resolution=args.resolution,
            stream2_mode=args.stream2_mode,
            image_text_prefix=args.image_text_prefix,
            stream2_text_prefix=args.stream2_text_prefix,
            plan_text_key=args.plan_text_key,
            tag_vocab=tag_vocab,
            scheme_tags_key=args.scheme_tags_key,
            overlay_color=args.overlay_color,
            overlay_alpha=args.overlay_alpha,
            overlay_threshold=args.overlay_threshold,
            use_region_jca=args.jca_scale_mode in {"region", "region_only", "region_query"},
            region_dilate_radius=args.region_dilate_radius,
            region_blur_sigma=args.region_blur_sigma,
        )
    evaluation_dataset = None
    if args.eval_every_steps > 0:
        evaluation_dataset = TPDualStreamDataset(
            args.data_root_path,
            tokenizer,
            split=args.eval_split,
            manifest_path=args.eval_manifest_path,
            resolution=args.resolution,
            stream2_mode=args.stream2_mode,
            image_text_prefix=args.image_text_prefix,
            stream2_text_prefix=args.stream2_text_prefix,
            plan_text_key=args.plan_text_key,
            tag_vocab=tag_vocab,
            scheme_tags_key=args.scheme_tags_key,
            overlay_color=args.overlay_color,
            overlay_alpha=args.overlay_alpha,
            overlay_threshold=args.overlay_threshold,
            use_region_jca=args.jca_scale_mode in {"region", "region_only", "region_query"},
            region_dilate_radius=args.region_dilate_radius,
            region_blur_sigma=args.region_blur_sigma,
        )
    dataloader = DataLoader(
        dataset,
        shuffle=True,
        collate_fn=dual_stream_collate,
        batch_size=args.train_batch_size,
        num_workers=args.dataloader_num_workers,
        pin_memory=True,
    )
    optimizer = make_optimizer(optimizer_groups, args)
    updates_per_epoch = math.ceil(len(dataloader) / args.gradient_accumulation_steps)
    max_steps = min(args.max_train_steps, args.num_train_epochs * updates_per_epoch)
    lr_scheduler = get_scheduler(
        args.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=args.lr_warmup_steps * accelerator.num_processes,
        num_training_steps=max_steps * accelerator.num_processes,
    )
    model, optimizer, dataloader, lr_scheduler = accelerator.prepare(
        model, optimizer, dataloader, lr_scheduler
    )
    device = accelerator.device
    vae.to(device=device, dtype=weight_dtype)
    text_encoder.to(device=device, dtype=weight_dtype)
    noise_scheduler = DDPMScheduler.from_pretrained(
        args.pretrained_model_name_or_path,
        subfolder="scheduler",
        local_files_only=args.local_files_only,
    )

    global_step = 0
    first_epoch = 0
    resume_step = 0
    if args.resume_from_checkpoint:
        checkpoint = Path(args.resume_from_checkpoint)
        manifest = read_extension_manifest(checkpoint)
        expected = runtime_config(args)
        for key in ("use_jca", "use_plan_adapter"):
            expected[key] = getattr(args, key)
        for key in ("use_jca", "use_plan_adapter", "stream2_mode", "stream_timestep_mode"):
            if manifest.get(key) != expected.get(key):
                raise RuntimeError(
                    f"Resume config mismatch for {key}: {manifest.get(key)} != {expected.get(key)}"
                )
        accelerator.load_state(checkpoint / "accelerator_state")
        global_step = int(checkpoint.name.split("-")[-1])
        first_epoch = global_step // updates_per_epoch
        resume_global_step = global_step * args.gradient_accumulation_steps
        resume_step = resume_global_step % (
            updates_per_epoch * args.gradient_accumulation_steps
        )
        unwrapped = accelerator.unwrap_model(model)
        if unwrapped.jca is not None:
            print_json("JCA LOAD CHECK", load_jca_weights(unwrapped.jca, checkpoint))
        if unwrapped.plan_adapter is not None:
            print_json(
                "PLAN ADAPTER LOAD CHECK",
                load_plan_adapter_weights(
                    unwrapped.plan_adapter, checkpoint, tag_vocab
                ),
            )

    best_contour_score = float("-inf")
    best_metrics_path = output_dir / "best_contour" / "contour_evaluation.json"
    if best_metrics_path.is_file():
        with best_metrics_path.open("r", encoding="utf-8") as handle:
            previous_best_metrics = json.load(handle)
        best_contour_score = float(
            previous_best_metrics.get("contour_tolerant_dice", float("-inf"))
        )
        print(
            "Existing best contour checkpoint: "
            f"step={previous_best_metrics.get('step')}, "
            f"tolerant_dice={best_contour_score:.6f}"
        )

    frozen_snapshot = frozen_version_snapshot(accelerator.unwrap_model(model))
    progress = tqdm(
        total=max_steps,
        initial=global_step,
        disable=not accelerator.is_local_main_process,
        desc="Steps",
    )
    first_step_audited = False
    optimizer.zero_grad(set_to_none=True)
    for epoch in range(first_epoch, args.num_train_epochs):
        model.train()
        for step, batch in enumerate(dataloader):
            if (
                args.resume_from_checkpoint
                and epoch == first_epoch
                and step < resume_step
            ):
                continue
            with accelerator.accumulate(model):
                # 此处数据被按batch通道拼接，然后处理
                post_targets = torch.cat(
                    [batch["post_image"], batch["post_stream2"]], dim=0
                ).to(device=device, dtype=weight_dtype)
                target_latents = vae.encode(post_targets).latent_dist.sample()
                target_latents = target_latents * vae.config.scaling_factor
                batch_size = batch["post_image"].shape[0]
                image_latents, stream2_latents = target_latents.chunk(2, dim=0)
                image_noise = torch.randn_like(image_latents)
                stream2_noise = torch.randn_like(stream2_latents)
                image_timesteps, stream2_timesteps = sample_stream_timesteps(
                    batch_size,
                    noise_scheduler.config.num_train_timesteps,
                    args.stream_timestep_mode,
                    device=device,
                )
                timesteps = torch.cat([image_timesteps, stream2_timesteps], dim=0)
                noise = torch.cat([image_noise, stream2_noise], dim=0)
                noisy_latents = noise_scheduler.add_noise(
                    target_latents, noise, timesteps
                )

                input_ids = torch.cat(
                    [batch["image_input_ids"], batch["stream2_input_ids"]], dim=0
                ).to(device)
                encoder_hidden_states = text_encoder(
                    input_ids, return_dict=False
                )[0]
                # 作为条件的图像，也是batch纬度拼接
                condition_pixels = torch.cat(
                    [batch["pre_image"], batch["pre_stream2"]], dim=0
                ).to(device=device, dtype=weight_dtype)
                condition_latents = vae.encode(condition_pixels).latent_dist.mode()     # 此时条件图使用的是mode

                drop_text = None
                case_keep_image = torch.ones(
                    batch_size, device=device, dtype=condition_latents.dtype
                )
                probability = args.conditioning_dropout_prob
                if probability is not None and probability > 0:
                    random_p = torch.rand(batch_size, device=device)
                    drop_text = random_p < 2 * probability
                    stream_drop_text = torch.cat([drop_text, drop_text], dim=0)
                    null_ids = tokenizer(
                        [""] * (2 * batch_size),
                        max_length=tokenizer.model_max_length,
                        padding="max_length",
                        truncation=True,
                        return_tensors="pt",
                    ).input_ids.to(device)
                    null_hidden = text_encoder(null_ids, return_dict=False)[0]
                    encoder_hidden_states = torch.where(
                        stream_drop_text.view(-1, 1, 1),
                        null_hidden,
                        encoder_hidden_states,
                    )
                    case_keep_image = 1 - (
                        (random_p >= probability).to(condition_latents.dtype)
                        * (random_p < 3 * probability).to(condition_latents.dtype)
                    )
                    keep_image = torch.cat(
                        [case_keep_image, case_keep_image], dim=0
                    )
                    condition_latents = (
                        condition_latents * keep_image.view(-1, 1, 1, 1)
                    )

                # 噪声和条件图纬度拼接，输入纬度为8
                unet_input = torch.cat([noisy_latents, condition_latents], dim=1)
                
                # 预测
                prediction = model(
                    unet_input,
                    timesteps,
                    encoder_hidden_states,
                    scheme_features=batch["scheme_feature"],
                    drop_text=drop_text,
                    region_priors=(
                        batch["region_prior"].to(
                            device=device, dtype=weight_dtype
                        )
                        * case_keep_image.to(weight_dtype).view(-1, 1, 1, 1)
                    ),
                )

                # 预测结果拆开，用于分别算loss
                image_prediction, stream2_prediction = prediction.chunk(2, dim=0)
                if noise_scheduler.config.prediction_type == "epsilon":
                    target = noise
                elif noise_scheduler.config.prediction_type == "v_prediction":
                    target = noise_scheduler.get_velocity(
                        target_latents, noise, timesteps
                    )
                else:
                    raise ValueError(
                        f"Unsupported prediction type: "
                        f"{noise_scheduler.config.prediction_type}"
                    )

                # GT目标也拆开，用于分别计算loss
                image_target, stream2_target = target.chunk(2, dim=0)
                
                # 计算两个流的loss
                image_loss = F.mse_loss(
                    image_prediction.float(), image_target.float(), reduction="mean"
                )
                stream2_loss = F.mse_loss(
                    stream2_prediction.float(), stream2_target.float(), reduction="mean"
                )

                # 最终的loss为加权合并
                loss = (
                    args.image_loss_weight * image_loss
                    + args.stream2_loss_weight * stream2_loss
                )
                contour_loss = prediction.float().sum() * 0.0
                contour_metrics = {
                    "foreground": contour_loss.detach(),
                    "background": contour_loss.detach(),
                    "eligible_fraction": contour_loss.detach(),
                }
                current_contour_weight = 0.0
                if args.use_contour_loss:
                    current_contour_weight = effective_warmup_weight(
                        args.contour_loss_weight,
                        global_step,
                        args.contour_loss_warmup_steps,
                    )
                    if current_contour_weight > 0:
                        contour_loss, contour_metrics = decoded_overlay_contour_loss(
                            model_output=prediction,
                            noisy_latents=noisy_latents,
                            timesteps=timesteps,
                            image_timesteps=image_timesteps,
                            stream2_timesteps=stream2_timesteps,
                            post_images=post_targets[:batch_size],
                            post_overlays=post_targets[batch_size:],
                            post_contour_masks=batch["post_contour_mask"].to(
                                device=device, dtype=torch.float32
                            ),
                            noise_scheduler=noise_scheduler,
                            vae=vae,
                            max_timestep=args.contour_loss_max_timestep,
                            background_weight=args.contour_loss_background_weight,
                            mask_dilation=args.contour_loss_mask_dilation,
                        )
                        loss = loss + current_contour_weight * contour_loss

                # 优化梯度
                accelerator.backward(loss)

                if accelerator.sync_gradients:
                    if not first_step_audited:
                        audit = gradient_audit(accelerator.unwrap_model(model))
                        print_json("FIRST BACKWARD GRADIENT AUDIT", audit)
                    trainable = [
                        parameter
                        for parameter in model.parameters()
                        if parameter.requires_grad
                    ]
                    if args.max_grad_norm > 0:
                        accelerator.clip_grad_norm_(trainable, args.max_grad_norm)
                    optimizer.step()
                    lr_scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    if not first_step_audited:
                        assert_frozen_unchanged(
                            accelerator.unwrap_model(model), frozen_snapshot
                        )
                        print("Frozen parameter version audit: PASSED")
                        first_step_audited = True
                    global_step += 1
                    progress.update(1)
                    unwrapped_model = accelerator.unwrap_model(model)
                    jca_modulation_statistics = (
                        unwrapped_model.jca.modulation_statistics()
                        if unwrapped_model.jca is not None
                        else {}
                    )
                    progress_values = dict(
                        loss=float(loss.detach()),
                        image_loss=float(image_loss.detach()),
                        stream2_loss=float(stream2_loss.detach()),
                        contour_loss=float(contour_loss.detach()),
                        contour_weight=current_contour_weight,
                        lr=lr_scheduler.get_last_lr(),
                    )
                    if unwrapped_model.jca is not None:
                        if unwrapped_model.jca.scale_mode == "timestep":
                            progress_values.update(
                                {
                                    "jca_scale_mean": jca_modulation_statistics[
                                        "scale_mean"
                                    ],
                                    "jca_t_mean": jca_modulation_statistics[
                                        "timestep_mean"
                                    ],
                                    "jca_scale_min": jca_modulation_statistics[
                                        "scale_min"
                                    ],
                                    "jca_scale_max": jca_modulation_statistics[
                                        "scale_max"
                                    ],
                                    "jca_scale_t0": jca_modulation_statistics[
                                        "scale_t0"
                                    ],
                                    "jca_scale_t500": jca_modulation_statistics[
                                        "scale_t500"
                                    ],
                                    "jca_scale_t999": jca_modulation_statistics[
                                        "scale_t999"
                                    ],
                                }
                            )
                        elif unwrapped_model.jca.scale_mode == "region":
                            progress_values.update(
                                {
                                    "jca_region_active": jca_modulation_statistics[
                                        "region_active"
                                    ],
                                    "jca_t_mean": jca_modulation_statistics.get(
                                        "timestep_mean", 0.0
                                    ),
                                    "jca_region_gate": jca_modulation_statistics.get(
                                        "region_gate_mean", 0.0
                                    ),
                                    "jca_region_rho_img": jca_modulation_statistics.get(
                                        "region_rho_image_mean", 0.0
                                    ),
                                    "jca_region_rho_s2": jca_modulation_statistics.get(
                                        "region_rho_stream2_mean", 0.0
                                    ),
                                    "jca_eff_scale_img": jca_modulation_statistics.get(
                                        "region_effective_scale_image_mean", 0.0
                                    ),
                                    "jca_eff_scale_s2": jca_modulation_statistics.get(
                                        "region_effective_scale_stream2_mean", 0.0
                                    ),
                                }
                            )
                        elif unwrapped_model.jca.scale_mode == "region_only":
                            progress_values.update(
                                {
                                    "jca_region_active": jca_modulation_statistics[
                                        "region_active"
                                    ],
                                    "jca_region_gate": jca_modulation_statistics.get(
                                        "region_gate_mean", 1.0
                                    ),
                                    "jca_eff_scale": jca_modulation_statistics.get(
                                        "region_effective_scale_mean",
                                        jca_modulation_statistics.get(
                                            "region_effective_scale_image_mean",
                                            unwrapped_model.jca.scale,
                                        ),
                                    ),
                                }
                            )
                        elif unwrapped_model.jca.scale_mode == "region_query":
                            progress_values.update(
                                {
                                    "jca_region_query_active": (
                                        jca_modulation_statistics.get(
                                            "region_query_active", 0.0
                                        )
                                    ),
                                    "jca_region_query_rms": (
                                        jca_modulation_statistics.get(
                                            "region_query_rms_mean", 0.0
                                        )
                                    ),
                                    "jca_region_query_mean": (
                                        jca_modulation_statistics.get(
                                            "region_query_mean", 0.0
                                        )
                                    ),
                                    "jca_region_query_abs": (
                                        jca_modulation_statistics.get(
                                            "region_query_abs_mean", 0.0
                                        )
                                    ),
                                    "jca_region_query_wabs": (
                                        jca_modulation_statistics.get(
                                            "region_query_projection_abs_mean", 0.0
                                        )
                                    ),
                                }
                            )
                    progress.set_postfix(**progress_values)
                    if args.report_to != "none":
                        accelerator.log(
                            {
                                "train/loss": float(loss.detach()),
                                "train/image_loss": float(image_loss.detach()),
                                "train/stream2_loss": float(stream2_loss.detach()),
                                "train/contour_loss": float(contour_loss.detach()),
                                "train/contour_loss_weight": current_contour_weight,
                                "train/contour_loss_foreground": float(
                                    contour_metrics["foreground"]
                                ),
                                "train/contour_loss_background": float(
                                    contour_metrics["background"]
                                ),
                                "train/contour_loss_eligible_fraction": float(
                                    contour_metrics["eligible_fraction"]
                                ),
                                **{
                                    f"train/jca_{name}": value
                                    for name, value in jca_modulation_statistics.items()
                                },
                                **{
                                    f"train/lr_{index}": learning_rate
                                    for index, learning_rate in enumerate(
                                        lr_scheduler.get_last_lr()
                                    )
                                },
                            },
                            step=global_step,
                        )

                    if (
                        args.checkpointing_steps > 0
                        and global_step % args.checkpointing_steps == 0
                    ):
                        accelerator.wait_for_everyone()
                        save_checkpoint(
                            accelerator,
                            pipe,
                            accelerator.unwrap_model(model),
                            tag_vocab,
                            args,
                            global_step,
                        )
                    if (
                        evaluation_dataset is not None
                        and global_step % args.eval_every_steps == 0
                    ):
                        accelerator.wait_for_everyone()
                        if accelerator.is_main_process:
                            unwrapped = accelerator.unwrap_model(model)
                            pipe.unet = unwrapped.unet
                            with accelerator.autocast():
                                evaluation_metrics = run_contour_checkpoint_evaluation(
                                    pipe,
                                    unwrapped,
                                    evaluation_dataset,
                                    global_step=global_step,
                                    args=args,
                                    device=device,
                                )
                            evaluation_path = output_dir / "contour_evaluations.jsonl"
                            with evaluation_path.open("a", encoding="utf-8") as handle:
                                handle.write(json.dumps(evaluation_metrics, ensure_ascii=False) + "\n")
                            score = evaluation_metrics["contour_tolerant_dice"]
                            print_json("CONTOUR CHECKPOINT EVALUATION", evaluation_metrics)
                            if score > best_contour_score:
                                best_contour_score = score
                                best_dir = save_best_contour_checkpoint(
                                    pipe,
                                    unwrapped,
                                    tag_vocab,
                                    args,
                                    output_dir=output_dir,
                                    metrics=evaluation_metrics,
                                )
                                print(
                                    "Saved new best contour checkpoint: "
                                    f"{best_dir} (tolerant_dice={score:.6f})"
                                )
                            if args.report_to != "none":
                                accelerator.log(
                                    {
                                        "eval/contour_dice": evaluation_metrics["contour_dice"],
                                        "eval/contour_tolerant_dice": score,
                                        "eval/prediction_area_fraction": evaluation_metrics[
                                            "prediction_area_fraction"
                                        ],
                                    },
                                    step=global_step,
                                )
                        accelerator.wait_for_everyone()
                    if (
                        visualization_dataset is not None
                        and global_step % args.vis_every_steps == 0
                    ):
                        accelerator.wait_for_everyone()
                        if accelerator.is_main_process:
                            unwrapped = accelerator.unwrap_model(model)
                            pipe.unet = unwrapped.unet
                            with accelerator.autocast():
                                run_training_visualization(
                                    pipe,
                                    unwrapped,
                                    visualization_dataset,
                                    output_dir=output_dir,
                                    global_step=global_step,
                                    args=args,
                                    device=device,
                                )
                    if global_step >= max_steps:
                        break
        if global_step >= max_steps:
            break

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        final_dir = output_dir / "final"
        unwrapped = accelerator.unwrap_model(model)
        save_official_pipeline_with_unet(
            args.pretrained_model_name_or_path,
            final_dir / "pipeline",
            unwrapped.unet,
        )
        save_extensions(
            final_dir,
            jca=unwrapped.jca,
            plan_adapter=unwrapped.plan_adapter,
            tag_vocab=tag_vocab,
            runtime_config=runtime_config(args),
        )
        print(f"Training complete. Final model saved to {final_dir}")
    accelerator.end_training()


if __name__ == "__main__":
    main()
