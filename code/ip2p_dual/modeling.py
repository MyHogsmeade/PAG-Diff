from __future__ import annotations

from typing import Optional

import torch
from torch import nn

from .jca import JCAController
from .plan_adapter import (
    SurgicalPlanAdapter,
    append_training_plan_tokens,
    make_training_plan_tokens,
)


def sample_stream_timesteps(
    batch_size: int,
    num_train_timesteps: int,
    mode: str,
    *,
    device: torch.device,
    generator: Optional[torch.Generator] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if mode not in {"same", "independent"}:
        raise ValueError("stream_timestep_mode must be same or independent.")
    image_timesteps = torch.randint(
        0,
        num_train_timesteps,
        (batch_size,),
        device=device,
        generator=generator,
    ).long()

    # 训练时采样时间步，使用的是相同的还是不同的
    if mode == "same":
        return image_timesteps, image_timesteps.clone()
    stream2_timesteps = torch.randint(
        0,
        num_train_timesteps,
        (batch_size,),
        device=device,
        generator=generator,
    ).long()
    return image_timesteps, stream2_timesteps


class ExtendedIP2PModel(nn.Module):
    """A thin owner around the untouched official UNet and optional extensions."""

    def __init__(
        self,
        unet: nn.Module,
        *,
        jca: Optional[JCAController] = None,
        plan_adapter: Optional[SurgicalPlanAdapter] = None,
    ) -> None:
        super().__init__()
        self.unet = unet
        self.jca = jca
        self.plan_adapter = plan_adapter

    # 将方案用新的方式编码后加入tokens
    def add_training_plan_tokens(
        self,
        encoder_hidden_states: torch.Tensor,
        scheme_features: Optional[torch.Tensor],
        drop_text: Optional[torch.Tensor],
    ) -> torch.Tensor:
        return append_training_plan_tokens(
            encoder_hidden_states,
            self.plan_adapter,
            scheme_features,
            drop_text=drop_text,
        )

    def forward(
        self,
        sample: torch.Tensor,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        scheme_features: Optional[torch.Tensor] = None,
        drop_text: Optional[torch.Tensor] = None,
        region_priors: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        plan_tokens = None
        if self.plan_adapter is not None:
            if scheme_features is None:
                raise ValueError("Plan Adapter requires scheme_features.")
            plan_tokens = make_training_plan_tokens(
                self.plan_adapter,
                scheme_features,
                dtype=encoder_hidden_states.dtype,
                device=encoder_hidden_states.device,
                drop_text=drop_text,
            )
            encoder_hidden_states = torch.cat(
                [
                    encoder_hidden_states,
                    torch.cat([plan_tokens, plan_tokens], dim=0),
                ],
                dim=1,
            )
        if self.jca is not None:
            self.jca.set_conditioning(
                timesteps=timestep,
                region_priors=region_priors,
                plan_tokens=plan_tokens,
            )
        return self.unet(
            sample,
            timestep,
            encoder_hidden_states=encoder_hidden_states,
            return_dict=False,
        )[0]


def configure_trainable_parameters(
    model: ExtendedIP2PModel,
    mode: str,
    *,
    freeze_jca: bool = False,
    freeze_plan_adapter: bool = False,
) -> None:
    mode = mode.lower()
    if mode not in {"full", "frozen", "jca_only", "unet_tail"}:
        raise ValueError(
            "unet_train_mode must be full, frozen, jca_only, or unet_tail."
        )

    model.unet.requires_grad_(mode == "full")
    if mode == "unet_tail":
        # Decoder-side adaptation: retain the pretrained encoder while allowing
        # the bottleneck, decoder, and image output head to adapt to JCA features.
        model.unet.requires_grad_(False)
        tail_prefixes = ("mid_block.", "up_blocks.", "conv_norm_out.", "conv_out.")
        for name, parameter in model.unet.named_parameters():
            if name.startswith(tail_prefixes):
                parameter.requires_grad_(True)
    if model.jca is not None:
        model.jca.requires_grad_(not freeze_jca)
    if model.plan_adapter is not None:
        model.plan_adapter.requires_grad_(
            mode != "jca_only" and not freeze_plan_adapter
        )

    if mode == "jca_only" and model.jca is None:
        raise ValueError("jca_only requires --use_jca.")
    if mode == "frozen" and model.jca is None and model.plan_adapter is None:
        raise ValueError("frozen mode requires JCA and/or Plan Adapter.")


def build_optimizer_groups(
    model: ExtendedIP2PModel,
    *,
    unet_learning_rate: float,
    jca_learning_rate: float,
    plan_adapter_learning_rate: float,
) -> tuple[list[dict], dict]:
    candidates = [
        ("unet", model.unet, unet_learning_rate),
        ("jca", model.jca, jca_learning_rate),
        ("plan_adapter", model.plan_adapter, plan_adapter_learning_rate),
    ]
    groups = []
    report = {}
    seen = set()
    for name, module, learning_rate in candidates:
        if module is None:
            continue
        parameters = [parameter for parameter in module.parameters() if parameter.requires_grad]
        duplicates = [id(parameter) for parameter in parameters if id(parameter) in seen]
        if duplicates:
            raise RuntimeError(f"Parameters were assigned to more than one optimizer group: {name}.")
        seen.update(id(parameter) for parameter in parameters)
        if parameters:
            groups.append({"params": parameters, "lr": learning_rate, "name": name})
        report[name] = {
            "trainable_tensors": len(parameters),
            "trainable_parameters": sum(parameter.numel() for parameter in parameters),
            "learning_rate": learning_rate,
        }
    if not groups:
        raise RuntimeError("No trainable parameters were selected.")
    return groups, report


def parameter_status(model: ExtendedIP2PModel) -> dict:
    status = {}
    for group_name in ("unet", "jca", "plan_adapter"):
        module = getattr(model, group_name)
        if module is None:
            continue
        trainable = [(name, p) for name, p in module.named_parameters() if p.requires_grad]
        frozen = [(name, p) for name, p in module.named_parameters() if not p.requires_grad]
        status[group_name] = {
            "trainable_names": [name for name, _ in trainable],
            "frozen_names": [name for name, _ in frozen],
            "trainable_parameters": sum(p.numel() for _, p in trainable),
            "frozen_parameters": sum(p.numel() for _, p in frozen),
        }
    return status


def frozen_version_snapshot(model: ExtendedIP2PModel) -> dict:
    return {
        name: parameter._version
        for name, parameter in model.named_parameters()
        if not parameter.requires_grad
    }


def assert_frozen_unchanged(model: ExtendedIP2PModel, snapshot: dict) -> None:
    changed = [
        name
        for name, parameter in model.named_parameters()
        if name in snapshot and parameter._version != snapshot[name]
    ]
    if changed:
        raise RuntimeError(f"Frozen parameters were modified: {changed[:20]}")


def gradient_audit(model: ExtendedIP2PModel) -> dict:
    with_gradient = []
    without_gradient = []
    frozen_with_gradient = []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            target = with_gradient if parameter.grad is not None else without_gradient
            target.append(name)
        elif parameter.grad is not None:
            frozen_with_gradient.append(name)
    if frozen_with_gradient:
        raise RuntimeError(f"Frozen parameters received gradients: {frozen_with_gradient[:20]}")
    return {
        "trainable_with_gradient": with_gradient,
        "trainable_without_gradient": without_gradient,
        "frozen_with_gradient": frozen_with_gradient,
    }
