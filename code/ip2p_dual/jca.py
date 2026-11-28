from __future__ import annotations

import math
import re
from collections import defaultdict
from typing import Dict, Iterable, List, Optional

import torch
import torch.nn.functional as F
from torch import nn


_STAGE_PATTERN = re.compile(r"(down_blocks|up_blocks)\.(\d+)")


def _module_stage(name: str) -> Optional[str]:
    match = _STAGE_PATTERN.search(name)
    if match:
        prefix = "down" if match.group(1) == "down_blocks" else "up"
        return f"{prefix}{match.group(2)}"
    if name.startswith("mid_block.") or ".mid_block." in name:
        return "mid"
    return None


class BidirectionalJCA(nn.Module):
    """Cross-stream attention with reversed queries and independent directions."""

    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        if dim % heads:
            raise ValueError(f"JCA dimension {dim} is not divisible by {heads} heads.")
        self.dim = int(dim)
        self.heads = int(heads)
        self.head_dim = self.dim // self.heads

        self.image_q = nn.Linear(dim, dim, bias=False)
        self.image_k = nn.Linear(dim, dim, bias=False)
        self.image_v = nn.Linear(dim, dim, bias=False)
        self.stream2_q = nn.Linear(dim, dim, bias=False)
        self.stream2_k = nn.Linear(dim, dim, bias=False)
        self.stream2_v = nn.Linear(dim, dim, bias=False)
        self.image_out = nn.Linear(dim, dim, bias=True)
        self.stream2_out = nn.Linear(dim, dim, bias=True)

        # 两个投影层的输出初始化都是0
        nn.init.zeros_(self.image_out.weight)
        nn.init.zeros_(self.image_out.bias)
        nn.init.zeros_(self.stream2_out.weight)
        nn.init.zeros_(self.stream2_out.bias)

    def _split_heads(self, tensor: torch.Tensor) -> torch.Tensor:
        batch, sequence, _ = tensor.shape
        return tensor.view(batch, sequence, self.heads, self.head_dim).transpose(1, 2)

    def _attend(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> torch.Tensor:
        output = F.scaled_dot_product_attention(
            self._split_heads(query),
            self._split_heads(key),
            self._split_heads(value),
            dropout_p=0.0,
            is_causal=False,
        )
        return output.transpose(1, 2).reshape(query.shape[0], query.shape[1], self.dim)

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        image_query_residual: Optional[torch.Tensor] = None,
        stream2_query_residual: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if hidden_states.ndim != 3:
            raise ValueError(f"JCA expects [batch, sequence, dim], got {hidden_states.shape}.")
        if hidden_states.shape[0] % 2:
            raise ValueError(
                "JCA expects [all image-stream items, all stream2 items]; batch must be even."
            )

        # 在jca内部，将输入内容拆开，自动分为stream1和stream2，然后就能计算jca
        image_states, stream2_states = hidden_states.chunk(2, dim=0)

        # Reproduce the approved semantics: each output's query comes from the other stream.
        # 不同的stream的投影层是独立的，有独立的参数
        image_query = self.image_q(stream2_states)
        stream2_query = self.stream2_q(image_states)
        if image_query_residual is not None:
            if image_query_residual.shape != image_query.shape:
                raise ValueError(
                    "Image region-query residual shape mismatch: "
                    f"expected {image_query.shape}, got {image_query_residual.shape}."
                )
            image_query = image_query + image_query_residual
        if stream2_query_residual is not None:
            if stream2_query_residual.shape != stream2_query.shape:
                raise ValueError(
                    "Stream2 region-query residual shape mismatch: "
                    f"expected {stream2_query.shape}, got {stream2_query_residual.shape}."
                )
            stream2_query = stream2_query + stream2_query_residual

        image_output = self._attend(
            image_query,
            self.image_k(image_states),
            self.image_v(image_states),
        )
        stream2_output = self._attend(
            stream2_query,
            self.stream2_k(stream2_states),
            self.stream2_v(stream2_states),
        )
        return torch.cat(
            [self.image_out(image_output), self.stream2_out(stream2_output)], dim=0
        )

    def zero_output_is_valid(self) -> bool:
        parameters = (
            self.image_out.weight,
            self.image_out.bias,
            self.stream2_out.weight,
            self.stream2_out.bias,
        )
        return all(torch.count_nonzero(parameter).item() == 0 for parameter in parameters)


class RegionQueryController(nn.Module):
    """Create zero-initialized, direction-specific query residuals from a region prior."""

    def __init__(
        self,
        layer_dims: Dict[str, int],
        *,
        base_channels: int = 32,
        query_scale: float = 0.1,
    ) -> None:
        super().__init__()
        if base_channels < 1:
            raise ValueError("region_query_channels must be positive.")
        if not math.isfinite(query_scale) or query_scale < 0:
            raise ValueError("region_query_scale must be finite and non-negative.")
        self.base_channels = int(base_channels)
        self.query_scale = float(query_scale)
        self.layer_dims = {str(key): int(dim) for key, dim in layer_dims.items()}
        self.encoder = nn.Sequential(
            nn.Conv2d(1, self.base_channels, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(
                self.base_channels,
                self.base_channels,
                3,
                stride=2,
                padding=1,
            ),
            nn.SiLU(),
            nn.Conv2d(
                self.base_channels,
                self.base_channels,
                3,
                stride=2,
                padding=1,
            ),
            nn.SiLU(),
        )
        self.image_query_projections = nn.ModuleDict()
        self.stream2_query_projections = nn.ModuleDict()
        for key, dim in self.layer_dims.items():
            image_projection = nn.Conv2d(self.base_channels, dim, 1)
            stream2_projection = nn.Conv2d(self.base_channels, dim, 1)
            nn.init.zeros_(image_projection.weight)
            nn.init.zeros_(image_projection.bias)
            nn.init.zeros_(stream2_projection.weight)
            nn.init.zeros_(stream2_projection.bias)
            self.image_query_projections[key] = image_projection
            self.stream2_query_projections[key] = stream2_projection
        self._last_statistics: Dict[str, Dict[str, float]] = {}

    def encode(self, region_priors: torch.Tensor) -> torch.Tensor:
        parameter = next(self.parameters())
        priors = region_priors.to(device=parameter.device, dtype=parameter.dtype)
        features = self.encoder(priors)
        # Keep the controller spatially tied to the supplied region even when
        # convolution biases start changing during training.
        support = F.interpolate(
            priors, size=features.shape[-2:], mode="bilinear", align_corners=False
        )
        return features * support

    @staticmethod
    def _expand_cfg(residual: torch.Tensor, branches: int) -> torch.Tensor:
        if branches == 1:
            return residual
        if branches == 3:
            # IP2P CFG order: text+image, image-only, unconditional.
            return torch.cat([residual, residual, torch.zeros_like(residual)], dim=0)
        return residual.repeat_interleave(branches, dim=0)

    def query_residuals(
        self,
        key: str,
        hidden_states: torch.Tensor,
        features: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        image_states, _ = hidden_states.chunk(2, dim=0)
        half_batch, sequence, _ = image_states.shape
        base_batch = features.shape[0]
        if half_batch % base_batch:
            raise RuntimeError(
                f"Cannot align region-query batch {base_batch} with stream batch "
                f"{half_batch}."
            )
        side = int(math.sqrt(sequence))
        if side * side != sequence:
            raise RuntimeError(
                f"Region Query JCA requires square spatial tokens, got {sequence}."
            )
        resized = F.interpolate(
            features, size=(side, side), mode="bilinear", align_corners=False
        )
        image_residual = self.image_query_projections[key](resized)
        stream2_residual = self.stream2_query_projections[key](resized)
        image_residual = image_residual.flatten(2).transpose(1, 2)
        stream2_residual = stream2_residual.flatten(2).transpose(1, 2)
        image_residual = (self.query_scale * image_residual).to(hidden_states.dtype)
        stream2_residual = (self.query_scale * stream2_residual).to(hidden_states.dtype)
        image_detached = image_residual.detach().float()
        stream2_detached = stream2_residual.detach().float()
        self._last_statistics[key] = {
            "image_mean": float(image_detached.mean().cpu()),
            "stream2_mean": float(stream2_detached.mean().cpu()),
            "image_abs_mean": float(image_detached.abs().mean().cpu()),
            "stream2_abs_mean": float(stream2_detached.abs().mean().cpu()),
            "image_rms": float(image_detached.pow(2).mean().sqrt().cpu()),
            "stream2_rms": float(stream2_detached.pow(2).mean().sqrt().cpu()),
            "image_max_abs": float(image_detached.abs().max().cpu()),
            "stream2_max_abs": float(stream2_detached.abs().max().cpu()),
        }
        branches = half_batch // base_batch
        image_residual = self._expand_cfg(image_residual, branches)
        stream2_residual = self._expand_cfg(stream2_residual, branches)
        return image_residual, stream2_residual

    def zero_query_initialization_is_valid(self) -> bool:
        projections = list(self.image_query_projections.values()) + list(
            self.stream2_query_projections.values()
        )
        return all(
            torch.count_nonzero(parameter).item() == 0
            for projection in projections
            for parameter in (projection.weight, projection.bias)
        )

    def statistics(self) -> Dict[str, float]:
        values = dict(self._last_statistics)
        result: Dict[str, float] = {}
        metric_names = (
            "image_mean",
            "stream2_mean",
            "image_abs_mean",
            "stream2_abs_mean",
            "image_rms",
            "stream2_rms",
            "image_max_abs",
            "stream2_max_abs",
        )
        for key, layer_values in values.items():
            for name, value in layer_values.items():
                result[f"region_query_{key}_{name}"] = value
        for name in metric_names:
            per_layer = [layer_values[name] for layer_values in values.values()]
            result[f"region_query_{name}_mean"] = (
                sum(per_layer) / len(per_layer) if per_layer else 0.0
            )
        result["region_query_mean"] = 0.5 * (
            result["region_query_image_mean_mean"]
            + result["region_query_stream2_mean_mean"]
        )
        result["region_query_abs_mean"] = 0.5 * (
            result["region_query_image_abs_mean_mean"]
            + result["region_query_stream2_abs_mean_mean"]
        )
        result["region_query_rms_mean"] = 0.5 * (
            result["region_query_image_rms_mean"]
            + result["region_query_stream2_rms_mean"]
        )
        result["region_query_max_abs"] = max(
            result["region_query_image_max_abs_mean"],
            result["region_query_stream2_max_abs_mean"],
        )
        projection_weights = [
            projection.weight.detach().float()
            for projections in (
                self.image_query_projections,
                self.stream2_query_projections,
            )
            for projection in projections.values()
        ]
        result["region_query_projection_abs_mean"] = (
            sum(float(weight.abs().mean().cpu()) for weight in projection_weights)
            / len(projection_weights)
            if projection_weights
            else 0.0
        )
        result["region_query_projection_rms"] = (
            sum(float(weight.pow(2).mean().sqrt().cpu()) for weight in projection_weights)
            / len(projection_weights)
            if projection_weights
            else 0.0
        )
        return result


class RegionTimestepPlanModulator(nn.Module):
    """Spatially modulate JCA residuals from a preoperative contour prior."""

    def __init__(
        self,
        stages: Iterable[str],
        *,
        plan_dim: int = 768,
        timestep_embed_dim: int = 128,
        hidden_dim: int = 256,
        base_channels: int = 32,
        gate_min: float = 0.25,
        init_bias: float = -5.0,
        num_train_timesteps: int = 1000,
        use_conditioning: bool = True,
    ) -> None:
        super().__init__()
        self.stages = list(stages)
        self.plan_dim = int(plan_dim)
        self.timestep_embed_dim = int(timestep_embed_dim)
        self.hidden_dim = int(hidden_dim)
        self.base_channels = int(base_channels)
        self.gate_min = float(gate_min)
        self.init_bias = float(init_bias)
        self.num_train_timesteps = int(num_train_timesteps)
        self.use_conditioning = bool(use_conditioning)
        if not 0.0 <= self.gate_min <= 1.0:
            raise ValueError("region_gate_min must be in [0, 1].")

        channels = self.base_channels
        self.encoder = nn.Sequential(
            nn.Conv2d(1, channels, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, stride=2, padding=1),
            nn.SiLU(),
        )
        self.gate_heads = nn.ModuleDict(
            {stage: nn.Conv2d(channels, 1, 1) for stage in self.stages}
        )
        self.condition_mlp = None
        if self.use_conditioning:
            self.condition_mlp = nn.Sequential(
                nn.Linear(self.timestep_embed_dim + self.plan_dim, self.hidden_dim),
                nn.SiLU(),
                nn.Linear(self.hidden_dim, 2 * len(self.stages)),
            )
            nn.init.zeros_(self.condition_mlp[-1].weight)
            nn.init.constant_(self.condition_mlp[-1].bias, self.init_bias)

    def _timestep_embedding(self, timesteps: torch.Tensor, dtype) -> torch.Tensor:
        half = self.timestep_embed_dim // 2
        frequencies = torch.exp(
            -math.log(10000.0)
            * torch.arange(
                half, device=timesteps.device, dtype=torch.float32
            )
            / max(half - 1, 1)
        )
        normalized = timesteps.float() / max(float(self.num_train_timesteps), 1.0)
        angles = normalized[:, None] * frequencies[None, :] * 1000.0
        embedding = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        if embedding.shape[-1] < self.timestep_embed_dim:
            embedding = F.pad(embedding, (0, 1))
        return embedding.to(dtype=dtype)

    def controls(
        self,
        *,
        region_priors: torch.Tensor,
        timesteps: torch.Tensor,
        plan_tokens: Optional[torch.Tensor],
    ) -> dict:
        parameter_dtype = next(self.parameters()).dtype
        priors = region_priors.to(dtype=parameter_dtype)
        features = self.encoder(priors)
        gates = {
            stage: self.gate_min
            + (1.0 - self.gate_min) * torch.sigmoid(head(features))
            for stage, head in self.gate_heads.items()
        }
        if not self.use_conditioning:
            return {"gates": gates}
        batch = priors.shape[0]
        timesteps = timesteps.to(device=priors.device).flatten()
        if timesteps.numel() == 1:
            timesteps = timesteps.expand(batch)
        elif timesteps.numel() != batch:
            raise RuntimeError(
                f"Region JCA expected {batch} case timesteps, got {timesteps.numel()}."
            )
        timestep_embedding = self._timestep_embedding(timesteps, parameter_dtype)
        if plan_tokens is None:
            plan_embedding = torch.zeros(
                batch,
                self.plan_dim,
                device=priors.device,
                dtype=parameter_dtype,
            )
        else:
            if plan_tokens.shape[0] != batch:
                raise RuntimeError(
                    f"Region JCA expected {batch} plan-token cases, "
                    f"got {plan_tokens.shape[0]}."
                )
            plan_embedding = plan_tokens.mean(dim=1).to(
                device=priors.device, dtype=parameter_dtype
            )
        rho = torch.sigmoid(
            self.condition_mlp(
                torch.cat([timestep_embedding, plan_embedding], dim=-1)
            )
        )
        return {
            "gates": gates,
            "rho_image": {
                stage: rho[:, 2 * index].view(batch, 1, 1)
                for index, stage in enumerate(self.stages)
            },
            "rho_stream2": {
                stage: rho[:, 2 * index + 1].view(batch, 1, 1)
                for index, stage in enumerate(self.stages)
            },
        }

    def modulate(
        self,
        hidden_states: torch.Tensor,
        *,
        stage: str,
        controls: dict,
        empty_plan_controls: Optional[dict] = None,
    ) -> torch.Tensor:
        image_states, stream2_states = hidden_states.chunk(2, dim=0)
        half_batch, sequence, _ = image_states.shape
        base_batch = controls["gates"][stage].shape[0]
        if half_batch % base_batch:
            raise RuntimeError(
                f"Cannot align region batch {base_batch} with stream batch {half_batch}."
            )
        branches = half_batch // base_batch
        gate = controls["gates"][stage]
        if not self.use_conditioning:
            if branches == 3:
                gate = torch.cat([gate, gate, torch.ones_like(gate)], dim=0)
            elif branches != 1:
                gate = gate.repeat_interleave(branches, dim=0)
            side = int(math.sqrt(sequence))
            if side * side != sequence:
                raise RuntimeError(
                    f"Region JCA requires square spatial tokens, got sequence={sequence}."
                )
            gate = F.interpolate(
                gate, size=(side, side), mode="bilinear", align_corners=False
            )
            gate = gate.flatten(2).transpose(1, 2).to(hidden_states.dtype)
            return torch.cat([image_states * gate, stream2_states * gate], dim=0)

        rho_image = controls["rho_image"][stage]
        rho_stream2 = controls["rho_stream2"][stage]
        if branches == 3:
            gate = torch.cat([gate, gate, torch.ones_like(gate)], dim=0)
            empty_rho_image = (
                empty_plan_controls["rho_image"][stage]
                if empty_plan_controls is not None
                else rho_image
            )
            empty_rho_stream2 = (
                empty_plan_controls["rho_stream2"][stage]
                if empty_plan_controls is not None
                else rho_stream2
            )
            rho_image = torch.cat(
                [rho_image, empty_rho_image, torch.zeros_like(rho_image)], dim=0
            )
            rho_stream2 = torch.cat(
                [rho_stream2, empty_rho_stream2, torch.zeros_like(rho_stream2)],
                dim=0,
            )
        elif branches != 1:
            gate = gate.repeat_interleave(branches, dim=0)
            rho_image = rho_image.repeat_interleave(branches, dim=0)
            rho_stream2 = rho_stream2.repeat_interleave(branches, dim=0)

        side = int(math.sqrt(sequence))
        if side * side != sequence:
            raise RuntimeError(
                f"Region JCA requires square spatial tokens, got sequence={sequence}."
            )
        gate = F.interpolate(
            gate, size=(side, side), mode="bilinear", align_corners=False
        )
        gate = gate.flatten(2).transpose(1, 2).to(hidden_states.dtype)
        rho_image = rho_image.to(hidden_states.dtype)
        rho_stream2 = rho_stream2.to(hidden_states.dtype)
        image_states = image_states * (1.0 + rho_image * (gate - 1.0))
        stream2_states = stream2_states * (1.0 + rho_stream2 * (gate - 1.0))
        return torch.cat([image_states, stream2_states], dim=0)


class JCAController(nn.Module):
    """Own JCA modules and inject them before official BasicTransformerBlock FFNs."""

    def __init__(
        self,
        unet: nn.Module,
        stages: str | Iterable[str],
        *,
        scale: float = 1.0,
        scale_mode: str = "fixed",
        timestep_embed_dim: int = 128,
        timestep_hidden_dim: int = 128,
        num_train_timesteps: int = 1000,
    ) -> None:
        super().__init__()
        if not math.isfinite(scale) or scale < 0:
            raise ValueError("JCA scale must be finite and non-negative.")
        self.scale = float(scale)
        self.scale_mode = str(scale_mode).lower()
        if self.scale_mode not in {
            "fixed",
            "timestep",
            "region",
            "region_only",
            "region_query",
        }:
            raise ValueError(
                "JCA scale_mode must be fixed, timestep, region, region_only, "
                "or region_query."
            )
        self.timestep_embed_dim = int(timestep_embed_dim)
        self.timestep_hidden_dim = int(timestep_hidden_dim)
        self.num_train_timesteps = int(num_train_timesteps)
        if self.timestep_embed_dim < 2 or self.timestep_hidden_dim < 1:
            raise ValueError("JCA timestep embedding dimensions must be positive.")
        self.timestep_gate = None
        if self.scale_mode == "timestep":
            self.timestep_gate = nn.Sequential(
                nn.Linear(self.timestep_embed_dim, self.timestep_hidden_dim),
                nn.SiLU(),
                nn.Linear(self.timestep_hidden_dim, 1),
            )
            # multiplier = 1 + tanh(0) = 1: exact fixed-scale parity at init.
            nn.init.zeros_(self.timestep_gate[-1].weight)
            nn.init.zeros_(self.timestep_gate[-1].bias)
        self._current_timesteps: Optional[torch.Tensor] = None
        self._region_priors: Optional[torch.Tensor] = None
        self._plan_tokens: Optional[torch.Tensor] = None
        self._region_controls: Optional[dict] = None
        self._region_empty_controls: Optional[dict] = None
        self._region_query_features: Optional[torch.Tensor] = None
        self.region_gate_dropout = 0.0
        self.requested_stages = self._parse_stages(stages)
        self.layers = nn.ModuleDict()
        self.block_paths: Dict[str, str] = {}
        self.stage_paths: Dict[str, List[str]] = defaultdict(list)
        self.available_stages: List[str] = []
        self._handles = []
        self._build(unet)
        self.region_modulator = None
        self.region_query_controller = None

    def enable_region_modulation(
        self,
        *,
        plan_dim: int = 768,
        hidden_dim: int = 256,
        base_channels: int = 32,
        gate_min: float = 0.25,
        init_bias: float = -5.0,
        gate_dropout: float = 0.2,
    ) -> None:
        if self.scale_mode != "region":
            raise ValueError("Region modulation requires scale_mode='region'.")
        if not 0.0 <= gate_dropout <= 1.0:
            raise ValueError("region_gate_dropout must be in [0, 1].")
        self.region_gate_dropout = float(gate_dropout)
        self.region_modulator = RegionTimestepPlanModulator(
            sorted(self.stage_paths),
            plan_dim=plan_dim,
            timestep_embed_dim=self.timestep_embed_dim,
            hidden_dim=hidden_dim,
            base_channels=base_channels,
            gate_min=gate_min,
            init_bias=init_bias,
            num_train_timesteps=self.num_train_timesteps,
            use_conditioning=True,
        )

    def enable_region_only_modulation(
        self,
        *,
        base_channels: int = 32,
        gate_min: float = 0.25,
        gate_dropout: float = 0.2,
    ) -> None:
        if self.scale_mode != "region_only":
            raise ValueError(
                "Region-only modulation requires scale_mode='region_only'."
            )
        if not 0.0 <= gate_dropout <= 1.0:
            raise ValueError("region_gate_dropout must be in [0, 1].")
        self.region_gate_dropout = float(gate_dropout)
        self.region_modulator = RegionTimestepPlanModulator(
            sorted(self.stage_paths),
            timestep_embed_dim=self.timestep_embed_dim,
            base_channels=base_channels,
            gate_min=gate_min,
            num_train_timesteps=self.num_train_timesteps,
            use_conditioning=False,
        )

    def enable_region_query(
        self,
        *,
        base_channels: int = 32,
        query_scale: float = 0.1,
        dropout: float = 0.0,
    ) -> None:
        if self.scale_mode != "region_query":
            raise ValueError("Region Query JCA requires scale_mode='region_query'.")
        if not 0.0 <= dropout <= 1.0:
            raise ValueError("region_query_dropout must be in [0, 1].")
        self.region_gate_dropout = float(dropout)
        self.region_query_controller = RegionQueryController(
            {key: layer.dim for key, layer in self.layers.items()},
            base_channels=base_channels,
            query_scale=query_scale,
        )

    def set_conditioning(
        self,
        *,
        timesteps: torch.Tensor,
        region_priors: Optional[torch.Tensor] = None,
        plan_tokens: Optional[torch.Tensor] = None,
    ) -> None:
        self.set_timesteps(timesteps)
        self._region_priors = region_priors
        self._plan_tokens = plan_tokens
        self._region_controls = None
        self._region_empty_controls = None
        self._region_query_features = None
        if self.scale_mode not in {"region", "region_only", "region_query"}:
            return
        if region_priors is None:
            raise ValueError("Region-controlled JCA requires preoperative region priors.")
        if self.training and self.region_gate_dropout > 0:
            if torch.rand((), device=region_priors.device) < self.region_gate_dropout:
                return
        if self.scale_mode == "region_query":
            if self.region_query_controller is None:
                raise RuntimeError("Region Query JCA was not initialized.")
            self._region_query_features = self.region_query_controller.encode(
                region_priors
            )
            return
        if self.region_modulator is None:
            raise RuntimeError("Region modulation was not initialized.")
        case_timesteps = timesteps.flatten()
        if case_timesteps.numel() == 2 * region_priors.shape[0]:
            image_t, stream2_t = case_timesteps.chunk(2)
            case_timesteps = (image_t.float() + stream2_t.float()) * 0.5
        self._region_controls = self.region_modulator.controls(
            region_priors=region_priors,
            timesteps=case_timesteps,
            plan_tokens=plan_tokens,
        )
        if self.scale_mode == "region" and plan_tokens is not None:
            self._region_empty_controls = self.region_modulator.controls(
                region_priors=region_priors,
                timesteps=case_timesteps,
                plan_tokens=torch.zeros_like(plan_tokens),
            )

    def set_timesteps(self, timesteps: torch.Tensor | int | float) -> None:
        self._current_timesteps = torch.as_tensor(timesteps)

    def _timestep_embedding(
        self, timesteps: torch.Tensor, *, device, dtype
    ) -> torch.Tensor:
        half = self.timestep_embed_dim // 2
        frequencies = torch.exp(
            -math.log(10000.0)
            * torch.arange(half, device=device, dtype=torch.float32)
            / max(half - 1, 1)
        )
        normalized = timesteps.to(device=device, dtype=torch.float32)
        normalized = normalized / max(float(self.num_train_timesteps), 1.0)
        angles = normalized[:, None] * frequencies[None, :] * 1000.0
        embedding = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        if embedding.shape[-1] < self.timestep_embed_dim:
            embedding = F.pad(embedding, (0, 1))
        return embedding.to(dtype=dtype)

    def _scale_tensor(self, hidden_states: torch.Tensor) -> torch.Tensor | float:
        if self.scale_mode in {"fixed", "region", "region_only", "region_query"}:
            return self.scale
        if self._current_timesteps is None:
            raise RuntimeError("Timestep-conditioned JCA requires set_timesteps().")
        timesteps = self._current_timesteps.to(device=hidden_states.device).flatten()
        batch = hidden_states.shape[0]
        if timesteps.numel() == 1:
            timesteps = timesteps.expand(batch)
        elif timesteps.numel() != batch:
            if batch % timesteps.numel():
                raise RuntimeError(
                    f"Cannot align {timesteps.numel()} timesteps with JCA batch {batch}."
                )
            timesteps = timesteps.repeat_interleave(batch // timesteps.numel())
        gate_dtype = next(self.timestep_gate.parameters()).dtype
        embedding = self._timestep_embedding(
            timesteps, device=hidden_states.device, dtype=gate_dtype
        )
        multiplier = 1.0 + torch.tanh(self.timestep_gate(embedding))
        return (self.scale * multiplier).to(hidden_states.dtype).view(batch, 1, 1)

    @torch.no_grad()
    def modulation_statistics(self) -> Dict[str, float]:
        """Return detached scalar diagnostics for timestep/region modulation."""
        if self.scale_mode == "fixed":
            return {}

        if self.scale_mode == "timestep":
            if self._current_timesteps is None:
                return {}
            gate_parameter = next(self.timestep_gate.parameters())

            def evaluate(timesteps: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                timesteps = timesteps.to(device=gate_parameter.device).flatten()
                embedding = self._timestep_embedding(
                    timesteps,
                    device=gate_parameter.device,
                    dtype=gate_parameter.dtype,
                )
                multiplier = 1.0 + torch.tanh(
                    self.timestep_gate(embedding)
                ).flatten()
                return multiplier, self.scale * multiplier

            batch_multiplier, batch_scale = evaluate(self._current_timesteps)
            reference_timesteps = torch.tensor(
                [0, 250, 500, 750, self.num_train_timesteps - 1],
                device=gate_parameter.device,
            )
            reference_multiplier, reference_scale = evaluate(reference_timesteps)
            statistics = {
                "timestep_mean": float(
                    self._current_timesteps.float().mean().cpu()
                ),
                "timestep_min": float(
                    self._current_timesteps.float().min().cpu()
                ),
                "timestep_max": float(
                    self._current_timesteps.float().max().cpu()
                ),
                "scale_mean": float(batch_scale.mean().cpu()),
                "scale_min": float(batch_scale.min().cpu()),
                "scale_max": float(batch_scale.max().cpu()),
                "multiplier_mean": float(batch_multiplier.mean().cpu()),
                "multiplier_min": float(batch_multiplier.min().cpu()),
                "multiplier_max": float(batch_multiplier.max().cpu()),
            }
            for timestep, scale, multiplier in zip(
                reference_timesteps.tolist(),
                reference_scale.cpu().tolist(),
                reference_multiplier.cpu().tolist(),
            ):
                statistics[f"scale_t{timestep}"] = float(scale)
                statistics[f"multiplier_t{timestep}"] = float(multiplier)
            return statistics

        if self.scale_mode == "region_query":
            statistics = {
                "region_query_active": float(self._region_query_features is not None),
                "base_scale": self.scale,
            }
            if self.region_query_controller is not None:
                statistics.update(self.region_query_controller.statistics())
            return statistics

        statistics = {
            "region_active": float(self._region_controls is not None),
            "base_scale": self.scale,
        }
        if self._current_timesteps is not None:
            statistics.update(
                {
                    "timestep_mean": float(
                        self._current_timesteps.float().mean().cpu()
                    ),
                    "timestep_min": float(
                        self._current_timesteps.float().min().cpu()
                    ),
                    "timestep_max": float(
                        self._current_timesteps.float().max().cpu()
                    ),
                }
            )
        if self._region_controls is None:
            # Region dropout bypasses the modulator; the base JCA scale still
            # applies to the unmodulated residual.
            statistics.update(
                {
                    "region_gate_mean": 1.0,
                    "region_rho_image_mean": 0.0,
                    "region_rho_stream2_mean": 0.0,
                    "region_effective_scale_image_mean": self.scale,
                    "region_effective_scale_stream2_mean": self.scale,
                }
            )
            return statistics

        if self.scale_mode == "region_only":
            gate_means = []
            effective_scale_means = []
            for stage in sorted(self._region_controls["gates"]):
                gate = self._region_controls["gates"][stage]
                gate_mean = gate.mean()
                effective_scale = self.scale * gate_mean
                statistics[f"region_{stage}_gate_mean"] = float(gate_mean.cpu())
                statistics[f"region_{stage}_effective_scale_mean"] = float(
                    effective_scale.cpu()
                )
                gate_means.append(gate_mean)
                effective_scale_means.append(effective_scale)
            statistics.update(
                {
                    "region_gate_mean": float(torch.stack(gate_means).mean().cpu()),
                    "region_effective_scale_mean": float(
                        torch.stack(effective_scale_means).mean().cpu()
                    ),
                    "region_effective_scale_image_mean": float(
                        torch.stack(effective_scale_means).mean().cpu()
                    ),
                    "region_effective_scale_stream2_mean": float(
                        torch.stack(effective_scale_means).mean().cpu()
                    ),
                }
            )
            return statistics

        gate_means = []
        rho_image_means = []
        rho_stream2_means = []
        effective_image_means = []
        effective_stream2_means = []
        for stage in sorted(self._region_controls["gates"]):
            gate = self._region_controls["gates"][stage]
            rho_image = self._region_controls["rho_image"][stage]
            rho_stream2 = self._region_controls["rho_stream2"][stage]
            image_factor = 1.0 + rho_image.view(-1, 1, 1, 1) * (gate - 1.0)
            stream2_factor = 1.0 + rho_stream2.view(-1, 1, 1, 1) * (gate - 1.0)
            values = {
                f"region_{stage}_gate_mean": gate.mean(),
                f"region_{stage}_rho_image_mean": rho_image.mean(),
                f"region_{stage}_rho_stream2_mean": rho_stream2.mean(),
                f"region_{stage}_effective_scale_image_mean": (
                    self.scale * image_factor.mean()
                ),
                f"region_{stage}_effective_scale_stream2_mean": (
                    self.scale * stream2_factor.mean()
                ),
            }
            statistics.update(
                {name: float(value.cpu()) for name, value in values.items()}
            )
            gate_means.append(gate.mean())
            rho_image_means.append(rho_image.mean())
            rho_stream2_means.append(rho_stream2.mean())
            effective_image_means.append(self.scale * image_factor.mean())
            effective_stream2_means.append(self.scale * stream2_factor.mean())

        statistics.update(
            {
                "region_gate_mean": float(torch.stack(gate_means).mean().cpu()),
                "region_rho_image_mean": float(
                    torch.stack(rho_image_means).mean().cpu()
                ),
                "region_rho_stream2_mean": float(
                    torch.stack(rho_stream2_means).mean().cpu()
                ),
                "region_effective_scale_image_mean": float(
                    torch.stack(effective_image_means).mean().cpu()
                ),
                "region_effective_scale_stream2_mean": float(
                    torch.stack(effective_stream2_means).mean().cpu()
                ),
            }
        )
        return statistics

    @staticmethod
    def _parse_stages(stages: str | Iterable[str]) -> List[str]:
        if isinstance(stages, str):
            parsed = [item.strip().lower() for item in stages.split(",") if item.strip()]
        else:
            parsed = [str(item).strip().lower() for item in stages if str(item).strip()]
        if not parsed:
            raise ValueError("At least one JCA stage must be selected.")
        return parsed
    
    # 这里是找到那些需要增加jca的模块
    @staticmethod
    def discover(unet: nn.Module) -> Dict[str, List[tuple]]:
        discovered: Dict[str, List[tuple]] = defaultdict(list)
        for path, module in unet.named_modules():
            if module.__class__.__name__ != "BasicTransformerBlock":
                continue
            stage = _module_stage(path)
            if stage is None or not hasattr(module, "ff") or not hasattr(module, "attn2"):
                continue
            discovered[stage].append((path, module))
        return dict(discovered)

    @staticmethod
    def _block_dim_and_heads(block: nn.Module) -> tuple[int, int]:
        normalized_shape = getattr(getattr(block, "norm3", None), "normalized_shape", None)
        if normalized_shape is None:
            raise ValueError("Selected BasicTransformerBlock has no LayerNorm-compatible norm3.")
        dim = int(normalized_shape[0] if isinstance(normalized_shape, (tuple, list)) else normalized_shape)
        heads = int(getattr(block.attn1, "heads"))
        return dim, heads

    def _build(self, unet: nn.Module) -> None:
        discovered = self.discover(unet)
        available = sorted(discovered)
        self.available_stages = available
        selected = available if self.requested_stages == ["all"] else self.requested_stages
        unknown = sorted(set(selected) - set(available))
        if unknown:
            raise ValueError(f"Unknown JCA stages {unknown}; available stages are {available}.")

        for stage in selected:
            for path, block in discovered[stage]:
                key = path.replace(".", "__")
                dim, heads = self._block_dim_and_heads(block)
                self.layers[key] = BidirectionalJCA(dim=dim, heads=heads)
                self.block_paths[key] = path
                self.stage_paths[stage].append(path)

                # 这里是在进入TF的FFN模块之前，调用jca，然后返回jca结果后再进入
                handle = block.ff.register_forward_pre_hook(
                    self._make_hook(key, stage)
                )

                self._handles.append(handle)
        if not self.layers:
            raise RuntimeError("No JCA-compatible BasicTransformerBlock was found.")

    def _make_hook(self, key: str, stage: str):
        def hook(_module, inputs):
            if not inputs:
                raise RuntimeError("Official FeedForward hook received no hidden states.")
            hidden_states = inputs[0]
            if (
                self.scale_mode == "region_query"
                and self._region_query_features is not None
            ):
                image_query_residual, stream2_query_residual = (
                    self.region_query_controller.query_residuals(
                        key, hidden_states, self._region_query_features
                    )
                )
                residual = self.layers[key](
                    hidden_states,
                    image_query_residual=image_query_residual,
                    stream2_query_residual=stream2_query_residual,
                )
            else:
                residual = self.layers[key](hidden_states)
            if (
                self.scale_mode in {"region", "region_only"}
                and self._region_controls is not None
            ):
                residual = self.region_modulator.modulate(
                    residual,
                    stage=stage,
                    controls=self._region_controls,
                    empty_plan_controls=self._region_empty_controls,
                )
            updated = hidden_states + self._scale_tensor(hidden_states) * residual
            return (updated, *inputs[1:])

        return hook

    def remove_hooks(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def report(self) -> dict:
        return {
            "requested_stages": list(self.requested_stages),
            "available_stages": list(self.available_stages),
            "active_stages": sorted(self.stage_paths),
            "stage_paths": {key: list(value) for key, value in self.stage_paths.items()},
            "number_of_jca_modules": len(self.layers),
            "number_of_jca_parameters": sum(p.numel() for p in self.parameters()),
            "zero_output_initialization": all(
                layer.zero_output_is_valid() for layer in self.layers.values()
            ),
            "scale": self.scale,
            "scale_mode": self.scale_mode,
            "timestep_embed_dim": self.timestep_embed_dim,
            "timestep_hidden_dim": self.timestep_hidden_dim,
            "num_train_timesteps": self.num_train_timesteps,
            "region_gate_dropout": self.region_gate_dropout,
            "region_modulator": (
                {
                    "plan_dim": self.region_modulator.plan_dim,
                    "hidden_dim": self.region_modulator.hidden_dim,
                    "base_channels": self.region_modulator.base_channels,
                    "gate_min": self.region_modulator.gate_min,
                    "init_bias": self.region_modulator.init_bias,
                    "use_conditioning": self.region_modulator.use_conditioning,
                    "stages": self.region_modulator.stages,
                }
                if self.region_modulator is not None
                else None
            ),
            "region_query_controller": (
                {
                    "base_channels": self.region_query_controller.base_channels,
                    "query_scale": self.region_query_controller.query_scale,
                    "layer_dims": self.region_query_controller.layer_dims,
                    "zero_query_initialization": (
                        self.region_query_controller.zero_query_initialization_is_valid()
                    ),
                }
                if self.region_query_controller is not None
                else None
            ),
        }

    def config_dict(self) -> dict:
        return self.report()

    def __del__(self):
        if hasattr(self, "_handles"):
            self.remove_hooks()
