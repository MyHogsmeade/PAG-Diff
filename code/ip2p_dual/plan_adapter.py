from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence

import torch
from torch import nn


def load_tag_vocab(path: str | Path) -> Dict[str, int]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if "tag_vocab" not in payload or not isinstance(payload["tag_vocab"], dict):
        raise ValueError(f"{path} must contain a dictionary named 'tag_vocab'.")
    vocab = {str(key): int(value) for key, value in payload["tag_vocab"].items()}
    indices = sorted(vocab.values())
    if indices != list(range(len(indices))):
        raise ValueError("tag_vocab indices must be unique and contiguous from 0.")
    return vocab


def vocab_sha256(tag_vocab: Mapping[str, int]) -> str:
    canonical = json.dumps(
        dict(tag_vocab), ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()

# 将方案词变为one-hot编码
def encode_tags(tags: Optional[Sequence[str]], tag_vocab: Mapping[str, int]) -> torch.Tensor:
    feature = torch.zeros(len(tag_vocab), dtype=torch.float32)
    if tags is None:
        return feature
    if isinstance(tags, str):
        tags = [tags]
    # 对每个tag都会编码
    for tag in tags:
        index = tag_vocab.get(str(tag))
        if index is not None:
            feature[index] = 1.0
    return feature


class SurgicalPlanAdapter(nn.Module):
    def __init__(
        self,
        input_dim: int,
        cross_attention_dim: int = 768,
        num_tokens: int = 8,
        hidden_dim: int = 512,
    ) -> None:
        super().__init__()
        if min(input_dim, cross_attention_dim, num_tokens, hidden_dim) <= 0:
            raise ValueError("All SurgicalPlanAdapter dimensions must be positive.")
        self.input_dim = int(input_dim)
        self.cross_attention_dim = int(cross_attention_dim)
        self.num_tokens = int(num_tokens)
        self.hidden_dim = int(hidden_dim)
        # 对手术操作编码的部分
        self.net = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.num_tokens * self.cross_attention_dim),
        )

        # 初始化时输出层的初始化比较谨慎，但不为0
        nn.init.normal_(self.net[-1].weight, mean=0.0, std=1e-4)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, scheme_features: torch.Tensor) -> torch.Tensor:
        output = self.net(scheme_features)
        return output.view(
            scheme_features.shape[0], self.num_tokens, self.cross_attention_dim
        )

    def config_dict(self, tag_vocab: Mapping[str, int]) -> dict:
        return {
            "input_dim": self.input_dim,
            "cross_attention_dim": self.cross_attention_dim,
            "num_tokens": self.num_tokens,
            "hidden_dim": self.hidden_dim,
            "tag_vocab": dict(tag_vocab),
            "vocab_sha256": vocab_sha256(tag_vocab),
        }


def append_training_plan_tokens(
    encoder_hidden_states: torch.Tensor,
    plan_adapter: Optional[SurgicalPlanAdapter],
    scheme_features: Optional[torch.Tensor],
    *,
    drop_text: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Append the same case-level plan tokens to [image B, stream2 B]."""
    if plan_adapter is None:
        return encoder_hidden_states
    if scheme_features is None:
        raise ValueError("scheme_features are required when Plan Adapter is enabled.")
    case_tokens = make_training_plan_tokens(
        plan_adapter,
        scheme_features,
        dtype=encoder_hidden_states.dtype,
        device=encoder_hidden_states.device,
        drop_text=drop_text,
    )
    tokens = torch.cat([case_tokens, case_tokens], dim=0)
    return torch.cat([encoder_hidden_states, tokens], dim=1)


def make_training_plan_tokens(
    plan_adapter: SurgicalPlanAdapter,
    scheme_features: torch.Tensor,
    *,
    dtype: torch.dtype,
    device: torch.device,
    drop_text: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    adapter_dtype = next(plan_adapter.parameters()).dtype
    features = scheme_features.to(device=device, dtype=adapter_dtype)
    tokens = plan_adapter(features).to(dtype)
    if drop_text is not None:
        mask = drop_text.to(device=device, dtype=torch.bool).view(-1, 1, 1)
        tokens = torch.where(mask.to(torch.bool), torch.zeros_like(tokens), tokens)
    return tokens


def make_cfg_plan_tokens(
    plan_adapter: SurgicalPlanAdapter,
    scheme_features: torch.Tensor,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Return [positive, image-only, unconditional] plan tokens for each case."""
    adapter_dtype = next(plan_adapter.parameters()).dtype
    positive = plan_adapter(
        scheme_features.to(device=device, dtype=adapter_dtype)
    ).to(dtype=dtype)
    zeros = torch.zeros_like(positive)
    return torch.cat([positive, zeros, zeros], dim=0)
