from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Mapping, Optional

import torch
from safetensors.torch import load_file, save_file

from .jca import JCAController
from .plan_adapter import SurgicalPlanAdapter, vocab_sha256


def state_dict_sha256(state_dict: Mapping[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name in sorted(state_dict):
        tensor = state_dict[name].detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(tensor.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _json_dump(path: Path, payload: dict) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)


def save_official_pipeline_with_unet(
    source_pipeline_dir: str | Path,
    output_pipeline_dir: str | Path,
    unet: torch.nn.Module,
) -> None:
    """
    Preserve every non-UNet component byte-for-byte from M1.

    The live VAE/text encoder may be cast to BF16 for training, so calling
    pipe.save_pretrained() would silently quantize frozen baseline components.
    """
    source_pipeline_dir = Path(source_pipeline_dir)
    output_pipeline_dir = Path(output_pipeline_dir)
    if not (source_pipeline_dir / "model_index.json").is_file():
        raise FileNotFoundError(
            f"Source is not a complete pipeline: {source_pipeline_dir}"
        )
    output_pipeline_dir.mkdir(parents=True, exist_ok=True)
    for child in source_pipeline_dir.iterdir():
        if child.name == "unet":
            continue
        target = output_pipeline_dir / child.name
        if child.is_dir():
            shutil.copytree(child, target, dirs_exist_ok=True)
        else:
            shutil.copy2(child, target)
    unet.save_pretrained(
        output_pipeline_dir / "unet",
        safe_serialization=True,
    )


def save_extensions(
    output_dir: str | Path,
    *,
    jca: Optional[JCAController],
    plan_adapter: Optional[SurgicalPlanAdapter],
    tag_vocab: Optional[Mapping[str, int]],
    runtime_config: dict,
) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = dict(runtime_config)
    manifest.update(
        {
            "format_version": 1,
            "use_jca": jca is not None,
            "use_plan_adapter": plan_adapter is not None,
        }
    )

    if jca is not None:
        jca_dir = output_dir / "jca"
        jca_dir.mkdir(exist_ok=True)
        state = {
            name: tensor.detach().cpu().contiguous()
            for name, tensor in jca.state_dict().items()
        }
        save_file(state, str(jca_dir / "diffusion_pytorch_model.safetensors"))
        config = jca.config_dict()
        config["state_sha256"] = state_dict_sha256(state)
        _json_dump(jca_dir / "config.json", config)

    if plan_adapter is not None:
        if tag_vocab is None:
            raise ValueError("tag_vocab is required to save Plan Adapter.")
        adapter_dir = output_dir / "plan_adapter"
        adapter_dir.mkdir(exist_ok=True)
        state = {
            name: tensor.detach().cpu().contiguous()
            for name, tensor in plan_adapter.state_dict().items()
        }
        save_file(state, str(adapter_dir / "diffusion_pytorch_model.safetensors"))
        config = plan_adapter.config_dict(tag_vocab)
        config["state_sha256"] = state_dict_sha256(state)
        _json_dump(adapter_dir / "config.json", config)

    _json_dump(output_dir / "extension_config.json", manifest)
    return manifest


def _strict_load(module: torch.nn.Module, state: dict, label: str) -> dict:
    expected = module.state_dict()
    missing = sorted(set(expected) - set(state))
    unexpected = sorted(set(state) - set(expected))
    mismatched = {
        key: {"expected": list(expected[key].shape), "found": list(state[key].shape)}
        for key in set(expected) & set(state)
        if expected[key].shape != state[key].shape
    }
    if missing or unexpected or mismatched:
        raise RuntimeError(
            f"{label} state mismatch: missing={missing}, unexpected={unexpected}, "
            f"shape_mismatch={mismatched}"
        )
    incompatible = module.load_state_dict(state, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(f"{label} strict load unexpectedly returned {incompatible}.")
    source_hash = state_dict_sha256(state)
    verification_failures = []
    loaded_state = module.state_dict()
    for name, source in state.items():
        loaded = loaded_state[name].detach().cpu()
        expected_tensor = source.to(dtype=loaded.dtype)
        if not torch.equal(loaded, expected_tensor):
            verification_failures.append(name)
    if verification_failures:
        raise RuntimeError(
            f"{label} tensor verification failed after load: "
            f"{verification_failures[:20]}"
        )
    return {
        "missing_keys": [],
        "unexpected_keys": [],
        "state_sha256": source_hash,
        "tensor_count": len(state),
        "parameter_count": sum(tensor.numel() for tensor in state.values()),
    }


def read_extension_manifest(path: str | Path) -> dict:
    path = Path(path)
    with (path / "extension_config.json").open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_jca_weights(jca: JCAController, path: str | Path) -> dict:
    path = Path(path) / "jca"
    with (path / "config.json").open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    current = jca.config_dict()
    checkpoint_mode = config.get("scale_mode", "fixed")
    current_mode = current.get("scale_mode", "fixed")
    comparisons = ["active_stages", "stage_paths", "number_of_jca_modules"]
    if checkpoint_mode != "fixed" or current_mode != "fixed":
        comparisons.extend(
            ["scale_mode", "timestep_embed_dim", "timestep_hidden_dim"]
        )
    if checkpoint_mode in {"region", "region_only"} or current_mode in {
        "region",
        "region_only",
    }:
        comparisons.append("region_modulator")
    if checkpoint_mode == "region_query" or current_mode == "region_query":
        comparisons.append("region_query_controller")
    for key in comparisons:
        checkpoint_value = (
            checkpoint_mode if key == "scale_mode" else config.get(key)
        )
        current_value = current_mode if key == "scale_mode" else current.get(key)
        if key == "region_modulator":
            checkpoint_value = dict(checkpoint_value or {})
            current_value = dict(current_value or {})
            # v3 region checkpoints predate this explicit field. Their
            # architecture always included timestep+plan conditioning.
            checkpoint_value.setdefault(
                "use_conditioning", checkpoint_mode != "region_only"
            )
            current_value.setdefault(
                "use_conditioning", current_mode != "region_only"
            )
        if key == "region_query_controller":
            checkpoint_value = dict(checkpoint_value or {})
            current_value = dict(current_value or {})
            # This is a startup diagnostic, not an architecture field. It is
            # expected to become false after the zero projections are trained.
            checkpoint_value.pop("zero_query_initialization", None)
            current_value.pop("zero_query_initialization", None)
        if checkpoint_value != current_value:
            raise RuntimeError(
                f"JCA config mismatch for {key}: checkpoint={checkpoint_value}, "
                f"current={current_value}"
            )
    state = load_file(str(path / "diffusion_pytorch_model.safetensors"), device="cpu")
    report = _strict_load(jca, state, "JCA")
    if config.get("state_sha256") != report["state_sha256"]:
        raise RuntimeError("JCA checkpoint hash does not match config.json.")
    return report


def load_plan_adapter_weights(
    plan_adapter: SurgicalPlanAdapter,
    path: str | Path,
    tag_vocab: Mapping[str, int],
) -> dict:
    path = Path(path) / "plan_adapter"
    with (path / "config.json").open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    current_config = plan_adapter.config_dict(tag_vocab)
    for key in (
        "input_dim",
        "cross_attention_dim",
        "num_tokens",
        "hidden_dim",
        "vocab_sha256",
    ):
        if config.get(key) != current_config.get(key):
            raise RuntimeError(
                f"Plan Adapter config mismatch for {key}: checkpoint={config.get(key)}, "
                f"current={current_config.get(key)}"
            )
    if config.get("vocab_sha256") != vocab_sha256(tag_vocab):
        raise RuntimeError("Plan Adapter vocabulary hash mismatch.")
    state = load_file(str(path / "diffusion_pytorch_model.safetensors"), device="cpu")
    report = _strict_load(plan_adapter, state, "Plan Adapter")
    if config.get("state_sha256") != report["state_sha256"]:
        raise RuntimeError("Plan Adapter checkpoint hash does not match config.json.")
    return report
