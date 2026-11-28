from __future__ import annotations

import importlib
from pathlib import Path
from typing import Optional


EXPECTED_VERSIONS = {
    "diffusers": "0.38.0",
}


def assert_runtime_versions() -> None:
    """Fail early when a behavior-defining dependency is not the pinned version."""
    mismatches = []
    for package, expected in EXPECTED_VERSIONS.items():
        module = importlib.import_module(package)
        actual = getattr(module, "__version__", None)
        if actual != expected:
            mismatches.append(f"{package}: expected {expected}, found {actual}")
    if mismatches:
        raise RuntimeError(
            "Runtime version mismatch. Exact official parity is only supported with:\n  "
            + "\n  ".join(mismatches)
        )


def resolve_dtype(name: str):
    import torch

    mapping = {
        "fp32": torch.float32,
        "float32": torch.float32,
        "fp16": torch.float16,
        "float16": torch.float16,
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
    }
    try:
        return mapping[name.lower()]
    except KeyError as exc:
        raise ValueError(f"Unsupported dtype {name!r}; choose fp32, fp16, or bf16.") from exc


def load_official_pipeline(
    model_path: str | Path,
    *,
    init_unet_from_pretrained: Optional[str | Path] = None,
    torch_dtype=None,
    device: Optional[str] = None,
    local_files_only: bool = True,
):
    """Load the complete saved IP2P pipeline, never a base model plus replacement UNet."""
    from diffusers import StableDiffusionInstructPix2PixPipeline

    model_path = Path(model_path)
    if not (model_path / "model_index.json").is_file():
        raise FileNotFoundError(
            f"{model_path} is not a complete Diffusers pipeline: model_index.json is missing."
        )
    required_files = (
        "unet/config.json",
        "vae/config.json",
        "text_encoder/config.json",
        "scheduler/scheduler_config.json",
        "tokenizer/tokenizer_config.json",
        "tokenizer/vocab.json",
        "tokenizer/merges.txt",
    )
    missing_files = [
        relative_path
        for relative_path in required_files
        if not (model_path / relative_path).is_file()
    ]
    if missing_files:
        raise FileNotFoundError(
            f"{model_path} is not a loadable complete Diffusers pipeline. "
            "Missing required component files: "
            + ", ".join(missing_files)
        )
    pipe = StableDiffusionInstructPix2PixPipeline.from_pretrained(
        str(model_path),
        torch_dtype=torch_dtype,
        safety_checker=None,
        feature_extractor=None,
        requires_safety_checker=False,
        local_files_only=local_files_only,
    )
    if init_unet_from_pretrained is not None:
        from diffusers import UNet2DConditionModel

        unet_source = Path(init_unet_from_pretrained)
        if (unet_source / "unet" / "config.json").is_file():
            subfolder = "unet"
        elif (unet_source / "config.json").is_file():
            subfolder = None
        else:
            raise FileNotFoundError(
                "No Diffusers UNet config found at "
                f"{unet_source} or {unet_source / 'unet'}."
            )
        pipe.unet = UNet2DConditionModel.from_pretrained(
            str(unet_source),
            subfolder=subfolder,
            torch_dtype=torch_dtype,
            local_files_only=local_files_only,
        )
    if pipe.unet.config.in_channels != 8:
        raise RuntimeError(
            f"Expected an 8-channel InstructPix2Pix UNet, got {pipe.unet.config.in_channels}."
        )
    if device is not None:
        pipe = pipe.to(device)
    return pipe


def inspect_loaded_unet(model_path: str | Path, unet) -> dict:
    """Compare loaded UNet keys/shapes with the saved safetensors without reloading it."""
    from safetensors import safe_open

    unet_dir = Path(model_path) / "unet"
    files = sorted(unet_dir.glob("*.safetensors"))
    loaded = unet.state_dict()
    if not files:
        return {
            "verified": False,
            "reason": f"No safetensors files found in {unet_dir}.",
            "loaded_tensor_count": len(loaded),
            "loaded_parameter_count": sum(tensor.numel() for tensor in loaded.values()),
        }
    checkpoint_shapes = {}
    for file in files:
        with safe_open(str(file), framework="pt", device="cpu") as handle:
            for key in handle.keys():
                checkpoint_shapes[key] = tuple(handle.get_slice(key).get_shape())
    missing = sorted(set(checkpoint_shapes) - set(loaded))
    unexpected = sorted(set(loaded) - set(checkpoint_shapes))
    shape_mismatches = {
        key: {
            "checkpoint": list(checkpoint_shapes[key]),
            "loaded": list(loaded[key].shape),
        }
        for key in set(checkpoint_shapes) & set(loaded)
        if checkpoint_shapes[key] != tuple(loaded[key].shape)
    }
    if missing or unexpected or shape_mismatches:
        raise RuntimeError(
            "Official UNet checkpoint verification failed: "
            f"missing={missing}, unexpected={unexpected}, "
            f"shape_mismatches={shape_mismatches}"
        )
    return {
        "verified": True,
        "checkpoint_files": [str(path) for path in files],
        "missing_keys": [],
        "unexpected_keys": [],
        "shape_mismatches": {},
        "loaded_tensor_count": len(loaded),
        "loaded_parameter_count": sum(tensor.numel() for tensor in loaded.values()),
    }


def set_inference_scheduler(pipe, scheduler_name: str) -> None:
    """Keep the checkpoint scheduler, or explicitly replace it with DDIM."""
    scheduler_name = scheduler_name.lower()
    if scheduler_name == "saved":
        return
    if scheduler_name == "ddim":
        from diffusers import DDIMScheduler

        pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
        return
    raise ValueError("--scheduler must be 'saved' or 'ddim'.")
