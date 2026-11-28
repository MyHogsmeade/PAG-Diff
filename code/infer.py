#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from ip2p_dual.checkpointing import (
    load_jca_weights,
    load_plan_adapter_weights,
    read_extension_manifest,
)
from ip2p_dual.data import (
    contour_path_for,
    extract_plan_text,
    load_manifest_records,
    make_overlay,
    make_soft_region_prior,
    resolve_sample_path,
)
from ip2p_dual.inference import (
    run_extended_dual_stream,
    run_official_independent_streams,
)
from ip2p_dual.jca import JCAController
from ip2p_dual.modeling import ExtendedIP2PModel
from ip2p_dual.plan_adapter import SurgicalPlanAdapter, encode_tags
from ip2p_dual.runtime import (
    assert_runtime_versions,
    inspect_loaded_unet,
    load_official_pipeline,
    resolve_dtype,
    set_inference_scheduler,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Official and extended dual-stream IP2P inference.")
    parser.add_argument("--model_dir", required=True)
    parser.add_argument("--data_root_path", required=True)
    parser.add_argument("--manifest_path")
    parser.add_argument("--split", default="test")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--mode", choices=["official_single", "dual"], default="dual")
    parser.add_argument("--use_jca", action="store_true")
    parser.add_argument(
        "--jca_scale",
        type=float,
        default=None,
        help="Optional inference-time override; defaults to the checkpoint value.",
    )
    parser.add_argument("--use_plan_adapter", action="store_true")
    parser.add_argument("--num_samples", type=int, default=10)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--stream2_mode", choices=["contour", "overlay"], default="overlay")
    parser.add_argument("--image_text_prefix", default="postoperative xray: ")
    parser.add_argument(
        "--stream2_text_prefix",
        default="postoperative xray with white contour overlay: ",
    )
    parser.add_argument("--plan_text_key", default="canonical_surgical_prompt_v03")
    parser.add_argument("--scheme_tags_key", default="scheme_tags_v03")
    parser.add_argument("--overlay_color", default="white")
    parser.add_argument("--overlay_alpha", type=float, default=1.0)
    parser.add_argument("--overlay_threshold", type=int, default=128)
    parser.add_argument("--region_dilate_radius", type=int, default=None)
    parser.add_argument("--region_blur_sigma", type=float, default=None)
    parser.add_argument("--num_inference_steps", type=int, default=50)
    parser.add_argument("--guidance_scale", type=float, default=5.0)
    parser.add_argument("--image_guidance_scale", type=float, default=2.0)
    parser.add_argument("--scheduler", choices=["saved", "ddim"], default="saved")
    parser.add_argument("--dtype", choices=["fp16", "bf16", "fp32"], default="fp16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--image_output_suffix",
        default="image",
        help="Filename suffix for the generated image stream, e.g. 'pred'.",
    )
    parser.add_argument(
        "--save-panel",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Save the four-column visualization panel.",
    )
    parser.add_argument(
        "--save-stream2",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Save the generated second-stream image as a separate file.",
    )
    parser.add_argument(
        "--save-jca-diagnostics",
        action="store_true",
        help="Save per-denoising-step JCA modulation coefficients as JSON.",
    )
    parser.add_argument(
        "--jca-diagnostics-every-n-steps",
        type=int,
        default=1,
        help="Record JCA diagnostics every N denoising steps (the last is always kept).",
    )
    parser.add_argument("--local_files_only", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def load_case(args, item: dict, index: int) -> dict:
    root = Path(args.data_root_path)
    image_path = resolve_sample_path(root, item["original_image"])
    contour_path = (
        resolve_sample_path(root, item["original_image_contour"])
        if "original_image_contour" in item
        else contour_path_for(image_path)
    )
    image = Image.open(image_path).convert("RGB").resize(
        (args.resolution, args.resolution), Image.Resampling.BICUBIC
    )
    contour = Image.open(contour_path).convert("L")
    if args.stream2_mode == "overlay":
        stream2 = make_overlay(
            image,
            contour,
            color=args.overlay_color,
            alpha=args.overlay_alpha,
            threshold=args.overlay_threshold,
        )
    else:
        stream2 = contour.convert("RGB").resize(
            (args.resolution, args.resolution), Image.Resampling.NEAREST
        )
    plan = extract_plan_text(item, args.plan_text_key)
    return {
        "case_id": str(item.get("case_id", index)),
        "image": image,
        "stream2": stream2,
        "image_prompt": args.image_text_prefix + plan,
        "stream2_prompt": args.stream2_text_prefix + plan,
        "tags": item.get(args.scheme_tags_key),
        "region_prior": make_soft_region_prior(
            contour,
            size=args.resolution,
            dilate_radius=args.region_dilate_radius,
            blur_sigma=args.region_blur_sigma,
        ),
    }


def save_panel(path: Path, case: dict, image_output, stream2_output) -> None:
    size = case["image"].size
    labels = ["Condition image", "Generated image", "Condition stream2", "Generated stream2"]
    images = [case["image"], image_output, case["stream2"], stream2_output]
    header = 44
    canvas = Image.new("RGB", (size[0] * 4, size[1] + header), "white")
    draw = ImageDraw.Draw(canvas)
    for column, (label, image) in enumerate(zip(labels, images)):
        x = column * size[0]
        draw.text((x + 8, 8), label, fill="black")
        canvas.paste(image.resize(size), (x, header))
    canvas.save(path)


def build_extensions(args, pipe, extension_root: Path, device, dtype):
    if not args.use_jca and not args.use_plan_adapter:
        return ExtendedIP2PModel(pipe.unet), None
    if not (extension_root / "extension_config.json").is_file():
        raise FileNotFoundError(
            f"Extensions were requested but {extension_root}/extension_config.json is missing."
        )
    manifest = read_extension_manifest(extension_root)
    jca = None
    if args.use_jca:
        if not manifest.get("use_jca"):
            raise RuntimeError("Checkpoint does not contain JCA weights.")
        stages = manifest.get("jca_stages")
        if isinstance(stages, list):
            stages = ",".join(stages)
        jca = JCAController(
            pipe.unet,
            stages or "all",
            scale=(
                float(args.jca_scale)
                if args.jca_scale is not None
                else float(manifest.get("jca_scale", 1.0))
            ),
            scale_mode=str(manifest.get("jca_scale_mode", "fixed")),
            timestep_embed_dim=int(manifest.get("jca_timestep_embed_dim", 128)),
            timestep_hidden_dim=int(manifest.get("jca_timestep_hidden_dim", 128)),
        )
        if str(manifest.get("jca_scale_mode", "fixed")) == "region":
            jca.enable_region_modulation(
                plan_dim=int(pipe.unet.config.cross_attention_dim),
                hidden_dim=int(manifest.get("region_hidden_dim", 256)),
                base_channels=int(manifest.get("region_adapter_channels", 32)),
                gate_min=float(manifest.get("region_gate_min", 0.25)),
                init_bias=float(manifest.get("region_jca_init_bias", -5.0)),
                gate_dropout=0.0,
            )
        if str(manifest.get("jca_scale_mode", "fixed")) == "region_only":
            jca.enable_region_only_modulation(
                base_channels=int(manifest.get("region_adapter_channels", 32)),
                gate_min=float(manifest.get("region_gate_min", 0.25)),
                gate_dropout=0.0,
            )
        if str(manifest.get("jca_scale_mode", "fixed")) == "region_query":
            jca.enable_region_query(
                base_channels=int(manifest.get("region_adapter_channels", 32)),
                query_scale=float(manifest.get("region_query_scale", 0.1)),
                dropout=0.0,
            )
        jca.to(device=device, dtype=dtype)
        print("JCA load report:", load_jca_weights(jca, extension_root))

    plan_adapter = None
    tag_vocab = None
    if args.use_plan_adapter:
        if not manifest.get("use_plan_adapter"):
            raise RuntimeError("Checkpoint does not contain Plan Adapter weights.")
        with (extension_root / "plan_adapter" / "config.json").open(
            "r", encoding="utf-8"
        ) as handle:
            config = json.load(handle)
        tag_vocab = config["tag_vocab"]
        plan_adapter = SurgicalPlanAdapter(
            input_dim=config["input_dim"],
            cross_attention_dim=config["cross_attention_dim"],
            num_tokens=config["num_tokens"],
            hidden_dim=config["hidden_dim"],
        ).to(device=device, dtype=dtype)
        print(
            "Plan Adapter load report:",
            load_plan_adapter_weights(plan_adapter, extension_root, tag_vocab),
        )
    return ExtendedIP2PModel(
        pipe.unet, jca=jca, plan_adapter=plan_adapter
    ), tag_vocab


def main() -> None:
    args = parse_args()
    if not args.image_output_suffix or any(
        character in args.image_output_suffix for character in ("/", "\\")
    ):
        raise ValueError("image_output_suffix must be a non-empty filename suffix.")
    if args.jca_diagnostics_every_n_steps < 1:
        raise ValueError("jca_diagnostics_every_n_steps must be at least 1.")
    if args.save_jca_diagnostics and not args.use_jca:
        raise ValueError("--save-jca-diagnostics requires --use_jca.")
    assert_runtime_versions()
    if args.mode == "official_single" and (args.use_jca or args.use_plan_adapter):
        raise ValueError("official_single forbids JCA and Plan Adapter.")
    model_dir = Path(args.model_dir)
    extension_manifest = (
        read_extension_manifest(model_dir)
        if (model_dir / "extension_config.json").is_file()
        else {}
    )
    if args.region_dilate_radius is None:
        args.region_dilate_radius = int(
            extension_manifest.get("region_dilate_radius", 15)
        )
    if args.region_blur_sigma is None:
        args.region_blur_sigma = float(
            extension_manifest.get("region_blur_sigma", 7.0)
        )
    pipeline_dir = model_dir / "pipeline" if (model_dir / "pipeline").is_dir() else model_dir
    dtype = resolve_dtype(args.dtype)
    pipe = load_official_pipeline(
        pipeline_dir,
        torch_dtype=dtype,
        device=args.device,
        local_files_only=args.local_files_only,
    )
    set_inference_scheduler(pipe, args.scheduler)
    print(
        "Official UNet load check:",
        json.dumps(
            inspect_loaded_unet(pipeline_dir, pipe.unet),
            ensure_ascii=False,
            indent=2,
        ),
    )
    model, tag_vocab = build_extensions(
        args, pipe, model_dir, torch.device(args.device), dtype
    )
    model.eval()

    records = load_manifest_records(
        args.data_root_path, args.split, args.manifest_path
    )[: args.num_samples]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = output_dir / "metadata.jsonl"
    with metadata_path.open("w", encoding="utf-8") as metadata:
        for index, item in enumerate(records):
            case = load_case(args, item, index)
            if args.mode == "official_single":
                generator = torch.Generator(device=args.device).manual_seed(args.seed + index)
                result = pipe(
                    prompt=case["image_prompt"],
                    image=case["image"],
                    num_inference_steps=args.num_inference_steps,
                    guidance_scale=args.guidance_scale,
                    image_guidance_scale=args.image_guidance_scale,
                    generator=generator,
                )
                image_output = result.images[0]
                stream2_output = case["stream2"]
            elif not args.use_jca and not args.use_plan_adapter:
                result = run_official_independent_streams(
                    pipe,
                    image_prompt=case["image_prompt"],
                    stream2_prompt=case["stream2_prompt"],
                    image_condition=case["image"],
                    stream2_condition=case["stream2"],
                    num_inference_steps=args.num_inference_steps,
                    guidance_scale=args.guidance_scale,
                    image_guidance_scale=args.image_guidance_scale,
                    image_generator=torch.Generator(device=args.device).manual_seed(
                        args.seed + index
                    ),
                    stream2_generator=torch.Generator(device=args.device).manual_seed(
                        args.seed + index
                    ),
                )
                image_output = result.image[0]
                stream2_output = result.stream2[0]
            else:
                features = (
                    encode_tags(case["tags"], tag_vocab).unsqueeze(0)
                    if tag_vocab is not None
                    else None
                )
                result = run_extended_dual_stream(
                    pipe,
                    model,
                    image_prompts=[case["image_prompt"]],
                    stream2_prompts=[case["stream2_prompt"]],
                    image_conditions=[case["image"]],
                    stream2_conditions=[case["stream2"]],
                    scheme_features=features,
                    region_priors=case["region_prior"].unsqueeze(0),
                    num_inference_steps=args.num_inference_steps,
                    guidance_scale=args.guidance_scale,
                    image_guidance_scale=args.image_guidance_scale,
                    generator=torch.Generator(device=args.device).manual_seed(
                        args.seed + index
                    ),
                    trace_jca_diagnostics=args.save_jca_diagnostics,
                    jca_diagnostics_every_n_steps=(
                        args.jca_diagnostics_every_n_steps
                    ),
                )
                image_output = result.image[0]
                stream2_output = result.stream2[0]

            stem = f"{index:04d}_{case['case_id']}"
            image_path = output_dir / f"{stem}_{args.image_output_suffix}.png"
            stream2_path = output_dir / f"{stem}_stream2.png"
            panel_path = output_dir / f"{stem}_panel.png"
            jca_diagnostics_path = output_dir / f"{stem}_jca_diagnostics.json"
            image_output.save(image_path)
            if args.save_stream2:
                stream2_output.save(stream2_path)
            if args.save_panel:
                save_panel(panel_path, case, image_output, stream2_output)
            if args.save_jca_diagnostics:
                diagnostics_payload = {
                    "index": index,
                    "case_id": case["case_id"],
                    "seed": args.seed + index,
                    "num_inference_steps": args.num_inference_steps,
                    "guidance_scale": args.guidance_scale,
                    "image_guidance_scale": args.image_guidance_scale,
                    "jca_scale_mode": (
                        model.jca.scale_mode if model.jca is not None else None
                    ),
                    "jca_base_scale": (
                        model.jca.scale if model.jca is not None else None
                    ),
                    "records": result.jca_diagnostics,
                }
                with jca_diagnostics_path.open("w", encoding="utf-8") as handle:
                    json.dump(
                        diagnostics_payload,
                        handle,
                        ensure_ascii=False,
                        indent=2,
                    )
            record = {
                "index": index,
                "case_id": case["case_id"],
                "image_prompt": case["image_prompt"],
                "stream2_prompt": case["stream2_prompt"],
                "image_output": str(image_path),
                "stream2_output": str(stream2_path) if args.save_stream2 else None,
                "panel": str(panel_path) if args.save_panel else None,
                "jca_diagnostics": (
                    str(jca_diagnostics_path)
                    if args.save_jca_diagnostics
                    else None
                ),
                "mode": args.mode,
                "use_jca": args.use_jca,
                "use_plan_adapter": args.use_plan_adapter,
                "seed": args.seed + index,
            }
            metadata.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(f"[{index + 1}/{len(records)}] saved {image_path}")


if __name__ == "__main__":
    main()
