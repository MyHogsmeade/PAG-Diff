from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Mapping, Optional

import numpy as np
import torch
from PIL import Image, ImageFilter
from torch.utils.data import Dataset
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

from .plan_adapter import encode_tags


def resolve_sample_path(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def contour_path_for(image_path: Path) -> Path:
    return image_path.with_name(f"{image_path.stem}_curve_bg{image_path.suffix}")


# 图像部分预处理
def image_to_tensor(image: Image.Image, size: int) -> torch.Tensor:
    """Match M1 training: RGB, square bicubic resize, [-1, 1]."""
    image = image.convert("RGB").resize((size, size), resample=Image.Resampling.BICUBIC)
    array = np.asarray(image, dtype=np.float32).transpose(2, 0, 1)
    return torch.from_numpy(array / 127.5 - 1.0)


# 轮廓部分预处理
def contour_to_tensor(image: Image.Image, size: int) -> torch.Tensor:
    image = image.convert("L").resize((size, size), resample=Image.Resampling.NEAREST)
    array = (np.asarray(image, dtype=np.float32) > 127.5).astype(np.float32)
    array = np.repeat(array[None], 3, axis=0)
    return torch.from_numpy(array * 2.0 - 1.0)


def make_overlay(
    image: Image.Image,
    contour: Image.Image,
    *,
    color: str,
    alpha: float,
    threshold: int,
) -> Image.Image:
    colors = {
        "white": (255, 255, 255),
        "red": (255, 0, 0),
        "green": (0, 255, 0),
        "blue": (0, 0, 255),
    }
    if color not in colors:
        raise ValueError(f"Unsupported overlay color {color!r}.")
    base = np.asarray(image.convert("RGB"), dtype=np.float32).copy()
    mask = np.asarray(
        contour.convert("L").resize(image.size, Image.Resampling.NEAREST)
    ) >= threshold
    base[mask] = (1.0 - alpha) * base[mask] + alpha * np.asarray(colors[color])
    return Image.fromarray(np.clip(base, 0, 255).astype(np.uint8), mode="RGB")


def make_soft_region_prior(
    contour: Image.Image,
    *,
    size: int,
    dilate_radius: int = 15,
    blur_sigma: float = 7.0,
) -> torch.Tensor:
    contour = contour.convert("L").resize(
        (size, size), resample=Image.Resampling.NEAREST
    )
    binary = (np.asarray(contour, dtype=np.uint8) > 128).astype(np.uint8) * 255
    mask = Image.fromarray(binary, mode="L")
    kernel = 2 * int(dilate_radius) + 1
    if kernel > 1:
        mask = mask.filter(ImageFilter.MaxFilter(kernel))
    if blur_sigma > 0:
        mask = mask.filter(ImageFilter.GaussianBlur(radius=float(blur_sigma)))
    return torch.from_numpy(
        np.asarray(mask, dtype=np.float32).copy()[None] / 255.0
    ).clamp(0, 1)


def extract_plan_text(item: Mapping, key: str) -> str:
    if key != "edit_prompt":
        value = item.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    value = str(item.get("edit_prompt", "")).strip()
    marker = "Treatment plan:"
    return value.split(marker, 1)[1].strip() if marker in value else value


class TPDualStreamDataset(Dataset):
    def __init__(
        self,
        root: str | Path,
        tokenizer,
        *,
        split: str = "train",
        manifest_path: Optional[str | Path] = None,
        resolution: int = 512,
        stream2_mode: str = "overlay",
        image_text_prefix: str = "postoperative xray: ",
        stream2_text_prefix: str = "postoperative xray with white contour overlay: ",
        plan_text_key: str = "canonical_surgical_prompt_v03",
        tag_vocab: Optional[Mapping[str, int]] = None,
        scheme_tags_key: str = "scheme_tags_v03",
        overlay_color: str = "white",
        overlay_alpha: float = 1.0,
        overlay_threshold: int = 128,
        use_augmentation: bool = False,
        augmentation_hflip_prob: float = 0.0,
        augmentation_rotation_degrees: float = 3.0,
        augmentation_translate_fraction: float = 0.02,
        augmentation_scale_min: float = 0.98,
        augmentation_scale_max: float = 1.02,
        augmentation_brightness: float = 0.05,
        augmentation_contrast: float = 0.05,
        use_region_jca: bool = False,
        region_dilate_radius: int = 15,
        region_blur_sigma: float = 7.0,
    ) -> None:
        self.root = Path(root)
        self.tokenizer = tokenizer
        self.resolution = int(resolution)
        self.stream2_mode = stream2_mode
        self.image_text_prefix = image_text_prefix
        self.stream2_text_prefix = stream2_text_prefix
        self.plan_text_key = plan_text_key
        self.tag_vocab = dict(tag_vocab) if tag_vocab is not None else None
        self.scheme_tags_key = scheme_tags_key
        self.overlay_color = overlay_color
        self.overlay_alpha = float(overlay_alpha)
        self.overlay_threshold = int(overlay_threshold)
        self.use_augmentation = bool(use_augmentation)
        self.augmentation_hflip_prob = float(augmentation_hflip_prob)
        self.augmentation_rotation_degrees = float(augmentation_rotation_degrees)
        self.augmentation_translate_fraction = float(augmentation_translate_fraction)
        self.augmentation_scale_min = float(augmentation_scale_min)
        self.augmentation_scale_max = float(augmentation_scale_max)
        self.augmentation_brightness = float(augmentation_brightness)
        self.augmentation_contrast = float(augmentation_contrast)
        self.use_region_jca = bool(use_region_jca)
        self.region_dilate_radius = int(region_dilate_radius)
        self.region_blur_sigma = float(region_blur_sigma)

        if self.stream2_mode not in {"contour", "overlay"}:
            raise ValueError("stream2_mode must be 'contour' or 'overlay'.")
        if not 0.0 <= self.augmentation_hflip_prob <= 1.0:
            raise ValueError("augmentation_hflip_prob must be in [0, 1].")
        if self.augmentation_rotation_degrees < 0:
            raise ValueError("augmentation_rotation_degrees must be non-negative.")
        if not 0.0 <= self.augmentation_translate_fraction <= 1.0:
            raise ValueError("augmentation_translate_fraction must be in [0, 1].")
        if not 0 < self.augmentation_scale_min <= self.augmentation_scale_max:
            raise ValueError("augmentation scales must satisfy 0 < min <= max.")
        if self.augmentation_brightness < 0 or self.augmentation_contrast < 0:
            raise ValueError("photometric augmentation magnitudes must be non-negative.")
        if self.region_dilate_radius < 0 or self.region_blur_sigma < 0:
            raise ValueError("Region-prior dilation and blur must be non-negative.")
        manifest = (
            Path(manifest_path)
            if manifest_path is not None
            else self.root / "manifests" / f"{split}.jsonl"
        )
        if not manifest.is_file():
            raise FileNotFoundError(f"Manifest not found: {manifest}")
        with manifest.open("r", encoding="utf-8") as handle:
            self.samples = [json.loads(line) for line in handle if line.strip()]
        if not self.samples:
            raise RuntimeError(f"No samples found in {manifest}.")

    def __len__(self) -> int:
        return len(self.samples)

    def _tokenize(self, prompt: str) -> torch.Tensor:
        return self.tokenizer(
            prompt,
            max_length=self.tokenizer.model_max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        ).input_ids[0]

    def _augment_aligned(
        self,
        pre_image: Image.Image,
        post_image: Image.Image,
        pre_contour: Image.Image,
        post_contour: Image.Image,
    ) -> tuple[Image.Image, Image.Image, Image.Image, Image.Image]:
        """Apply one sampled transform to every aligned image in a case."""
        if not self.use_augmentation:
            return pre_image, post_image, pre_contour, post_contour

        width, height = pre_image.size
        angle = random.uniform(
            -self.augmentation_rotation_degrees,
            self.augmentation_rotation_degrees,
        )
        translate = (
            round(random.uniform(-1, 1) * self.augmentation_translate_fraction * width),
            round(random.uniform(-1, 1) * self.augmentation_translate_fraction * height),
        )
        scale = random.uniform(
            self.augmentation_scale_min, self.augmentation_scale_max
        )
        flip = random.random() < self.augmentation_hflip_prob

        def geometric(image: Image.Image, *, contour: bool) -> Image.Image:
            output = TF.affine(
                image,
                angle=angle,
                translate=translate,
                scale=scale,
                shear=[0.0, 0.0],
                interpolation=(
                    InterpolationMode.NEAREST
                    if contour
                    else InterpolationMode.BICUBIC
                ),
                fill=0,
            )
            return TF.hflip(output) if flip else output

        pre_image = geometric(pre_image, contour=False)
        post_image = geometric(post_image, contour=False)
        pre_contour = geometric(pre_contour, contour=True)
        post_contour = geometric(post_contour, contour=True)

        # Use identical factors for pre/post X-rays so augmentation cannot create
        # a false surgical difference. Overlays are constructed afterwards.
        brightness = random.uniform(
            max(0.0, 1.0 - self.augmentation_brightness),
            1.0 + self.augmentation_brightness,
        )
        contrast = random.uniform(
            max(0.0, 1.0 - self.augmentation_contrast),
            1.0 + self.augmentation_contrast,
        )
        pre_image = TF.adjust_contrast(
            TF.adjust_brightness(pre_image, brightness), contrast
        )
        post_image = TF.adjust_contrast(
            TF.adjust_brightness(post_image, brightness), contrast
        )
        return pre_image, post_image, pre_contour, post_contour

    def __getitem__(self, index: int) -> dict:
        item = self.samples[index]
        pre_image_path = resolve_sample_path(self.root, item["original_image"])
        post_image_path = resolve_sample_path(self.root, item["edited_image"])
        pre_contour_path = (
            resolve_sample_path(self.root, item["original_image_contour"])
            if "original_image_contour" in item
            else contour_path_for(pre_image_path)
        )
        post_contour_path = (
            resolve_sample_path(self.root, item["edited_image_contour"])
            if "edited_image_contour" in item
            else contour_path_for(post_image_path)
        )
        for path in (pre_image_path, post_image_path, pre_contour_path, post_contour_path):
            if not path.is_file():
                raise FileNotFoundError(f"Sample {index} references missing image: {path}")

        pre_image_pil = Image.open(pre_image_path).convert("RGB")
        post_image_pil = Image.open(post_image_path).convert("RGB")
        pre_contour_pil = Image.open(pre_contour_path).convert("L")
        post_contour_pil = Image.open(post_contour_path).convert("L")
        (
            pre_image_pil,
            post_image_pil,
            pre_contour_pil,
            post_contour_pil,
        ) = self._augment_aligned(
            pre_image_pil,
            post_image_pil,
            pre_contour_pil,
            post_contour_pil,
        )

        # 这里兼容纯contour和图像与轮廓重叠
        if self.stream2_mode == "contour":
            pre_stream2 = contour_to_tensor(pre_contour_pil, self.resolution)
            post_stream2 = contour_to_tensor(post_contour_pil, self.resolution)
        else:
            pre_overlay = make_overlay(
                pre_image_pil,
                pre_contour_pil,
                color=self.overlay_color,
                alpha=self.overlay_alpha,
                threshold=self.overlay_threshold,
            )
            post_overlay = make_overlay(
                post_image_pil,
                post_contour_pil,
                color=self.overlay_color,
                alpha=self.overlay_alpha,
                threshold=self.overlay_threshold,
            )
            pre_stream2 = image_to_tensor(pre_overlay, self.resolution)
            post_stream2 = image_to_tensor(post_overlay, self.resolution)

        # 两条流的文本提示构造
        plan_text = extract_plan_text(item, self.plan_text_key)
        image_prompt = self.image_text_prefix + plan_text
        stream2_prompt = self.stream2_text_prefix + plan_text
        scheme_feature = (
            encode_tags(item.get(self.scheme_tags_key), self.tag_vocab)
            if self.tag_vocab is not None
            else torch.zeros(0, dtype=torch.float32)
        )
        region_prior = (
            make_soft_region_prior(
                pre_contour_pil,
                size=self.resolution,
                dilate_radius=self.region_dilate_radius,
                blur_sigma=self.region_blur_sigma,
            )
            if self.use_region_jca
            else torch.zeros(1, self.resolution, self.resolution)
        )

        return {
            "pre_image": image_to_tensor(pre_image_pil, self.resolution),
            "post_image": image_to_tensor(post_image_pil, self.resolution),
            "pre_stream2": pre_stream2,
            "post_stream2": post_stream2,
            "post_contour_mask": (
                contour_to_tensor(post_contour_pil, self.resolution)[:1].add(1).div(2)
            ),
            "region_prior": region_prior,
            "image_input_ids": self._tokenize(image_prompt),
            "stream2_input_ids": self._tokenize(stream2_prompt),
            "scheme_feature": scheme_feature,
            "case_id": str(item.get("case_id", index)),
            "image_prompt": image_prompt,
            "stream2_prompt": stream2_prompt,
            "pre_image_path": str(pre_image_path),
            "pre_stream2_path": str(pre_contour_path),
        }


def dual_stream_collate(batch: list[dict]) -> dict:
    tensor_keys = (
        "pre_image",
        "post_image",
        "pre_stream2",
        "post_stream2",
        "image_input_ids",
        "stream2_input_ids",
        "scheme_feature",
        "post_contour_mask",
        "region_prior",
    )
    output = {key: torch.stack([item[key] for item in batch]) for key in tensor_keys}
    for key in (
        "case_id",
        "image_prompt",
        "stream2_prompt",
        "pre_image_path",
        "pre_stream2_path",
    ):
        output[f"{key}s"] = [item[key] for item in batch]
    return output


def load_manifest_records(
    root: str | Path, split: str, manifest_path: Optional[str | Path] = None
) -> list[dict]:
    root = Path(root)
    manifest = Path(manifest_path) if manifest_path else root / "manifests" / f"{split}.jsonl"
    with manifest.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]
