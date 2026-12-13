"""Pipeline transformasi & Domain Randomization untuk LeapGestRecog (PyTorch + Albumentations).

Tahap 8: Menambahkan strategi utama `tight_square_silhouette` (Unified Finger-Preserving Silhouette):
- Melakukan `tight_square_hand_crop` (kotak persegi 1:1 128x128), lalu mengubah citra NIR
  menjadi siluet geometri tangan bersih (Otsu thresholding + morphological closing 3x3 +
  Gaussian blur tipis 3x3) agar tekstur sensor NIR hilang dan model fokus 100% pada bentuk
  jari & telapak tangan — seragam dengan siluet MediaPipe pada webcam RGB.
- Domain Randomization khusus untuk zero-shot webcam:
  * Random morphological dilation / erosion (kernel 3x3) agar tahan variasi ketebalan jari
  * Rotasi +/-30 derajat, Affine (skala 0.78-1.18, translasi +/-10%, shear +/-10 deg)
  * Perspective transform ringan (meniru sudut kamera depan webcam)
  * CoarseDropout ringan untuk ketahanan terhadap oklusi parsial
- Tetap mendukung `tight_square_crop`, `letterbox_padding`, dan `direct_resize`.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import albumentations as A
import cv2
import numpy as np
import torch


def tight_square_hand_crop(
    image: np.ndarray,
    target_height: int = 128,
    target_width: int = 128,
    margin_ratio: float = 0.16,
    pad_value: int = 0,
    min_threshold: int = 22,
    suppress_bg_below: int = 14,
) -> np.ndarray:
    """Auto Tight Square Hand Crop (1:1) agar tangan selalu mengisi ~70-80% frame target."""
    src_h, src_w = image.shape[:2]
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    otsu_val, _ = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thresh = max(min_threshold, int(round(otsu_val * 0.55)))
    binary = (blurred >= thresh).astype(np.uint8) * 255

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)

    bbox: Optional[Tuple[int, int, int, int]] = None
    if num_labels > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        max_area = int(areas.max())
        min_keep = max(int(0.002 * src_h * src_w), int(0.08 * max_area))

        xs1, ys1, xs2, ys2 = [], [], [], []
        for idx in range(1, num_labels):
            if int(stats[idx, cv2.CC_STAT_AREA]) >= min_keep:
                x = int(stats[idx, cv2.CC_STAT_LEFT])
                y = int(stats[idx, cv2.CC_STAT_TOP])
                bw = int(stats[idx, cv2.CC_STAT_WIDTH])
                bh = int(stats[idx, cv2.CC_STAT_HEIGHT])
                xs1.append(x)
                ys1.append(y)
                xs2.append(x + bw)
                ys2.append(y + bh)

        if xs1:
            x1, y1, x2, y2 = min(xs1), min(ys1), max(xs2), max(ys2)
            if (x2 - x1) >= 12 and (y2 - y1) >= 12:
                bbox = (x1, y1, x2, y2)

    if bbox is None:
        side = min(src_h, src_w)
        cx, cy = src_w // 2, src_h // 2
        x1, y1 = max(0, cx - side // 2), max(0, cy - side // 2)
        bbox = (x1, y1, min(src_w, x1 + side), min(src_h, y1 + side))

    x1, y1, x2, y2 = bbox
    bw = x2 - x1
    bh = y2 - y1
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0

    side = max(16, int(round(max(bw, bh) * (1.0 + 2.0 * float(margin_ratio)))))
    half = side / 2.0

    sx1 = int(round(cx - half))
    sy1 = int(round(cy - half))
    sx2 = sx1 + side
    sy2 = sy1 + side

    pad_left = max(0, -sx1)
    pad_top = max(0, -sy1)
    pad_right = max(0, sx2 - src_w)
    pad_bottom = max(0, sy2 - src_h)

    crop_x1 = max(0, sx1)
    crop_y1 = max(0, sy1)
    crop_x2 = min(src_w, sx2)
    crop_y2 = min(src_h, sy2)

    cropped = image[crop_y1:crop_y2, crop_x1:crop_x2]
    if pad_left > 0 or pad_top > 0 or pad_right > 0 or pad_bottom > 0:
        border_val: Any = pad_value if cropped.ndim == 2 else (pad_value,) * cropped.shape[2]
        cropped = cv2.copyMakeBorder(
            cropped,
            pad_top,
            pad_bottom,
            pad_left,
            pad_right,
            borderType=cv2.BORDER_CONSTANT,
            value=border_val,
        )

    if suppress_bg_below > 0:
        if cropped.ndim == 2:
            cropped = np.where(cropped < suppress_bg_below, 0, cropped).astype(np.uint8)
        else:
            mask_dark = np.all(cropped < suppress_bg_below, axis=2, keepdims=True)
            cropped = np.where(mask_dark, 0, cropped).astype(np.uint8)

    interp = cv2.INTER_AREA if (cropped.shape[0] > target_height or cropped.shape[1] > target_width) else cv2.INTER_LINEAR
    return cv2.resize(cropped, (target_width, target_height), interpolation=interp)


def convert_nir_crop_to_silhouette(
    cropped_gray: np.ndarray,
    min_threshold: int = 24,
    otsu_scale: float = 0.60,
    blur_ksize: int = 3,
) -> np.ndarray:
    """Mengubah hasil tight_square_hand_crop NIR menjadi siluet tangan bersih (0..255).

    Menghilangkan tekstur/gradien sensor NIR via Otsu thresholding + morphological closing
    3x3 (menutup lubang mikro tanpa menutup lubang gesture OK/sela jari) + Gaussian blur 3x3.
    """
    gray = cropped_gray if cropped_gray.ndim == 2 else cv2.cvtColor(cropped_gray, cv2.COLOR_RGB2GRAY)
    smooth = cv2.GaussianBlur(gray, (3, 3), 0)

    # Hitung Otsu hanya pada piksel non-nol bila memungkinkan agar threshold adaptif terhadap kecerahan tangan
    otsu_val, _ = cv2.threshold(smooth, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thresh = max(int(min_threshold), int(round(otsu_val * float(otsu_scale))))
    binary = (smooth >= thresh).astype(np.uint8) * 255

    # Pembersihan bintik kecil + closing tipis 3x3 (tetap menjaga sela jari & lubang OK)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    # Pertahankan komponen utama tangan agar noise tepi hilang
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if num_labels > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        max_area = int(areas.max())
        min_keep = max(25, int(0.06 * max_area))
        clean = np.zeros_like(binary)
        for idx in range(1, num_labels):
            if int(stats[idx, cv2.CC_STAT_AREA]) >= min_keep:
                clean[labels == idx] = 255
        binary = clean

    if blur_ksize >= 3 and (blur_ksize % 2 == 1):
        binary = cv2.GaussianBlur(binary, (blur_ksize, blur_ksize), 0)

    return binary


def tight_square_silhouette(
    image: np.ndarray,
    target_height: int = 128,
    target_width: int = 128,
    margin_ratio: float = 0.16,
    pad_value: int = 0,
) -> np.ndarray:
    """Pipeline lengkap sisi Kaggle: Tight Square Hand Crop (128x128) -> Unified Silhouette."""
    cropped = tight_square_hand_crop(
        image,
        target_height=target_height,
        target_width=target_width,
        margin_ratio=margin_ratio,
        pad_value=pad_value,
    )
    return convert_nir_crop_to_silhouette(cropped)


def apply_random_morphology(image: np.ndarray, prob: float = 0.60, kernel_size: int = 3) -> np.ndarray:
    """Domain randomization ketebalan jari acak (erode/dilate 3x3 + re-blur tipis 3x3)."""
    if random.random() > prob:
        return image

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    op = random.choice(["erode_1", "dilate_1", "dilate_2"])
    if op == "erode_1":
        out = cv2.erode(image, k, iterations=1)
    elif op == "dilate_1":
        out = cv2.dilate(image, k, iterations=1)
    else:
        out = cv2.dilate(image, k, iterations=2)

    return cv2.GaussianBlur(out, (3, 3), 0)


def apply_resize_strategy(
    image: np.ndarray,
    target_height: int,
    target_width: int,
    strategy: str = "tight_square_silhouette",
    pad_value: int = 0,
    crop_margin_ratio: float = 0.16,
) -> np.ndarray:
    """Mengubah ukuran citra (H, W) atau (H, W, C) menggunakan strategi yang dipilih."""
    if strategy == "tight_square_silhouette":
        return tight_square_silhouette(
            image,
            target_height=target_height,
            target_width=target_width,
            margin_ratio=crop_margin_ratio,
            pad_value=pad_value,
        )

    if strategy == "tight_square_crop":
        return tight_square_hand_crop(
            image,
            target_height=target_height,
            target_width=target_width,
            margin_ratio=crop_margin_ratio,
            pad_value=pad_value,
        )

    if strategy == "direct_resize":
        interp = cv2.INTER_AREA if (image.shape[0] > target_height or image.shape[1] > target_width) else cv2.INTER_LINEAR
        return cv2.resize(image, (target_width, target_height), interpolation=interp)

    if strategy == "letterbox_padding":
        src_h, src_w = image.shape[:2]
        scale = min(target_width / float(src_w), target_height / float(src_h))
        new_w = max(1, int(round(src_w * scale)))
        new_h = max(1, int(round(src_h * scale)))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        resized = cv2.resize(image, (new_w, new_h), interpolation=interp)

        pad_w = target_width - new_w
        pad_h = target_height - new_h
        top = pad_h // 2
        bottom = pad_h - top
        left = pad_w // 2
        right = pad_w - left

        border_val: Any = pad_value if resized.ndim == 2 else (pad_value,) * resized.shape[2]
        return cv2.copyMakeBorder(
            resized,
            top,
            bottom,
            left,
            right,
            borderType=cv2.BORDER_CONSTANT,
            value=border_val,
        )

    raise ValueError(
        f"Strategi resize tidak dikenal: '{strategy}'. "
        "Pilih 'tight_square_silhouette', 'tight_square_crop', 'letterbox_padding', atau 'direct_resize'."
    )


class GestureImageTransform:
    """Wrapper transformasi terpadu yang mengembalikan torch.FloatTensor berbentuk (C, H, W)."""

    def __init__(
        self,
        input_height: int,
        input_width: int,
        resize_strategy: str,
        mean: Sequence[float],
        std: Sequence[float],
        channels: int = 1,
        pad_value: int = 0,
        crop_margin_ratio: float = 0.16,
        albumentations_pipeline: Optional[A.Compose] = None,
        random_morph_prob: float = 0.0,
    ) -> None:
        self.input_height = int(input_height)
        self.input_width = int(input_width)
        self.resize_strategy = str(resize_strategy)
        self.channels = int(channels)
        self.pad_value = int(pad_value)
        self.crop_margin_ratio = float(crop_margin_ratio)
        self.mean = tuple(float(m) for m in mean)
        self.std = tuple(float(s) for s in std)
        self.aug = albumentations_pipeline
        self.random_morph_prob = float(random_morph_prob)

        if len(self.mean) != self.channels or len(self.std) != self.channels:
            raise ValueError(
                f"Panjang mean ({len(self.mean)}) dan std ({len(self.std)}) "
                f"harus sama dengan jumlah kanal ({self.channels})."
            )

    def _ensure_channels(self, image: np.ndarray) -> np.ndarray:
        if self.channels == 1:
            if image.ndim == 3:
                image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            return image
        if self.channels == 3:
            if image.ndim == 2:
                return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            if image.ndim == 3 and image.shape[2] == 1:
                return np.repeat(image, 3, axis=2)
            return image
        raise ValueError(f"Jumlah kanal tidak didukung: {self.channels}. Gunakan 1 atau 3.")

    def __call__(self, image: np.ndarray) -> torch.Tensor:
        if not isinstance(image, np.ndarray):
            image = np.asarray(image)

        img = self._ensure_channels(image)
        img = apply_resize_strategy(
            img,
            target_height=self.input_height,
            target_width=self.input_width,
            strategy=self.resize_strategy,
            pad_value=self.pad_value,
            crop_margin_ratio=self.crop_margin_ratio,
        )

        if self.random_morph_prob > 0.0:
            img = apply_random_morphology(img, prob=self.random_morph_prob, kernel_size=3)

        if self.aug is not None:
            img = self.aug(image=img)["image"]

        arr = img.astype(np.float32) / 255.0
        if arr.ndim == 2:
            arr = arr[None, :, :]
        else:
            arr = np.transpose(arr, (2, 0, 1))

        mean_arr = np.asarray(self.mean, dtype=np.float32)[:, None, None]
        std_arr = np.asarray(self.std, dtype=np.float32)[:, None, None]
        arr = (arr - mean_arr) / std_arr

        return torch.from_numpy(np.ascontiguousarray(arr)).to(dtype=torch.float32)


def load_norm_stats(
    cfg: Dict[str, Any],
    norm_stats: Optional[Dict[str, Any]] = None,
    project_root: Optional[Path] = None,
) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
    """Memuat mean & std dari dict yang diberikan, file JSON normalisasi, atau default YAML."""
    if norm_stats is not None:
        return tuple(float(m) for m in norm_stats["mean"]), tuple(float(s) for s in norm_stats["std"])

    stats_rel = cfg.get("dataset", {}).get("norm_stats_path")
    if stats_rel:
        stats_path = Path(stats_rel)
        if not stats_path.is_absolute() and project_root is not None:
            stats_path = project_root / stats_path
        if stats_path.is_file():
            with open(stats_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            return tuple(float(m) for m in loaded["mean"]), tuple(float(s) for s in loaded["std"])

    pp_cfg = cfg["preprocessing"]
    return (
        tuple(float(m) for m in pp_cfg.get("default_mean", [0.5])),
        tuple(float(s) for s in pp_cfg.get("default_std", [0.5])),
    )


def _build_affine_transform(
    scale_range: Tuple[float, float],
    shift_limit: float,
    rotation_limit_deg: float,
    shear_limit_deg: float,
    pad_value: int,
    prob: float,
) -> A.BasicTransform:
    common_kwargs: Dict[str, Any] = {
        "scale": scale_range,
        "translate_percent": (-shift_limit, shift_limit),
        "rotate": (-rotation_limit_deg, rotation_limit_deg),
        "shear": (-shear_limit_deg, shear_limit_deg),
        "border_mode": cv2.BORDER_CONSTANT,
        "p": prob,
    }
    try:
        return A.Affine(**common_kwargs, fill=pad_value)
    except TypeError:
        return A.Affine(**common_kwargs, cval=pad_value)


def _build_perspective_transform(scale: Tuple[float, float], pad_value: int, prob: float) -> A.BasicTransform:
    common_kwargs: Dict[str, Any] = {
        "scale": scale,
        "keep_size": True,
        "border_mode": cv2.BORDER_CONSTANT,
        "p": prob,
    }
    try:
        return A.Perspective(**common_kwargs, fill=pad_value)
    except TypeError:
        return A.Perspective(**common_kwargs, pad_val=pad_value)


def _build_coarse_dropout(
    max_holes: int,
    hole_size: int,
    pad_value: int,
    prob: float,
) -> A.BasicTransform:
    try:
        return A.CoarseDropout(
            num_holes_range=(1, max(1, max_holes)),
            hole_height_range=(max(4, hole_size // 2), max(8, hole_size)),
            hole_width_range=(max(4, hole_size // 2), max(8, hole_size)),
            fill=pad_value,
            p=prob,
        )
    except TypeError:
        return A.CoarseDropout(
            max_holes=max(1, max_holes),
            max_height=max(8, hole_size),
            max_width=max(8, hole_size),
            fill_value=pad_value,
            p=prob,
        )


def build_train_transform(
    cfg: Dict[str, Any],
    norm_stats: Optional[Dict[str, Any]] = None,
    project_root: Optional[Path] = None,
    skip_crop_resize: bool = False,
) -> Callable[[np.ndarray], torch.Tensor]:
    """Membangun pipeline transformasi + Domain Randomization untuk data latih."""
    ds_cfg = cfg["dataset"]
    pp_cfg = cfg["preprocessing"]
    aug_cfg = cfg.get("augmentation", {})

    channels = int(ds_cfg.get("channels", 1))
    pad_value = int(pp_cfg.get("pad_value", 0))
    crop_margin = float(pp_cfg.get("crop_margin_ratio", 0.16))
    mean, std = load_norm_stats(cfg, norm_stats=norm_stats, project_root=project_root)

    aug_ops = []
    random_morph_prob = 0.0
    if aug_cfg.get("enabled", True):
        random_morph_prob = float(aug_cfg.get("random_morphology_prob", 0.0))

        affine_prob = float(aug_cfg.get("affine_prob", 0.85))
        if affine_prob > 0:
            if "scale_min" in aug_cfg and "scale_max" in aug_cfg:
                scale_range = (float(aug_cfg["scale_min"]), float(aug_cfg["scale_max"]))
            else:
                s_lim = float(aug_cfg.get("scale_limit", 0.15))
                scale_range = (max(0.1, 1.0 - s_lim), 1.0 + s_lim)
            aug_ops.append(
                _build_affine_transform(
                    scale_range=scale_range,
                    shift_limit=float(aug_cfg.get("shift_limit", 0.10)),
                    rotation_limit_deg=float(aug_cfg.get("rotation_limit_deg", 30)),
                    shear_limit_deg=float(aug_cfg.get("shear_limit_deg", 10)),
                    pad_value=pad_value,
                    prob=affine_prob,
                )
            )

        persp_prob = float(aug_cfg.get("perspective_prob", 0.0))
        if persp_prob > 0:
            aug_ops.append(
                _build_perspective_transform(
                    scale=(0.02, float(aug_cfg.get("perspective_scale_max", 0.07))),
                    pad_value=pad_value,
                    prob=persp_prob,
                )
            )

        bc_prob = float(aug_cfg.get("brightness_contrast_prob", 0.0))
        if bc_prob > 0:
            aug_ops.append(
                A.RandomBrightnessContrast(
                    brightness_limit=float(aug_cfg.get("brightness_limit", 0.25)),
                    contrast_limit=float(aug_cfg.get("contrast_limit", 0.25)),
                    p=bc_prob,
                )
            )

        cd_prob = float(aug_cfg.get("coarse_dropout_prob", 0.25))
        if cd_prob > 0:
            aug_ops.append(
                _build_coarse_dropout(
                    max_holes=int(aug_cfg.get("coarse_dropout_max_holes", 2)),
                    hole_size=int(aug_cfg.get("coarse_dropout_hole_size", 14)),
                    pad_value=pad_value,
                    prob=cd_prob,
                )
            )

        hflip_prob = float(aug_cfg.get("horizontal_flip_prob", 0.0))
        if hflip_prob > 0:
            aug_ops.append(A.HorizontalFlip(p=hflip_prob))

    aug_compose = A.Compose(aug_ops) if aug_ops else None

    strategy = "direct_resize" if skip_crop_resize else str(pp_cfg["resize_strategy"])
    return GestureImageTransform(
        input_height=int(pp_cfg["input_height"]),
        input_width=int(pp_cfg["input_width"]),
        resize_strategy=strategy,
        mean=mean,
        std=std,
        channels=channels,
        pad_value=pad_value,
        crop_margin_ratio=crop_margin,
        albumentations_pipeline=aug_compose,
        random_morph_prob=random_morph_prob,
    )


def build_eval_transform(
    cfg: Dict[str, Any],
    norm_stats: Optional[Dict[str, Any]] = None,
    project_root: Optional[Path] = None,
    skip_crop_resize: bool = False,
) -> Callable[[np.ndarray], torch.Tensor]:
    """Membangun pipeline transformasi deterministik tanpa augmentasi untuk val & test."""
    ds_cfg = cfg["dataset"]
    pp_cfg = cfg["preprocessing"]

    channels = int(ds_cfg.get("channels", 1))
    pad_value = int(pp_cfg.get("pad_value", 0))
    crop_margin = float(pp_cfg.get("crop_margin_ratio", 0.16))
    mean, std = load_norm_stats(cfg, norm_stats=norm_stats, project_root=project_root)

    strategy = "direct_resize" if skip_crop_resize else str(pp_cfg["resize_strategy"])
    return GestureImageTransform(
        input_height=int(pp_cfg["input_height"]),
        input_width=int(pp_cfg["input_width"]),
        resize_strategy=strategy,
        mean=mean,
        std=std,
        channels=channels,
        pad_value=pad_value,
        crop_margin_ratio=crop_margin,
        albumentations_pipeline=None,
        random_morph_prob=0.0,
    )
