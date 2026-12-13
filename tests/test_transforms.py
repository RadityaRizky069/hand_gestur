"""Unit test otomatis untuk pipeline transformasi citra dan PyTorch Dataset."""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader

from src.data.dataset import LeapGestRecogDataset
from src.data.transforms import build_eval_transform, build_train_transform
from src.utils.config import PROJECT_ROOT, load_yaml_config
from src.utils.seed import seed_everything

BASE_CFG = load_yaml_config(PROJECT_ROOT / "configs" / "baseline_nir.yaml")


def _make_dummy_nir_image(height: int = 240, width: int = 640) -> np.ndarray:
    """Membuat citra sintetis NIR 640x240 menyerupai latar gelap dengan siluet tangan terang."""
    img = np.zeros((height, width), dtype=np.uint8)
    img[40:200, 200:440] = 200
    return img


@pytest.mark.parametrize("resize_strategy", ["tight_square_silhouette", "tight_square_crop", "letterbox_padding", "direct_resize"])
@pytest.mark.parametrize("channels", [1, 3])
def test_eval_transform_shape_dtype_and_range(resize_strategy: str, channels: int):
    """Verifikasi bentuk tensor (C, H, W), dtype float32, dan rentang nilai pasca-normalisasi."""
    cfg = copy.deepcopy(BASE_CFG)
    cfg["preprocessing"]["resize_strategy"] = resize_strategy
    cfg["dataset"]["channels"] = channels

    mean = [0.25] * channels
    std = [0.20] * channels
    norm_stats = {"mean": mean, "std": std}

    tf = build_eval_transform(cfg, norm_stats=norm_stats)
    img = _make_dummy_nir_image()
    tensor = tf(img)

    h = int(cfg["preprocessing"]["input_height"])
    w = int(cfg["preprocessing"]["input_width"])

    assert isinstance(tensor, torch.Tensor)
    assert tensor.shape == (channels, h, w)
    assert tensor.dtype == torch.float32
    assert torch.isfinite(tensor).all()

    # Nilai mentah [0, 1] setelah (x - mean) / std wajib berada di dalam [(0-m)/s, (1-m)/s]
    expected_min = (0.0 - mean[0]) / std[0] - 1e-4
    expected_max = (1.0 - mean[0]) / std[0] + 1e-4
    assert float(tensor.min()) >= expected_min
    assert float(tensor.max()) <= expected_max

    # Transformasi evaluasi wajib 100% deterministik
    tensor_repeat = tf(img)
    assert torch.allclose(tensor, tensor_repeat)


def test_letterbox_padding_preserves_aspect_ratio_borders():
    """Memastikan letterbox_padding pada 640x240 -> 128x128 menghasilkan border padding atas/bawah."""
    cfg = copy.deepcopy(BASE_CFG)
    cfg["preprocessing"]["resize_strategy"] = "letterbox_padding"
    cfg["preprocessing"]["input_height"] = 128
    cfg["preprocessing"]["input_width"] = 128
    cfg["dataset"]["channels"] = 1

    norm_stats = {"mean": [0.5], "std": [0.5]}
    tf = build_eval_transform(cfg, norm_stats=norm_stats)

    # Citra penuh putih (255); setelah letterbox 640x240 -> 128x48 + padding atas/bawah 40 piksel bernilai 0
    full_white = np.full((240, 640), 255, dtype=np.uint8)
    tensor = tf(full_white)

    # Baris paling atas & bawah adalah padding 0 -> (0 - 0.5) / 0.5 = -1.0
    assert torch.allclose(tensor[0, 0, :], torch.full((128,), -1.0))
    assert torch.allclose(tensor[0, -1, :], torch.full((128,), -1.0))
    # Baris tengah adalah isi citra 255 -> (1.0 - 0.5) / 0.5 = +1.0
    assert torch.allclose(tensor[0, 64, :], torch.full((128,), 1.0))


@pytest.mark.parametrize("resize_strategy", ["tight_square_silhouette", "tight_square_crop", "letterbox_padding", "direct_resize"])
def test_train_transform_shape_dtype_and_finite(resize_strategy: str):
    """Memastikan transformasi latih dengan augmentasi menghasilkan tensor (C, H, W) float32 valid."""
    seed_everything(42)
    cfg = copy.deepcopy(BASE_CFG)
    cfg["preprocessing"]["resize_strategy"] = resize_strategy
    cfg["dataset"]["channels"] = 1
    norm_stats = {"mean": [0.15], "std": [0.25]}

    tf = build_train_transform(cfg, norm_stats=norm_stats)
    img = _make_dummy_nir_image()
    tensor = tf(img)

    h = int(cfg["preprocessing"]["input_height"])
    w = int(cfg["preprocessing"]["input_width"])

    assert isinstance(tensor, torch.Tensor)
    assert tensor.shape == (1, h, w)
    assert tensor.dtype == torch.float32
    assert torch.isfinite(tensor).all()

    expected_min = (0.0 - 0.15) / 0.25 - 1e-4
    expected_max = (1.0 - 0.15) / 0.25 + 1e-4
    assert float(tensor.min()) >= expected_min
    assert float(tensor.max()) <= expected_max


def test_leapgestrecog_dataset_and_dataloader(tmp_path):
    """Memastikan LeapGestRecogDataset & DataLoader mengembalikan batch tensor valid."""
    rows = []
    for idx in range(4):
        img_path = tmp_path / f"frame_00_01_000{idx + 1}.png"
        Image.fromarray(_make_dummy_nir_image(), mode="L").save(img_path)
        rows.append(
            {
                "filepath": str(img_path),
                "subject_id": "00",
                "class_name": "01_palm",
                "class_id": 0,
            }
        )

    csv_path = tmp_path / "mini_split.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    tf = build_eval_transform(BASE_CFG, norm_stats={"mean": [0.5], "std": [0.5]})
    ds = LeapGestRecogDataset(csv_path=csv_path, transform=tf, channels=1, root_dir=tmp_path)
    assert len(ds) == 4

    loader = DataLoader(ds, batch_size=2, shuffle=False)
    batch_x, batch_y = next(iter(loader))

    h = int(BASE_CFG["preprocessing"]["input_height"])
    w = int(BASE_CFG["preprocessing"]["input_width"])
    assert batch_x.shape == (2, 1, h, w)
    assert batch_x.dtype == torch.float32
    assert batch_y.shape == (2,)
    assert torch.equal(batch_y, torch.tensor([0, 0]))
