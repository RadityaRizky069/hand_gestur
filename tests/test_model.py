"""Unit test singkat untuk verifikasi arsitektur BaselineGestureCNN (CPU & CUDA)."""

from __future__ import annotations

import pytest
import torch

from src.models.baseline_cnn import (
    BaselineGestureCNN,
    build_baseline_cnn_from_config,
    count_parameters,
)
from src.utils.config import PROJECT_ROOT, load_yaml_config


def test_baseline_cnn_forward_cpu():
    """Memastikan input (B, 1, 128, 128) menghasilkan output logits (B, 9) float32 pada CPU."""
    cfg = load_yaml_config(PROJECT_ROOT / "configs" / "baseline_nir.yaml")
    model = build_baseline_cnn_from_config(cfg)
    model.eval()

    x = torch.randn(4, 1, 128, 128, dtype=torch.float32)
    with torch.no_grad():
        logits = model(x)

    assert logits.shape == (4, 9)
    assert logits.dtype == torch.float32
    assert torch.isfinite(logits).all()

    total_params, trainable_params = count_parameters(model)
    assert total_params > 100_000
    assert total_params == trainable_params


def test_baseline_cnn_backward_step():
    """Memastikan gradien mengalir lancar pada satu langkah backward (9 kelas)."""
    model = BaselineGestureCNN(in_channels=1, num_classes=9)
    model.train()

    x = torch.randn(2, 1, 128, 128)
    y = torch.tensor([0, 8], dtype=torch.long)
    logits = model(x)
    loss = torch.nn.CrossEntropyLoss()(logits, y)
    loss.backward()

    has_grad = any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in model.parameters())
    assert has_grad


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU tidak tersedia")
def test_baseline_cnn_forward_cuda():
    """Memastikan BaselineGestureCNN berjalan mulus di GPU CUDA (RTX 4050) untuk 9 kelas."""
    device = torch.device("cuda")
    model = BaselineGestureCNN(in_channels=1, num_classes=9).to(device).eval()

    x = torch.randn(8, 1, 128, 128, device=device, dtype=torch.float32)
    with torch.no_grad(), torch.amp.autocast("cuda"):
        logits = model(x)

    assert logits.is_cuda
    assert logits.shape == (8, 9)
    assert torch.isfinite(logits).all()
