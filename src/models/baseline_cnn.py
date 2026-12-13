"""Arsitektur Model CNN untuk LeapGestRecog (PyTorch CUDA).

Mendukung beberapa keluarga arsitektur melalui `build_baseline_cnn_from_config(cfg)`:
1. `BaselineGestureCNN` (default): 4 blok Conv2d -> BatchNorm2d -> ReLU -> MaxPool2d
   (32 -> 64 -> 128 -> 256), AdaptiveAvgPool2d(1), Dropout, Linear(256, 10).
   Mendukung `extra_conv_per_block=True` untuk varian lebih dalam (8 lapisan konvolusi).
2. `MobileNetV3Small1Ch`: MobileNetV3-Small ringan yang diadaptasi ke input 1-channel
   grayscale (bobot conv pertama diinisialisasi dari rata-rata 3 kanal ImageNet bila
   tersedia) — sangat cepat untuk inferensi real-time dan kuat pada generalisasi lintas subjek.
3. `ResNet18_1Ch`: ResNet-18 diadaptasi ke input 1-channel grayscale (fallback eksperimen).
"""

from __future__ import annotations

from typing import Any, Dict, Sequence, Tuple

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """Satu blok ekstraksi fitur spasial: Conv2d -> BatchNorm2d -> ReLU -> MaxPool2d."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        extra_conv: bool = False,
    ) -> None:
        super().__init__()
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ]
        if extra_conv:
            layers.extend(
                [
                    nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                ]
            )
        layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class BaselineGestureCNN(nn.Module):
    """Baseline CNN kompak 4-blok untuk klasifikasi citra gesture tangan (B, C, 128, 128)."""

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 10,
        channels: Sequence[int] = (32, 64, 128, 256),
        dropout: float = 0.4,
        extra_conv_per_block: bool = False,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.num_classes = int(num_classes)
        self.channels = tuple(int(c) for c in channels)
        self.dropout_p = float(dropout)
        self.extra_conv_per_block = bool(extra_conv_per_block)

        blocks = []
        prev_c = self.in_channels
        for out_c in self.channels:
            blocks.append(ConvBlock(prev_c, out_c, extra_conv=self.extra_conv_per_block))
            prev_c = out_c

        self.features = nn.Sequential(*blocks)
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Dropout(p=self.dropout_p),
            nn.Linear(prev_c, self.num_classes),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.global_pool(x)
        logits = self.classifier(x)
        return logits


def _adapt_first_conv_in_channels(conv: nn.Conv2d, in_channels: int) -> nn.Conv2d:
    """Mengadaptasi Conv2d pertama (biasanya 3 kanal RGB) ke in_channels (mis. 1 kanal grayscale)."""
    if conv.in_channels == in_channels:
        return conv
    new_conv = nn.Conv2d(
        in_channels=in_channels,
        out_channels=conv.out_channels,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=(conv.bias is not None),
    )
    with torch.no_grad():
        if in_channels == 1:
            new_conv.weight.copy_(conv.weight.mean(dim=1, keepdim=True))
        else:
            avg_w = conv.weight.mean(dim=1, keepdim=True)
            new_conv.weight.copy_(avg_w.repeat(1, in_channels, 1, 1))
        if conv.bias is not None and new_conv.bias is not None:
            new_conv.bias.copy_(conv.bias)
    return new_conv


def build_mobilenetv3_small(
    in_channels: int = 1,
    num_classes: int = 10,
    dropout: float = 0.3,
    pretrained: bool = True,
) -> nn.Module:
    """Membangun MobileNetV3-Small yang diadaptasi ke 1-channel grayscale (128x128)."""
    from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

    weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    try:
        model = mobilenet_v3_small(weights=weights)
    except Exception:
        model = mobilenet_v3_small(weights=None)

    model.features[0][0] = _adapt_first_conv_in_channels(model.features[0][0], in_channels)
    in_features = model.classifier[3].in_features
    model.classifier[2] = nn.Dropout(p=float(dropout), inplace=True)
    model.classifier[3] = nn.Linear(in_features, num_classes)
    return model


def build_resnet18_1ch(
    in_channels: int = 1,
    num_classes: int = 10,
    dropout: float = 0.3,
    pretrained: bool = True,
) -> nn.Module:
    """Membangun ResNet-18 yang diadaptasi ke 1-channel grayscale."""
    from torchvision.models import ResNet18_Weights, resnet18

    weights = ResNet18_Weights.DEFAULT if pretrained else None
    try:
        model = resnet18(weights=weights)
    except Exception:
        model = resnet18(weights=None)

    model.conv1 = _adapt_first_conv_in_channels(model.conv1, in_channels)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=float(dropout)),
        nn.Linear(in_features, num_classes),
    )
    return model


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """Mengembalikan (total_params, trainable_params) dari model PyTorch."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return int(total), int(trainable)


def build_baseline_cnn_from_config(cfg: Dict[str, Any]) -> nn.Module:
    """Membangun arsitektur model dari kamus konfigurasi YAML (mendukung multi-arsitektur)."""
    ds_cfg = cfg.get("dataset", {})
    m_cfg = cfg.get("model", {})

    in_channels = int(ds_cfg.get("channels", 1))
    num_classes = int(ds_cfg.get("num_classes", 10))
    arch = str(m_cfg.get("name", "BaselineGestureCNN")).lower()
    dropout = float(m_cfg.get("dropout", 0.4))

    if arch in {"mobilenetv3_small", "mobilenetv3small1ch", "mobilenet_v3_small"}:
        return build_mobilenetv3_small(
            in_channels=in_channels,
            num_classes=num_classes,
            dropout=dropout,
            pretrained=bool(m_cfg.get("pretrained", True)),
        )

    if arch in {"resnet18", "resnet18_1ch"}:
        return build_resnet18_1ch(
            in_channels=in_channels,
            num_classes=num_classes,
            dropout=dropout,
            pretrained=bool(m_cfg.get("pretrained", True)),
        )

    return BaselineGestureCNN(
        in_channels=in_channels,
        num_classes=num_classes,
        channels=tuple(m_cfg.get("channels", [32, 64, 128, 256])),
        dropout=dropout,
        extra_conv_per_block=bool(m_cfg.get("extra_conv_per_block", False)),
    )
