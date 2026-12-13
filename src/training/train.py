"""Skrip pelatihan BaselineGestureCNN pada PyTorch CUDA (RTX 4050) dengan Mixed Precision (AMP).

Melatih model pada data/splits/train.csv (subjek 00-06) dengan validasi pada
data/splits/val.csv (subjek 07), menyimpan bobot terbaik berdasarkan Val Macro F1
(dengan tie-break Val Loss lebih rendah) ke models/checkpoints/best_baseline_cnn.pt,
serta menghasilkan kurva training ke reports/figures/training_curves.png.

Penggunaan:
    python src/training/train.py --config configs/baseline_nir.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, precision_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import create_dataloaders  # noqa: E402
from src.data.transforms import load_norm_stats  # noqa: E402
from src.models.baseline_cnn import (  # noqa: E402
    build_baseline_cnn_from_config,
    count_parameters,
)
from src.utils.config import load_yaml_config, resolve_project_path  # noqa: E402
from src.utils.seed import seed_everything  # noqa: E402


def _train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_amp: bool,
) -> Tuple[float, float]:
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        batch_size = labels.size(0)
        running_loss += float(loss.item()) * batch_size
        preds = logits.argmax(dim=1)
        correct += int((preds == labels).sum().item())
        total += batch_size

    return running_loss / max(1, total), correct / max(1, total)


@torch.no_grad()
def _validate_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
) -> Dict[str, float]:
    model.eval()
    running_loss = 0.0
    total = 0
    all_preds: List[int] = []
    all_labels: List[int] = []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, labels)

        batch_size = labels.size(0)
        running_loss += float(loss.item()) * batch_size
        total += batch_size
        all_preds.extend(logits.argmax(dim=1).cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    val_loss = running_loss / max(1, total)
    val_acc = float(accuracy_score(all_labels, all_preds))
    val_macro_f1 = float(f1_score(all_labels, all_preds, average="macro", zero_division=0))
    val_macro_prec = float(precision_score(all_labels, all_preds, average="macro", zero_division=0))
    return {
        "val_loss": val_loss,
        "val_acc": val_acc,
        "val_macro_f1": val_macro_f1,
        "val_macro_precision": val_macro_prec,
    }


def _plot_training_curves(
    history: List[Dict[str, Any]],
    best_epoch: int,
    out_path: Path,
) -> None:
    epochs = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_loss = [h["val_loss"] for h in history]
    train_acc = [h["train_acc"] * 100.0 for h in history]
    val_acc = [h["val_acc"] * 100.0 for h in history]
    val_f1 = [h["val_macro_f1"] * 100.0 for h in history]

    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=150)

    ax1.plot(epochs, train_loss, marker="o", markersize=3.5, linewidth=1.8, label="Train Loss", color="#2563eb")
    ax1.plot(epochs, val_loss, marker="s", markersize=3.5, linewidth=1.8, label="Val Loss", color="#dc2626")
    ax1.axvline(best_epoch, color="#059669", linestyle="--", linewidth=1.2, label=f"Best Epoch ({best_epoch})")
    ax1.set_title("Kurva Loss Pelatihan vs Validasi", fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.legend()

    ax2.plot(epochs, train_acc, marker="o", markersize=3.5, linewidth=1.8, label="Train Accuracy (%)", color="#2563eb")
    ax2.plot(epochs, val_acc, marker="s", markersize=3.5, linewidth=1.8, label="Val Accuracy (%)", color="#dc2626")
    ax2.plot(epochs, val_f1, marker="^", markersize=3.5, linewidth=1.6, linestyle="-.", label="Val Macro F1 (%)", color="#7c3aed")
    ax2.axvline(best_epoch, color="#059669", linestyle="--", linewidth=1.2, label=f"Best Epoch ({best_epoch})")
    ax2.set_title("Kurva Accuracy & Macro F1 (Subjek Validasi 07)", fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Skor (%)")
    ax2.set_ylim(0, 102)
    ax2.legend()

    fig.suptitle("BaselineGestureCNN — Pelatihan Subject-Independent (LeapGestRecog)", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def train_model(cfg: Dict[str, Any]) -> Dict[str, Any]:
    seed = int(cfg.get("experiment", {}).get("seed", 42))
    seed_everything(seed)

    tr_cfg = cfg["training"]
    ds_cfg = cfg["dataset"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(tr_cfg.get("use_amp", True)) and device.type == "cuda"
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"

    print(f"[INFO] Device         : {device} ({device_name}) | AMP: {use_amp}")

    loaders = create_dataloaders(cfg)
    model = build_baseline_cnn_from_config(cfg).to(device)
    total_params, trainable_params = count_parameters(model)
    print(f"[INFO] Model          : {cfg.get('model', {}).get('name', 'BaselineGestureCNN')} | Params: {total_params:,}")
    print(f"[INFO] Train samples  : {len(loaders['train'].dataset)} | Val samples: {len(loaders['val'].dataset)}")

    epochs = int(tr_cfg.get("epochs", 30))
    lr = float(tr_cfg.get("lr", 1e-3))
    weight_decay = float(tr_cfg.get("weight_decay", 5e-4))
    label_smoothing = float(tr_cfg.get("label_smoothing", 0.05))
    patience = int(tr_cfg.get("early_stopping_patience", 8))
    scheduler_type = str(tr_cfg.get("scheduler", "cosine")).lower()

    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    if scheduler_type == "plateau":
        scheduler: Any = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=3, min_lr=1e-6
        )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    ckpt_path = resolve_project_path(tr_cfg.get("checkpoint_path", "models/checkpoints/best_baseline_cnn.pt"))
    history_path = resolve_project_path(tr_cfg.get("history_path", "reports/metrics/training_history.json"))
    curves_path = resolve_project_path(tr_cfg.get("curves_figure_path", "reports/figures/training_curves.png"))
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    mean, std = load_norm_stats(cfg, project_root=PROJECT_ROOT)
    norm_stats_dict = {"mean": list(mean), "std": list(std)}

    history: List[Dict[str, Any]] = []
    best_val_f1 = -1.0
    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_epoch = 0
    no_improve_count = 0

    t_start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        train_loss, train_acc = _train_one_epoch(
            model, loaders["train"], criterion, optimizer, scaler, device, use_amp
        )
        val_metrics = _validate_one_epoch(model, loaders["val"], criterion, device, use_amp)
        ep_sec = time.perf_counter() - ep_t0

        current_lr = optimizer.param_groups[0]["lr"]
        if scheduler_type == "plateau":
            scheduler.step(val_metrics["val_macro_f1"])
        else:
            scheduler.step()

        row = {
            "epoch": epoch,
            "lr": round(float(current_lr), 7),
            "train_loss": round(train_loss, 5),
            "train_acc": round(train_acc, 5),
            "val_loss": round(val_metrics["val_loss"], 5),
            "val_acc": round(val_metrics["val_acc"], 5),
            "val_macro_f1": round(val_metrics["val_macro_f1"], 5),
            "val_macro_precision": round(val_metrics["val_macro_precision"], 5),
            "epoch_time_sec": round(ep_sec, 2),
        }
        history.append(row)

        improved = (val_metrics["val_macro_f1"] > best_val_f1 + 1e-4) or (
            abs(val_metrics["val_macro_f1"] - best_val_f1) <= 1e-4
            and val_metrics["val_loss"] < best_val_loss
        )

        marker = ""
        if improved:
            best_val_f1 = val_metrics["val_macro_f1"]
            best_val_loss = val_metrics["val_loss"]
            best_val_acc = val_metrics["val_acc"]
            best_epoch = epoch
            no_improve_count = 0
            marker = " *BEST*"

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": cfg,
                    "norm_stats": norm_stats_dict,
                    "class_names": list(ds_cfg["class_names"]),
                    "best_epoch": best_epoch,
                    "best_val_macro_f1": round(best_val_f1, 5),
                    "best_val_acc": round(best_val_acc, 5),
                    "best_val_loss": round(best_val_loss, 5),
                    "total_params": total_params,
                    "trainable_params": trainable_params,
                    "device_name": device_name,
                },
                ckpt_path,
            )
        else:
            no_improve_count += 1

        print(
            f"Epoch {epoch:02d}/{epochs:02d} [{ep_sec:4.1f}s] | lr={current_lr:.2e} | "
            f"tr_loss={train_loss:.4f} tr_acc={train_acc*100:5.2f}% | "
            f"val_loss={val_metrics['val_loss']:.4f} val_acc={val_metrics['val_acc']*100:5.2f}% "
            f"val_f1={val_metrics['val_macro_f1']*100:5.2f}%{marker}"
        )

        if no_improve_count >= patience:
            print(f"[EARLY STOP] Tidak ada peningkatan Val Macro F1 selama {patience} epoch berturut-turut.")
            break

    total_duration = time.perf_counter() - t_start

    # Perbarui durasi total pada checkpoint terbaik
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ckpt["training_duration_sec"] = round(total_duration, 2)
    torch.save(ckpt, ckpt_path)

    summary = {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "device_name": device_name,
        "use_amp": use_amp,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "best_val_macro_f1": round(best_val_f1, 5),
        "best_val_acc": round(best_val_acc, 5),
        "best_val_loss": round(best_val_loss, 5),
        "training_duration_sec": round(total_duration, 2),
        "checkpoint_path": str(ckpt_path),
        "history": history,
    }

    history_path.parent.mkdir(parents=True, exist_ok=True)
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    _plot_training_curves(history, best_epoch=best_epoch, out_path=curves_path)
    print(f"\n[OK] Pelatihan selesai dalam {total_duration:.1f} detik.")
    print(f"[OK] Best checkpoint : {ckpt_path} (epoch {best_epoch}, val_f1={best_val_f1*100:.2f}%, val_acc={best_val_acc*100:.2f}%)")
    print(f"[OK] Kurva training  : {curves_path}")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pelatihan BaselineGestureCNN (PyTorch CUDA).")
    parser.add_argument("--config", type=Path, default=Path("configs/baseline_nir.yaml"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_yaml_config(args.config)
    train_model(cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
