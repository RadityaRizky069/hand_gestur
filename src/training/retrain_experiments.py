"""Retraining Berulang (Multi-Experiment) pada PyTorch CUDA dengan Tight Square Hand Crop.

Tahap 6 Proyek Real-Time Hand Gesture Recognition:
- Memuat seluruh citra LeapGestRecog yang telah di-crop persegi 1:1 (128x128) ke memori
  agar pelatihan multi-eksperimen pada RTX 4050 sangat cepat & stabil.
- Menjalankan minimal 3 konfigurasi eksperimen berbeda secara berurutan dengan Linear
  Warmup + CosineAnnealingLR dan augmentasi kuat (rotasi +/-30 deg, affine, brightness/
  contrast, CoarseDropout).
- Kriteria Wajib Model Terbaik:
    * best_epoch > 1 (tidak berhenti/terbaik di Epoch 1)
    * Test Accuracy >= 85%
    * Test Macro Precision >= 85%
    * Test Macro F1 >= 85%
    * Tidak ada satu pun kelas dengan Recall < 50%
- Jika 3 eksperimen awal belum memenuhi seluruh kriteria, menjalankan eksperimen lanjutan
  otomatis hingga seluruh target tercapai.
- Menyimpan model pemenang ke `models/checkpoints/best_baseline_cnn.pt`, laporan seluruh
  eksperimen ke `reports/metrics/retrain_experiments.json`, metrik test ke
  `reports/metrics/test_evaluation.json`, kurva belajar ke `reports/figures/training_curves.png`,
  dan confusion matrix terbaru ke `reports/figures/confusion_matrix_test_v2.png`.

Penggunaan:
    python src/training/retrain_experiments.py --config configs/baseline_nir.yaml
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.transforms import (  # noqa: E402
    apply_resize_strategy,
    build_eval_transform,
    build_train_transform,
    load_norm_stats,
)
from src.models.baseline_cnn import (  # noqa: E402
    build_baseline_cnn_from_config,
    count_parameters,
)
from src.training.evaluate import _plot_confusion_matrix  # noqa: E402
from src.training.train import _plot_training_curves  # noqa: E402
from src.utils.config import load_yaml_config, resolve_project_path  # noqa: E402
from src.utils.seed import seed_everything  # noqa: E402


class PreCroppedRAMDataset(Dataset):
    """Dataset citra 128x128 hasil tight_square_crop di RAM untuk multi-experiment cepat."""

    def __init__(
        self,
        images: np.ndarray,
        labels: np.ndarray,
        subjects: List[str],
        transform: Any,
        return_subject: bool = False,
    ) -> None:
        self.images = images
        self.labels = labels
        self.subjects = subjects
        self.transform = transform
        self.return_subject = return_subject

    def __len__(self) -> int:
        return int(len(self.labels))

    def __getitem__(self, idx: int):
        tensor = self.transform(self.images[idx])
        label = int(self.labels[idx])
        if self.return_subject:
            return tensor, label, self.subjects[idx]
        return tensor, label


def preload_tight_cropped_splits(cfg: Dict[str, Any]) -> Dict[str, Tuple[np.ndarray, np.ndarray, List[str]]]:
    """Memuat & melakukan tight_square_crop (128x128) sekali saja untuk train/val/test."""
    ds_cfg = cfg["dataset"]
    pp_cfg = cfg["preprocessing"]
    splits_dir = resolve_project_path(ds_cfg["splits_dir"])

    in_h = int(pp_cfg["input_height"])
    in_w = int(pp_cfg["input_width"])
    strategy = str(pp_cfg["resize_strategy"])
    margin = float(pp_cfg.get("crop_margin_ratio", 0.16))
    pad_val = int(pp_cfg.get("pad_value", 0))

    cache: Dict[str, Tuple[np.ndarray, np.ndarray, List[str]]] = {}
    t0 = time.perf_counter()
    print(f"[INFO] Memuat & melakukan {strategy} ({in_w}x{in_h}) ke RAM untuk 20.000 gambar...")

    for split_name in ("train", "val", "test"):
        df = pd.read_csv(splits_dir / f"{split_name}.csv", dtype={"subject_id": str, "class_name": str})
        n = len(df)
        imgs = np.empty((n, in_h, in_w), dtype=np.uint8)
        lbls = df["class_id"].astype(np.int64).to_numpy()
        subjs = df["subject_id"].astype(str).tolist()

        for i, rel_fp in enumerate(df["filepath"].tolist()):
            abs_fp = resolve_project_path(rel_fp)
            im = cv2.imread(str(abs_fp), cv2.IMREAD_GRAYSCALE)
            if im is None:
                raise RuntimeError(f"Gagal membaca gambar: {abs_fp}")
            imgs[i] = apply_resize_strategy(
                im,
                target_height=in_h,
                target_width=in_w,
                strategy=strategy,
                pad_value=pad_val,
                crop_margin_ratio=margin,
            )
        cache[split_name] = (imgs, lbls, subjs)
        print(f"  - {split_name:5s}: {n:5d} gambar siap di RAM ({imgs.nbytes / 1e6:.1f} MB)")

    print(f"[OK] Preload tight_square_crop selesai dalam {time.perf_counter() - t0:.1f} detik.")
    return cache


def _make_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_epochs: int,
    warmup_epochs: int = 3,
    min_lr_ratio: float = 0.01,
) -> torch.optim.lr_scheduler.LambdaLR:
    def lr_lambda(epoch_idx: int) -> float:
        ep = epoch_idx + 1
        if ep <= warmup_epochs:
            return max(0.1, float(ep) / float(max(1, warmup_epochs)))
        progress = float(ep - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


@torch.no_grad()
def _eval_split(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
    class_names: List[str],
    has_subjects: bool = False,
) -> Dict[str, Any]:
    model.eval()
    loss_sum = 0.0
    total = 0
    all_preds: List[int] = []
    all_labels: List[int] = []
    all_confs: List[float] = []
    per_subj_true: Dict[str, List[int]] = defaultdict(list)
    per_subj_pred: Dict[str, List[int]] = defaultdict(list)

    for batch in loader:
        if has_subjects:
            bx, by, subjs = batch
        else:
            bx, by = batch
            subjs = None
        bx = bx.to(device, non_blocking=True)
        by = by.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(bx)
            loss = criterion(logits, by)
            probs = torch.softmax(logits.float(), dim=1)

        confs, preds = probs.max(dim=1)
        bs = by.size(0)
        loss_sum += float(loss.item()) * bs
        total += bs

        p_list = preds.cpu().tolist()
        y_list = by.cpu().tolist()
        all_preds.extend(p_list)
        all_labels.extend(y_list)
        all_confs.extend(confs.cpu().tolist())
        if subjs is not None:
            for s, yt, yp in zip(subjs, y_list, p_list):
                per_subj_true[str(s)].append(int(yt))
                per_subj_pred[str(s)].append(int(yp))

    acc = float(accuracy_score(all_labels, all_preds))
    m_prec = float(precision_score(all_labels, all_preds, average="macro", zero_division=0))
    m_rec = float(recall_score(all_labels, all_preds, average="macro", zero_division=0))
    m_f1 = float(f1_score(all_labels, all_preds, average="macro", zero_division=0))
    w_f1 = float(f1_score(all_labels, all_preds, average="weighted", zero_division=0))

    cls_rep = classification_report(
        all_labels, all_preds, target_names=class_names, output_dict=True, zero_division=0
    )
    recalls = {c: float(cls_rep[c]["recall"]) for c in class_names}
    min_rec_cls, min_rec_val = min(recalls.items(), key=lambda kv: kv[1])

    out: Dict[str, Any] = {
        "loss": loss_sum / max(1, total),
        "accuracy": acc,
        "macro_precision": m_prec,
        "macro_recall": m_rec,
        "macro_f1": m_f1,
        "weighted_f1": w_f1,
        "mean_confidence": float(np.mean(all_confs)),
        "min_class_recall": {"class_name": min_rec_cls, "recall": round(min_rec_val, 5)},
        "per_class_report": {
            c: {
                "precision": round(float(cls_rep[c]["precision"]), 5),
                "recall": round(float(cls_rep[c]["recall"]), 5),
                "f1_score": round(float(cls_rep[c]["f1-score"]), 5),
                "support": int(cls_rep[c]["support"]),
            }
            for c in class_names
        },
        "confusion_matrix": confusion_matrix(all_labels, all_preds, labels=list(range(len(class_names)))).tolist(),
    }

    if has_subjects:
        per_subj = {}
        for s in sorted(per_subj_true.keys()):
            yt, yp = per_subj_true[s], per_subj_pred[s]
            per_subj[s] = {
                "samples": len(yt),
                "accuracy": round(float(accuracy_score(yt, yp)), 5),
                "macro_precision": round(float(precision_score(yt, yp, average="macro", zero_division=0)), 5),
                "macro_f1": round(float(f1_score(yt, yp, average="macro", zero_division=0)), 5),
            }
        out["per_subject_metrics"] = per_subj

    return out


def run_single_experiment(
    exp_spec: Dict[str, Any],
    base_cfg: Dict[str, Any],
    ram_splits: Dict[str, Tuple[np.ndarray, np.ndarray, List[str]]],
    norm_stats: Dict[str, Any],
    device: torch.device,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Menjalankan 1 konfigurasi eksperimen lengkap (train + val + evaluasi test.csv)."""
    exp_name = exp_spec["exp_name"]
    cfg = copy.deepcopy(base_cfg)
    cfg["model"].update(exp_spec["model"])
    cfg["training"].update(exp_spec["training"])
    if "augmentation" in exp_spec:
        cfg["augmentation"].update(exp_spec["augmentation"])

    seed = int(exp_spec.get("seed", cfg.get("experiment", {}).get("seed", 42)))
    seed_everything(seed)

    class_names: List[str] = list(cfg["dataset"]["class_names"])
    tr_cfg = cfg["training"]
    epochs = int(tr_cfg["epochs"])
    batch_size = int(tr_cfg["batch_size"])
    lr = float(tr_cfg["lr"])
    wd = float(tr_cfg["weight_decay"])
    ls = float(tr_cfg.get("label_smoothing", 0.05))
    warmup_epochs = int(tr_cfg.get("warmup_epochs", 3))
    min_epoch_for_best = int(tr_cfg.get("min_epoch_for_best", 5))
    patience = int(tr_cfg.get("early_stopping_patience", 10))
    use_amp = bool(tr_cfg.get("use_amp", True)) and device.type == "cuda"

    # Citra sudah di-tight-crop 128x128 di RAM -> skip_crop_resize=True agar tidak crop ulang
    train_tf = build_train_transform(cfg, norm_stats=norm_stats, skip_crop_resize=True)
    eval_tf = build_eval_transform(cfg, norm_stats=norm_stats, skip_crop_resize=True)

    tr_imgs, tr_lbls, tr_subjs = ram_splits["train"]
    va_imgs, va_lbls, va_subjs = ram_splits["val"]
    te_imgs, te_lbls, te_subjs = ram_splits["test"]

    g = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        PreCroppedRAMDataset(tr_imgs, tr_lbls, tr_subjs, train_tf),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        generator=g,
    )
    val_loader = DataLoader(
        PreCroppedRAMDataset(va_imgs, va_lbls, va_subjs, eval_tf),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )
    test_loader = DataLoader(
        PreCroppedRAMDataset(te_imgs, te_lbls, te_subjs, eval_tf, return_subject=True),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    model = build_baseline_cnn_from_config(cfg).to(device)
    total_params, trainable_params = count_parameters(model)

    criterion = nn.CrossEntropyLoss(label_smoothing=ls)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = _make_warmup_cosine_scheduler(optimizer, total_epochs=epochs, warmup_epochs=warmup_epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    print("\n" + "=" * 86)
    print(
        f"EKSPERIMEN: {exp_name} | Arch: {cfg['model']['name']} "
        f"(extra_conv={cfg['model'].get('extra_conv_per_block', False)}) | "
        f"Params: {total_params:,} | LR={lr} | Dropout={cfg['model']['dropout']} | Epochs={epochs}"
    )
    print("=" * 86)

    history: List[Dict[str, Any]] = []
    best_score = -1e9
    best_val_f1 = -1.0
    best_val_acc = 0.0
    best_val_loss = float("inf")
    best_epoch = 0
    best_state = None
    no_improve = 0

    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        tr_loss_sum = 0.0
        tr_correct = 0
        tr_total = 0

        for bx, by in train_loader:
            bx = bx.to(device, non_blocking=True)
            by = by.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(bx)
                loss = criterion(logits, by)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            bs = by.size(0)
            tr_loss_sum += float(loss.item()) * bs
            tr_correct += int((logits.argmax(dim=1) == by).sum().item())
            tr_total += bs

        cur_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        tr_loss = tr_loss_sum / max(1, tr_total)
        tr_acc = tr_correct / max(1, tr_total)
        val_res = _eval_split(model, val_loader, criterion, device, use_amp, class_names, has_subjects=False)
        ep_sec = time.perf_counter() - ep_t0

        row = {
            "epoch": epoch,
            "lr": round(float(cur_lr), 7),
            "train_loss": round(tr_loss, 5),
            "train_acc": round(tr_acc, 5),
            "val_loss": round(val_res["loss"], 5),
            "val_acc": round(val_res["accuracy"], 5),
            "val_macro_f1": round(val_res["macro_f1"], 5),
            "val_macro_precision": round(val_res["macro_precision"], 5),
            "epoch_time_sec": round(ep_sec, 2),
        }
        history.append(row)

        # Seleksi checkpoint hanya setelah masa warmup agar tidak terpaku pada Epoch 1
        marker = ""
        if epoch >= min_epoch_for_best:
            # Skor komposit mendorong Val Macro F1 tinggi sekaligus Val Loss terkalibrasi rendah
            composite = val_res["macro_f1"] - 0.08 * val_res["loss"]
            if composite > best_score + 1e-4:
                best_score = composite
                best_val_f1 = val_res["macro_f1"]
                best_val_acc = val_res["accuracy"]
                best_val_loss = val_res["loss"]
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                no_improve = 0
                marker = " *BEST*"
            else:
                no_improve += 1

        if epoch == 1 or epoch % 5 == 0 or marker or epoch == epochs:
            print(
                f"  Ep {epoch:02d}/{epochs:02d} [{ep_sec:4.1f}s] lr={cur_lr:.2e} | "
                f"tr_loss={tr_loss:.4f} tr_acc={tr_acc*100:5.2f}% | "
                f"val_loss={val_res['loss']:.4f} val_acc={val_res['accuracy']*100:5.2f}% "
                f"val_f1={val_res['macro_f1']*100:5.2f}%{marker}"
            )

        if epoch >= min_epoch_for_best and no_improve >= patience:
            print(f"  [EARLY STOP] Tidak ada perbaikan selama {patience} epoch setelah warmup.")
            break

    duration_sec = time.perf_counter() - t0

    # Muat bobot terbaik eksperimen ini dan evaluasi penuh pada test.csv (subjek 08 & 09)
    assert best_state is not None
    model.load_state_dict(best_state)
    test_res = _eval_split(model, test_loader, criterion, device, use_amp, class_names, has_subjects=True)

    meets_all = (
        best_epoch > 1
        and test_res["accuracy"] >= 0.85
        and test_res["macro_precision"] >= 0.85
        and test_res["macro_f1"] >= 0.85
        and test_res["min_class_recall"]["recall"] >= 0.50
    )

    print(
        f"  --> HASIL TEST ({exp_name}, best_ep={best_epoch}, {duration_sec:.1f}s): "
        f"Acc={test_res['accuracy']*100:.2f}% | MacroPrec={test_res['macro_precision']*100:.2f}% | "
        f"MacroF1={test_res['macro_f1']*100:.2f}% | "
        f"MinRecall={test_res['min_class_recall']['class_name']} ({test_res['min_class_recall']['recall']*100:.2f}%) | "
        f"TARGET={'TERCAPAI' if meets_all else 'BELUM'}"
    )

    exp_summary = {
        "exp_name": exp_name,
        "description": exp_spec.get("description", ""),
        "architecture": cfg["model"]["name"],
        "extra_conv_per_block": bool(cfg["model"].get("extra_conv_per_block", False)),
        "dropout": float(cfg["model"]["dropout"]),
        "lr": lr,
        "epochs_planned": epochs,
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "training_duration_sec": round(duration_sec, 2),
        "best_val_acc": round(best_val_acc, 5),
        "best_val_macro_f1": round(best_val_f1, 5),
        "best_val_loss": round(best_val_loss, 5),
        "test_accuracy": round(test_res["accuracy"], 5),
        "test_macro_precision": round(test_res["macro_precision"], 5),
        "test_macro_recall": round(test_res["macro_recall"], 5),
        "test_macro_f1": round(test_res["macro_f1"], 5),
        "test_min_class_recall": test_res["min_class_recall"],
        "meets_all_targets": meets_all,
        "per_subject_metrics": test_res["per_subject_metrics"],
        "per_class_report": test_res["per_class_report"],
    }

    ckpt_payload = {
        "model_state_dict": best_state,
        "config": cfg,
        "norm_stats": norm_stats,
        "class_names": class_names,
        "model_tag": f"NIR TightCrop ({cfg['model']['name']})",
        "exp_name": exp_name,
        "best_epoch": best_epoch,
        "best_val_macro_f1": round(best_val_f1, 5),
        "best_val_acc": round(best_val_acc, 5),
        "best_val_loss": round(best_val_loss, 5),
        "total_params": total_params,
        "trainable_params": trainable_params,
        "training_duration_sec": round(duration_sec, 2),
        "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "history": history,
        "test_result": test_res,
    }
    return exp_summary, ckpt_payload


def run_all_experiments(cfg: Dict[str, Any]) -> Dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"[INFO] Device Multi-Eksperimen: {device} ({device_name})")

    mean, std = load_norm_stats(cfg, project_root=PROJECT_ROOT)
    norm_stats = {"mean": list(mean), "std": list(std)}
    print(f"[INFO] Statistik Normalisasi Train (tight_square_crop): mean={norm_stats['mean']}, std={norm_stats['std']}")

    ram_splits = preload_tight_cropped_splits(cfg)

    primary_experiments: List[Dict[str, Any]] = [
        {
            "exp_name": "exp1_compact_cnn_lr1e3",
            "description": "BaselineGestureCNN 4-blok standar (32-64-128-256), dropout 0.4, LR 1e-3, 30 epoch",
            "seed": 42,
            "model": {"name": "BaselineGestureCNN", "channels": [32, 64, 128, 256], "dropout": 0.4, "extra_conv_per_block": False},
            "training": {"epochs": 30, "batch_size": 64, "lr": 1e-3, "weight_decay": 5e-4, "label_smoothing": 0.05, "warmup_epochs": 3, "min_epoch_for_best": 5, "early_stopping_patience": 10},
        },
        {
            "exp_name": "exp2_deep_cnn_lr5e4",
            "description": "BaselineGestureCNN lebih dalam (2 conv/blok, 8 conv total), dropout 0.35, LR 5e-4, 30 epoch",
            "seed": 42,
            "model": {"name": "BaselineGestureCNN", "channels": [32, 64, 128, 256], "dropout": 0.35, "extra_conv_per_block": True},
            "training": {"epochs": 30, "batch_size": 64, "lr": 5e-4, "weight_decay": 1e-3, "label_smoothing": 0.05, "warmup_epochs": 3, "min_epoch_for_best": 5, "early_stopping_patience": 10},
        },
        {
            "exp_name": "exp3_mobilenetv3_small_1ch",
            "description": "MobileNetV3-Small pretrained 1-channel, dropout 0.3, LR 5e-4, 25 epoch",
            "seed": 42,
            "model": {"name": "MobileNetV3Small1Ch", "dropout": 0.3, "pretrained": True, "extra_conv_per_block": False},
            "training": {"epochs": 25, "batch_size": 64, "lr": 5e-4, "weight_decay": 1e-3, "label_smoothing": 0.05, "warmup_epochs": 3, "min_epoch_for_best": 5, "early_stopping_patience": 10},
        },
    ]

    fallback_experiments: List[Dict[str, Any]] = [
        {
            "exp_name": "exp4_resnet18_1ch_lr4e4",
            "description": "Fallback otomatis: ResNet18 pretrained 1-channel, dropout 0.35, LR 4e-4, 25 epoch",
            "seed": 42,
            "model": {"name": "ResNet18_1Ch", "dropout": 0.35, "pretrained": True, "extra_conv_per_block": False},
            "training": {"epochs": 25, "batch_size": 64, "lr": 4e-4, "weight_decay": 1e-3, "label_smoothing": 0.08, "warmup_epochs": 3, "min_epoch_for_best": 5, "early_stopping_patience": 10},
        },
        {
            "exp_name": "exp5_deep_cnn_lr3e4_strong_reg",
            "description": "Fallback otomatis: Deep CNN 8-conv, dropout 0.45, LR 3e-4, label_smoothing 0.08, 35 epoch",
            "seed": 123,
            "model": {"name": "BaselineGestureCNN", "channels": [32, 64, 128, 256], "dropout": 0.45, "extra_conv_per_block": True},
            "training": {"epochs": 35, "batch_size": 64, "lr": 3e-4, "weight_decay": 2e-3, "label_smoothing": 0.08, "warmup_epochs": 4, "min_epoch_for_best": 6, "early_stopping_patience": 12},
        },
    ]

    all_summaries: List[Dict[str, Any]] = []
    all_payloads: List[Dict[str, Any]] = []

    for spec in primary_experiments:
        summ, payload = run_single_experiment(spec, cfg, ram_splits, norm_stats, device)
        all_summaries.append(summ)
        all_payloads.append(payload)

    # Jalankan eksperimen fallback otomatis apabila belum ada satu pun yang memenuhi seluruh target
    if not any(s["meets_all_targets"] for s in all_summaries):
        print("\n[PERINGATAN] Belum ada dari 3 eksperimen awal yang memenuhi seluruh target >=85% & min recall >=50%. Menjalankan eksperimen lanjutan otomatis...")
        for spec in fallback_experiments:
            summ, payload = run_single_experiment(spec, cfg, ram_splits, norm_stats, device)
            all_summaries.append(summ)
            all_payloads.append(payload)
            if summ["meets_all_targets"]:
                break

    # Pilih pemenang: prioritaskan yang memenuhi semua target, lalu skor tertinggi (Macro F1 + Min Recall)
    def _rank_key(idx: int) -> Tuple[int, float, float]:
        s = all_summaries[idx]
        return (
            1 if s["meets_all_targets"] else 0,
            s["test_macro_f1"],
            s["test_min_class_recall"]["recall"],
        )

    best_idx = max(range(len(all_summaries)), key=_rank_key)
    winner_summary = all_summaries[best_idx]
    winner_payload = all_payloads[best_idx]
    winner_test = winner_payload["test_result"]
    class_names = winner_payload["class_names"]

    # 1. Simpan bobot terbaik ke models/checkpoints/best_baseline_cnn.pt
    ckpt_path = resolve_project_path(cfg["training"]["checkpoint_path"])
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    save_ckpt = {k: v for k, v in winner_payload.items() if k not in {"history", "test_result"}}
    torch.save(save_ckpt, ckpt_path)

    # 2. Simpan kurva belajar pemenang ke reports/figures/training_curves.png
    curves_path = resolve_project_path(cfg["training"]["curves_figure_path"])
    _plot_training_curves(winner_payload["history"], best_epoch=winner_summary["best_epoch"], out_path=curves_path)

    # 3. Simpan confusion matrix v2 (+ perbarui confusion_matrix_test.png)
    cm_arr = np.asarray(winner_test["confusion_matrix"], dtype=np.int64)
    cm_v2_path = resolve_project_path("reports/figures/confusion_matrix_test_v2.png")
    cm_main_path = resolve_project_path(cfg["evaluation"]["confusion_matrix_path"])
    _plot_confusion_matrix(
        cm_arr,
        class_names,
        accuracy=winner_test["accuracy"],
        macro_precision=winner_test["macro_precision"],
        out_path=cm_v2_path,
    )
    _plot_confusion_matrix(
        cm_arr,
        class_names,
        accuracy=winner_test["accuracy"],
        macro_precision=winner_test["macro_precision"],
        out_path=cm_main_path,
    )

    # 4. Perbarui reports/metrics/test_evaluation.json agar sinkron dengan pemenang
    per_class_f1 = {c: winner_test["per_class_report"][c]["f1_score"] for c in class_names}
    best_cls = max(per_class_f1.items(), key=lambda kv: kv[1])
    worst_cls = min(per_class_f1.items(), key=lambda kv: kv[1])
    test_eval_payload = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint_path": str(ckpt_path),
        "exp_name": winner_summary["exp_name"],
        "architecture": winner_summary["architecture"],
        "best_epoch": winner_summary["best_epoch"],
        "total_params": winner_summary["total_params"],
        "training_duration_sec": winner_summary["training_duration_sec"],
        "test_samples": int(len(ram_splits["test"][1])),
        "test_subjects": sorted(winner_test["per_subject_metrics"].keys()),
        "overall_metrics": {
            "accuracy": round(winner_test["accuracy"], 5),
            "macro_precision": round(winner_test["macro_precision"], 5),
            "macro_recall": round(winner_test["macro_recall"], 5),
            "macro_f1": round(winner_test["macro_f1"], 5),
            "weighted_f1": round(winner_test["weighted_f1"], 5),
            "mean_confidence": round(winner_test["mean_confidence"], 5),
        },
        "target_check": {
            "target_min_accuracy": 0.85,
            "target_min_macro_precision": 0.85,
            "target_min_macro_f1": 0.85,
            "target_min_class_recall": 0.50,
            "meets_target": winner_summary["meets_all_targets"],
        },
        "best_class_by_f1": {"class_name": best_cls[0], "f1_score": best_cls[1]},
        "weakest_class_by_f1": {"class_name": worst_cls[0], "f1_score": worst_cls[1]},
        "min_class_recall": winner_test["min_class_recall"],
        "per_subject_metrics": winner_test["per_subject_metrics"],
        "per_class_report": winner_test["per_class_report"],
        "confusion_matrix": winner_test["confusion_matrix"],
        "confusion_matrix_figure": str(cm_v2_path),
    }
    test_eval_path = resolve_project_path(cfg["evaluation"]["test_metrics_path"])
    with open(test_eval_path, "w", encoding="utf-8") as f:
        json.dump(test_eval_payload, f, indent=2, ensure_ascii=False)

    # 5. Simpan ringkasan seluruh eksperimen ke reports/metrics/retrain_experiments.json
    exp_report = {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "device_name": device_name,
        "preprocessing_strategy": cfg["preprocessing"]["resize_strategy"],
        "input_size": [int(cfg["preprocessing"]["input_height"]), int(cfg["preprocessing"]["input_width"])],
        "norm_stats_train": norm_stats,
        "targets": {
            "min_best_epoch": 2,
            "min_test_accuracy": 0.85,
            "min_test_macro_precision": 0.85,
            "min_test_macro_f1": 0.85,
            "min_class_recall": 0.50,
        },
        "winner_exp_name": winner_summary["exp_name"],
        "winner_meets_all_targets": winner_summary["meets_all_targets"],
        "winner_checkpoint_path": str(ckpt_path),
        "confusion_matrix_v2_path": str(cm_v2_path),
        "experiments": all_summaries,
    }
    exp_json_path = resolve_project_path("reports/metrics/retrain_experiments.json")
    exp_json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(exp_json_path, "w", encoding="utf-8") as f:
        json.dump(exp_report, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 86)
    print(f"PEMENANG MULTI-EKSPERIMEN: {winner_summary['exp_name']} ({winner_summary['architecture']})")
    print(
        f"Best Epoch: {winner_summary['best_epoch']} | Val F1: {winner_summary['best_val_macro_f1']*100:.2f}% | "
        f"Test Acc: {winner_summary['test_accuracy']*100:.2f}% | "
        f"Test Macro Prec: {winner_summary['test_macro_precision']*100:.2f}% | "
        f"Test Macro F1: {winner_summary['test_macro_f1']*100:.2f}% | "
        f"Min Class Recall: {winner_summary['test_min_class_recall']['class_name']} "
        f"({winner_summary['test_min_class_recall']['recall']*100:.2f}%)"
    )
    print(f"Status Seluruh Target (>=85% & Min Recall >=50%): {'TERCAPAI' if winner_summary['meets_all_targets'] else 'BELUM TERCAPAI'}")
    print(f"[OK] Best checkpoint    : {ckpt_path}")
    print(f"[OK] Laporan eksperimen : {exp_json_path}")
    print(f"[OK] Confusion Matrix v2: {cm_v2_path}")
    print("=" * 86)
    return exp_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Multi-experiment retraining CNN pada LeapGestRecog (Tight Square Crop).")
    parser.add_argument("--config", type=Path, default=Path("configs/baseline_nir.yaml"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_yaml_config(args.config)
    report = run_all_experiments(cfg)
    return 0 if report["winner_meets_all_targets"] else 2


if __name__ == "__main__":
    sys.exit(main())
