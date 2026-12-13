"""Pelatihan Model 100% Murni Dataset Kaggle (Pure Kaggle Zero-Shot Silhouette CNN).

Tahap 8 Proyek Real-Time Hand Gesture Recognition (PyTorch CUDA RTX 4050):
- Menggunakan 100% HANYA dataset Kaggle LeapGestRecog (`data/splits/train.csv`,
  `val.csv`, `test.csv`) — SAMA SEKALI TIDAK menggunakan data rekaman/kalibrasi webcam.
- Mengubah seluruh citra Kaggle menjadi Unified Finger-Preserving Silhouette (128x128)
  melalui `tight_square_silhouette` (Otsu + closing 3x3 + Gaussian blur 3x3).
- Menerapkan Domain Randomization khusus untuk zero-shot webcam:
  * Random morphological dilation/erosion 3x3 (p=0.60)
  * Rotasi +/-30 deg, Affine (skala 0.78-1.18, shift +/-10%, shear +/-10 deg)
  * Perspective ringan (p=0.50), CoarseDropout ringan (p=0.25)
- Melatih arsitektur terbaik Tahap 6 (`BaselineGestureCNN` Deep 8-conv) di RTX 4050 CUDA.
- Menyimpan bobot terbaik ke `models/checkpoints/best_kaggle_zeroshot.pt`, metrik
  evaluasi ke `reports/metrics/kaggle_zeroshot_evaluation.json`, confusion matrix ke
  `reports/figures/confusion_matrix_kaggle_zeroshot.png`, dan kurva belajar ke
  `reports/figures/training_curves_kaggle_zeroshot.png`.

Penggunaan:
    python src/training/train_kaggle_zeroshot.py --config configs/baseline_nir.yaml
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.transforms import (  # noqa: E402
    build_eval_transform,
    build_train_transform,
    tight_square_silhouette,
)
from src.models.baseline_cnn import (  # noqa: E402
    build_baseline_cnn_from_config,
    count_parameters,
)
from src.training.evaluate import _plot_confusion_matrix  # noqa: E402
from src.training.retrain_experiments import (  # noqa: E402
    PreCroppedRAMDataset,
    _eval_split,
    _make_warmup_cosine_scheduler,
)
from src.training.train import _plot_training_curves  # noqa: E402
from src.utils.config import load_yaml_config, resolve_project_path  # noqa: E402
from src.utils.labels import get_class_to_idx, get_idx_to_class, validate_class_names  # noqa: E402
from src.utils.seed import seed_everything  # noqa: E402


def _calibrate_confidence_threshold_on_val(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    use_amp: bool,
) -> Dict[str, Any]:
    """Mengkalibrasi confidence threshold secara objektif HANYA pada validation set (val.csv).

    Memilih threshold tertinggi pada grid [0.50..0.90] yang memaksimalkan selektivitas
    (mengurangi false positive saat ragu) sambil menjaga cakupan (coverage) >= 95%
    dan akurasi pada sampel terterima >= 99%.
    """
    model.eval()
    confs_list: List[float] = []
    correct_list: List[bool] = []
    with torch.no_grad():
        for bx, by in val_loader:
            bx = bx.to(device, non_blocking=True)
            by = by.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(bx)
                probs = torch.softmax(logits, dim=1)
            max_p, preds = probs.max(dim=1)
            confs_list.extend(max_p.cpu().tolist())
            correct_list.extend((preds == by).cpu().tolist())

    confs = np.asarray(confs_list, dtype=np.float64)
    correct = np.asarray(correct_list, dtype=bool)
    wrong_confs = confs[~correct]
    right_confs = confs[correct]

    sweep = []
    best_th = 0.65
    for th in np.round(np.arange(0.50, 0.91, 0.05), 2):
        accepted = confs >= th
        cov = float(accepted.mean())
        acc_acc = float(correct[accepted].mean()) if accepted.any() else 0.0
        rej_err = float((~correct[~accepted]).mean()) if (~accepted).any() else 0.0
        sweep.append(
            {
                "threshold": float(th),
                "coverage": round(cov, 5),
                "accepted_accuracy": round(acc_acc, 5),
                "rejected_error_rate": round(rej_err, 5),
            }
        )
        if cov >= 0.95 and acc_acc >= 0.985:
            best_th = float(th)

    # Clamp agar tidak terlalu tinggi untuk domain shift webcam real-time
    calibrated_th = float(np.clip(best_th, 0.60, 0.80))
    return {
        "calibrated_threshold": round(calibrated_th, 2),
        "val_samples": int(len(confs)),
        "val_mean_conf_correct": round(float(right_confs.mean()) if right_confs.size else 0.0, 5),
        "val_p05_conf_correct": round(float(np.percentile(right_confs, 5)) if right_confs.size else 0.0, 5),
        "val_mean_conf_wrong": round(float(wrong_confs.mean()) if wrong_confs.size else 0.0, 5),
        "sweep": sweep,
    }


def _save_misclassified_gallery(
    model: nn.Module,
    test_imgs: np.ndarray,
    test_lbls: np.ndarray,
    test_subjs: List[str],
    eval_tf: Any,
    class_names: List[str],
    device: torch.device,
    use_amp: bool,
    out_path: Path,
    max_samples: int = 24,
) -> Dict[str, Any]:
    """Menyimpan galeri visual sampel salah prediksi pada test set untuk analisis kesalahan."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    model.eval()
    mistakes: List[Dict[str, Any]] = []
    with torch.no_grad():
        for i in range(len(test_lbls)):
            x = eval_tf(test_imgs[i]).unsqueeze(0).to(device)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                probs = torch.softmax(model(x), dim=1)[0]
            conf, pred_id = probs.max(dim=0)
            pred_i = int(pred_id.item())
            true_i = int(test_lbls[i])
            if pred_i != true_i:
                mistakes.append(
                    {
                        "index": i,
                        "subject_id": test_subjs[i],
                        "true_class": class_names[true_i],
                        "pred_class": class_names[pred_i],
                        "confidence": round(float(conf.item()), 4),
                    }
                )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not mistakes:
        fig, ax = plt.subplots(figsize=(8, 2.5), dpi=140)
        ax.text(0.5, 0.5, "0 kesalahan prediksi pada test set!", ha="center", va="center", fontsize=13, fontweight="bold")
        ax.axis("off")
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
        return {"total_misclassified": 0, "top_confusions": [], "sample_mistakes": []}

    # Urutkan dari confidence tertinggi (kesalahan paling percaya diri)
    mistakes_sorted = sorted(mistakes, key=lambda m: m["confidence"], reverse=True)
    shown = mistakes_sorted[:max_samples]
    cols = min(6, len(shown))
    rows = int(np.ceil(len(shown) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.4, rows * 2.6), dpi=140)
    axes_flat = np.atleast_1d(axes).ravel()
    for ax in axes_flat:
        ax.axis("off")

    for ax, item in zip(axes_flat, shown):
        ax.imshow(test_imgs[item["index"]], cmap="gray", vmin=0, vmax=255)
        ax.set_title(
            f"T:{item['true_class']}\nP:{item['pred_class']} ({item['confidence']*100:.0f}%)\nSubj:{item['subject_id']}",
            fontsize=7.5,
            color="#b91c1c",
        )
    fig.suptitle(
        f"Galeri Sampel Salah Prediksi — 9 Kelas (Total: {len(mistakes)} dari {len(test_lbls)} sampel uji)",
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

    from collections import Counter

    pair_counts = Counter((m["true_class"], m["pred_class"]) for m in mistakes)
    top_conf = [
        {"true_class": k[0], "pred_class": k[1], "count": int(v)}
        for k, v in pair_counts.most_common(10)
    ]
    return {
        "total_misclassified": len(mistakes),
        "top_confusions": top_conf,
        "sample_mistakes": shown[:12],
    }


def preload_kaggle_silhouettes(
    cfg: Dict[str, Any],
) -> Tuple[Dict[str, Tuple[np.ndarray, np.ndarray, List[str]]], Dict[str, Any]]:
    """Memuat seluruh 20.000 citra Kaggle sebagai siluet 128x128 & menghitung norm stats HANYA dari train."""
    ds_cfg = cfg["dataset"]
    pp_cfg = cfg["preprocessing"]
    splits_dir = resolve_project_path(ds_cfg["splits_dir"])

    in_h = int(pp_cfg["input_height"])
    in_w = int(pp_cfg["input_width"])
    margin = float(pp_cfg.get("crop_margin_ratio", 0.16))
    pad_val = int(pp_cfg.get("pad_value", 0))

    cache: Dict[str, Tuple[np.ndarray, np.ndarray, List[str]]] = {}
    t0 = time.perf_counter()
    print(f"[INFO] Memuat 100% dataset Kaggle -> Unified Silhouette ({in_w}x{in_h})...")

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
                raise RuntimeError(f"Gagal membaca gambar Kaggle: {abs_fp}")
            imgs[i] = tight_square_silhouette(
                im,
                target_height=in_h,
                target_width=in_w,
                margin_ratio=margin,
                pad_value=pad_val,
            )
        cache[split_name] = (imgs, lbls, subjs)
        print(f"  - {split_name:5s}: {n:5d} siluet Kaggle siap di RAM ({imgs.nbytes / 1e6:.1f} MB)")

    # Hitung mean & std HANYA dari siluet train.csv (Subjek 00..06)
    tr_imgs = cache["train"][0].astype(np.float64) / 255.0
    mean_val = float(tr_imgs.mean())
    std_val = float(max(1e-6, tr_imgs.std()))
    norm_stats = {
        "computed_at_utc": datetime.now(timezone.utc).isoformat(),
        "computed_from": "Kaggle train.csv silhouettes ONLY (subjects 00..06, ZERO webcam data)",
        "train_subjects": sorted(set(cache["train"][2])),
        "train_sample_count": int(len(cache["train"][1])),
        "strategy": "tight_square_silhouette",
        "input_size": [in_h, in_w],
        "mean": [round(mean_val, 6)],
        "std": [round(std_val, 6)],
    }

    stats_rel = ds_cfg.get("norm_stats_path", "data/processed/kaggle_zeroshot_9class_norm_stats.json")
    stats_path = resolve_project_path(stats_rel)
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(norm_stats, f, indent=2, ensure_ascii=False)

    print(
        f"[OK] Preload selesai ({time.perf_counter() - t0:.1f}s) | "
        f"Train Silhouette Stats: mean={norm_stats['mean']}, std={norm_stats['std']}"
    )
    return cache, norm_stats


def train_kaggle_zeroshot(base_cfg: Dict[str, Any]) -> Dict[str, Any]:
    cfg = copy.deepcopy(base_cfg)
    seed = int(cfg.get("experiment", {}).get("seed", 42))
    seed_everything(seed)

    # Validasi ketat 9 kelas dari single source of truth (tanpa 10_down)
    class_names: List[str] = validate_class_names(cfg["dataset"]["class_names"])
    cfg["dataset"]["class_names"] = class_names
    cfg["dataset"]["num_classes"] = len(class_names)
    cfg["preprocessing"]["resize_strategy"] = "tight_square_silhouette"

    tr_cfg = cfg["training"]
    tr_cfg.setdefault("warmup_epochs", 3)
    tr_cfg.setdefault("min_epoch_for_best", 5)
    tr_cfg.setdefault("early_stopping_patience", 10)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    use_amp = bool(tr_cfg.get("use_amp", True)) and device.type == "cuda"
    print(f"[INFO] Pure Kaggle Zero-Shot 9-Class Training | Device: {device} ({device_name}) | AMP={use_amp}")

    ram_splits, norm_stats = preload_kaggle_silhouettes(cfg)

    train_tf = build_train_transform(cfg, norm_stats=norm_stats, skip_crop_resize=True)
    eval_tf = build_eval_transform(cfg, norm_stats=norm_stats, skip_crop_resize=True)

    tr_imgs, tr_lbls, tr_subjs = ram_splits["train"]
    va_imgs, va_lbls, va_subjs = ram_splits["val"]
    te_imgs, te_lbls, te_subjs = ram_splits["test"]

    bs = int(cfg["training"]["batch_size"])
    g = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        PreCroppedRAMDataset(tr_imgs, tr_lbls, tr_subjs, train_tf),
        batch_size=bs,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        generator=g,
    )
    val_loader = DataLoader(
        PreCroppedRAMDataset(va_imgs, va_lbls, va_subjs, eval_tf),
        batch_size=bs,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )
    test_loader = DataLoader(
        PreCroppedRAMDataset(te_imgs, te_lbls, te_subjs, eval_tf, return_subject=True),
        batch_size=bs,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    model = build_baseline_cnn_from_config(cfg).to(device)
    total_params, trainable_params = count_parameters(model)
    print(f"[INFO] Arsitektur: BaselineGestureCNN Deep 8-conv | Params: {total_params:,}")

    epochs = int(cfg["training"]["epochs"])
    lr = float(cfg["training"]["lr"])
    wd = float(cfg["training"]["weight_decay"])
    ls = float(cfg["training"]["label_smoothing"])
    warmup_epochs = int(cfg["training"]["warmup_epochs"])
    min_ep = int(cfg["training"]["min_epoch_for_best"])
    patience = int(cfg["training"]["early_stopping_patience"])

    criterion = nn.CrossEntropyLoss(label_smoothing=ls)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = _make_warmup_cosine_scheduler(optimizer, total_epochs=epochs, warmup_epochs=warmup_epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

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

            bsize = by.size(0)
            tr_loss_sum += float(loss.item()) * bsize
            tr_correct += int((logits.argmax(dim=1) == by).sum().item())
            tr_total += bsize

        cur_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        tr_loss = tr_loss_sum / max(1, tr_total)
        tr_acc = tr_correct / max(1, tr_total)
        val_res = _eval_split(model, val_loader, criterion, device, use_amp, class_names, has_subjects=False)
        ep_sec = time.perf_counter() - ep_t0

        history.append(
            {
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
        )

        marker = ""
        if epoch >= min_ep:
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

        print(
            f"Epoch {epoch:02d}/{epochs:02d} [{ep_sec:4.1f}s] lr={cur_lr:.2e} | "
            f"tr_loss={tr_loss:.4f} tr_acc={tr_acc*100:5.2f}% | "
            f"val_loss={val_res['loss']:.4f} val_acc={val_res['accuracy']*100:5.2f}% "
            f"val_f1={val_res['macro_f1']*100:5.2f}%{marker}"
        )

        if epoch >= min_ep and no_improve >= patience:
            print(f"[EARLY STOP] Tidak ada peningkatan selama {patience} epoch berturut-turut.")
            break

    duration_sec = time.perf_counter() - t0
    assert best_state is not None
    model.load_state_dict(best_state)

    # Kalibrasi confidence threshold HANYA pada validation set (tidak menyentuh test set)
    val_calibration = _calibrate_confidence_threshold_on_val(model, val_loader, device, use_amp)
    calibrated_th = float(val_calibration["calibrated_threshold"])
    print(f"[INFO] Calibrated Confidence Threshold (Val Only): {calibrated_th:.2f}")

    test_res = _eval_split(model, test_loader, criterion, device, use_amp, class_names, has_subjects=True)

    eval_cfg = cfg.get("evaluation", {})
    meets_target = (
        best_epoch > 1
        and test_res["accuracy"] >= float(eval_cfg.get("target_min_accuracy", 0.85))
        and test_res["macro_precision"] >= float(eval_cfg.get("target_min_macro_precision", 0.85))
        and test_res["min_class_recall"]["recall"] >= float(eval_cfg.get("target_min_class_recall", 0.60))
    )

    # Simpan bobot terbaik murni Kaggle 9-kelas
    ckpt_path = resolve_project_path(tr_cfg.get("checkpoint_path", "models/checkpoints/best_kaggle_zeroshot_9class.pt"))
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": best_state,
            "config": cfg,
            "norm_stats": {"mean": norm_stats["mean"], "std": norm_stats["std"]},
            "class_names": class_names,
            "class_to_idx": get_class_to_idx(),
            "idx_to_class": get_idx_to_class(),
            "num_classes": len(class_names),
            "calibrated_confidence_threshold": calibrated_th,
            "model_tag": "Pure Kaggle 9-Class (Zero-Shot)",
            "training_data_source": "100% Kaggle LeapGestRecog 9-Class (train.csv subjects 00..06 ONLY, no 10_down, ZERO webcam data)",
            "best_epoch": best_epoch,
            "best_val_macro_f1": round(best_val_f1, 5),
            "best_val_acc": round(best_val_acc, 5),
            "best_val_loss": round(best_val_loss, 5),
            "total_params": total_params,
            "trainable_params": trainable_params,
            "training_duration_sec": round(duration_sec, 2),
            "device_name": device_name,
        },
        ckpt_path,
    )

    # Simpan training history JSON terbaru
    history_path = resolve_project_path(tr_cfg.get("history_path", "reports/metrics/training_history_9class.json"))
    history_path.parent.mkdir(parents=True, exist_ok=True)
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                "experiment_name": cfg.get("experiment", {}).get("name", "kaggle_zeroshot_9class"),
                "num_classes": len(class_names),
                "class_names": class_names,
                "device_name": device_name,
                "use_amp": use_amp,
                "total_params": total_params,
                "trainable_params": trainable_params,
                "epochs_completed": len(history),
                "best_epoch": best_epoch,
                "best_val_macro_f1": round(best_val_f1, 5),
                "best_val_acc": round(best_val_acc, 5),
                "best_val_loss": round(best_val_loss, 5),
                "calibrated_confidence_threshold": calibrated_th,
                "training_duration_sec": round(duration_sec, 2),
                "checkpoint_path": str(ckpt_path),
                "history": history,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    # Simpan grafik kurva belajar, confusion matrix, dan galeri kesalahan prediksi
    curves_path = resolve_project_path(tr_cfg.get("curves_figure_path", "reports/figures/training_curves_9class.png"))
    cm_path = resolve_project_path(eval_cfg.get("confusion_matrix_path", "reports/figures/confusion_matrix_9class.png"))
    gallery_path = resolve_project_path(eval_cfg.get("misclassified_gallery_path", "reports/figures/misclassified_gallery_9class.png"))
    _plot_training_curves(history, best_epoch=best_epoch, out_path=curves_path)
    _plot_confusion_matrix(
        np.asarray(test_res["confusion_matrix"], dtype=np.int64),
        class_names,
        accuracy=test_res["accuracy"],
        macro_precision=test_res["macro_precision"],
        out_path=cm_path,
    )
    error_analysis = _save_misclassified_gallery(
        model=model,
        test_imgs=te_imgs,
        test_lbls=te_lbls,
        test_subjs=te_subjs,
        eval_tf=eval_tf,
        class_names=class_names,
        device=device,
        use_amp=use_amp,
        out_path=gallery_path,
    )

    per_class_f1 = {c: test_res["per_class_report"][c]["f1_score"] for c in class_names}
    best_cls = max(per_class_f1.items(), key=lambda kv: kv[1])
    worst_cls = min(per_class_f1.items(), key=lambda kv: kv[1])

    eval_report = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "num_classes": len(class_names),
        "class_names": class_names,
        "excluded_classes": ["10_down"],
        "training_data_source": "100% Pure Kaggle LeapGestRecog 9-Class (ZERO webcam training/calibration data)",
        "preprocessing_strategy": "tight_square_silhouette (Otsu + open/close 3x3 + GaussianBlur 3x3)",
        "domain_randomization": cfg["augmentation"],
        "norm_stats_train": {"mean": norm_stats["mean"], "std": norm_stats["std"]},
        "validation_threshold_calibration": val_calibration,
        "checkpoint_path": str(ckpt_path),
        "history_path": str(history_path),
        "architecture": "BaselineGestureCNN (Deep 8-conv, 9 outputs)",
        "total_params": total_params,
        "device_name": device_name,
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "training_duration_sec": round(duration_sec, 2),
        "best_val_metrics": {
            "val_accuracy": round(best_val_acc, 5),
            "val_macro_f1": round(best_val_f1, 5),
            "val_loss": round(best_val_loss, 5),
        },
        "test_samples": int(len(te_lbls)),
        "test_subjects": sorted(test_res["per_subject_metrics"].keys()),
        "overall_metrics": {
            "accuracy": round(test_res["accuracy"], 5),
            "macro_precision": round(test_res["macro_precision"], 5),
            "macro_recall": round(test_res["macro_recall"], 5),
            "macro_f1": round(test_res["macro_f1"], 5),
            "weighted_f1": round(test_res["weighted_f1"], 5),
            "mean_confidence": round(test_res["mean_confidence"], 5),
        },
        "target_check": {
            "target_min_accuracy": float(eval_cfg.get("target_min_accuracy", 0.85)),
            "target_min_macro_precision": float(eval_cfg.get("target_min_macro_precision", 0.85)),
            "target_min_class_recall": float(eval_cfg.get("target_min_class_recall", 0.60)),
            "meets_target": meets_target,
        },
        "best_class_by_f1": {"class_name": best_cls[0], "f1_score": best_cls[1]},
        "weakest_class_by_f1": {"class_name": worst_cls[0], "f1_score": worst_cls[1]},
        "min_class_recall": test_res["min_class_recall"],
        "per_subject_metrics": test_res["per_subject_metrics"],
        "per_class_report": test_res["per_class_report"],
        "confusion_matrix": test_res["confusion_matrix"],
        "error_analysis": error_analysis,
        "confusion_matrix_figure": str(cm_path),
        "training_curves_figure": str(curves_path),
        "misclassified_gallery_figure": str(gallery_path),
    }

    eval_json_path = resolve_project_path(
        eval_cfg.get("eval_metrics_path", "reports/metrics/kaggle_zeroshot_9class_evaluation.json")
    )
    eval_json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(eval_json_path, "w", encoding="utf-8") as f:
        json.dump(eval_report, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 86)
    print("HASIL EVALUASI PURE KAGGLE ZERO-SHOT SILHOUETTE (TEST SUBJEK 08 & 09)")
    print("=" * 86)
    print(f"Best Epoch      : {best_epoch} (Val F1={best_val_f1*100:.2f}%, Durasi={duration_sec:.1f}s)")
    print(f"Test Accuracy   : {test_res['accuracy']*100:6.2f}%  (target >= 85%)")
    print(f"Macro Precision : {test_res['macro_precision']*100:6.2f}%  (target >= 85%)")
    print(f"Macro Recall    : {test_res['macro_recall']*100:6.2f}%")
    print(f"Macro F1-Score  : {test_res['macro_f1']*100:6.2f}%")
    print(
        f"Min Class Recall: {test_res['min_class_recall']['class_name']} "
        f"({test_res['min_class_recall']['recall']*100:.2f}%)  (target >= 60%)"
    )
    print(f"Status Target   : {'TERCAPAI' if meets_target else 'BELUM TERCAPAI'}")
    print(f"[OK] Checkpoint : {ckpt_path}")
    print(f"[OK] Metrik JSON: {eval_json_path}")
    print(f"[OK] Confusion M: {cm_path}")
    print("=" * 86)
    return eval_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Training model 100% Pure Kaggle Zero-Shot Silhouette CNN.")
    parser.add_argument("--config", type=Path, default=Path("configs/kaggle_zeroshot_9class.yaml"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_yaml_config(args.config)
    res = train_kaggle_zeroshot(cfg)
    return 0 if res["target_check"]["meets_target"] else 2


if __name__ == "__main__":
    sys.exit(main())
