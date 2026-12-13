"""Skrip evaluasi bobot terbaik BaselineGestureCNN pada test.csv (subjek baru 08 & 09).

Menghitung Accuracy, Macro Precision, Macro Recall, Macro F1-Score, per-class
classification report, rincian performa per subjek uji, menyimpan grafik confusion
matrix ke reports/figures/confusion_matrix_test.png, dan metrik lengkap ke
reports/metrics/test_evaluation.json.

Penggunaan:
    python src/training/evaluate.py --config configs/baseline_nir.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import LeapGestRecogDataset  # noqa: E402
from src.data.transforms import build_eval_transform  # noqa: E402
from src.models.baseline_cnn import build_baseline_cnn_from_config  # noqa: E402
from src.utils.config import load_yaml_config, resolve_project_path  # noqa: E402


def _plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    accuracy: float,
    macro_precision: float,
    out_path: Path,
) -> None:
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
    cm_pct = (cm / row_sums) * 100.0

    fig, ax = plt.subplots(figsize=(10.5, 8.8), dpi=150)
    im = ax.imshow(cm_pct, interpolation="nearest", cmap="Blues", vmin=0, vmax=100)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Persentase per Baris (%)", fontsize=9.5)

    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names, rotation=38, ha="right", fontsize=9)
    ax.set_yticklabels(class_names, fontsize=9)
    ax.set_xlabel("Prediksi Model", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Label Sebenarnya (Ground Truth)", fontsize=10.5, fontweight="bold")
    ax.set_title(
        f"Confusion Matrix Test Set (Subjek 08 & 09) — "
        f"Acc: {accuracy*100:.2f}% | Macro Prec: {macro_precision*100:.2f}%",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            pct = cm_pct[i, j]
            cnt = cm[i, j]
            color = "white" if pct >= 55.0 else "#0f172a"
            ax.text(
                j,
                i,
                f"{cnt}\n({pct:.1f}%)",
                ha="center",
                va="center",
                color=color,
                fontsize=7.6,
                fontweight="bold" if i == j else "normal",
            )

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def evaluate_checkpoint(
    cfg: Dict[str, Any],
    checkpoint_path: Path | None = None,
) -> Dict[str, Any]:
    tr_cfg = cfg["training"]
    ev_cfg = cfg.get("evaluation", {})
    ds_cfg = cfg["dataset"]

    ckpt_path = (
        checkpoint_path
        if checkpoint_path is not None
        else resolve_project_path(tr_cfg.get("checkpoint_path", "models/checkpoints/best_baseline_cnn.pt"))
    )
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint tidak ditemukan: {ckpt_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    ckpt_cfg = ckpt.get("config", cfg)
    class_names: List[str] = list(ckpt.get("class_names", ds_cfg["class_names"]))
    norm_stats = ckpt.get("norm_stats")

    model = build_baseline_cnn_from_config(ckpt_cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    splits_dir = resolve_project_path(ds_cfg["splits_dir"])
    eval_tf = build_eval_transform(ckpt_cfg, norm_stats=norm_stats, project_root=PROJECT_ROOT)
    test_ds = LeapGestRecogDataset(
        csv_path=splits_dir / "test.csv",
        transform=eval_tf,
        channels=int(ds_cfg.get("channels", 1)),
        root_dir=PROJECT_ROOT,
        return_metadata=True,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=int(tr_cfg.get("batch_size", 64)),
        shuffle=False,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
    )

    all_preds: List[int] = []
    all_labels: List[int] = []
    all_confs: List[float] = []
    per_subject_true: Dict[str, List[int]] = defaultdict(list)
    per_subject_pred: Dict[str, List[int]] = defaultdict(list)

    for images, labels, meta in test_loader:
        images = images.to(device, non_blocking=True)
        logits = model(images)
        probs = torch.softmax(logits, dim=1)
        confs, preds = probs.max(dim=1)

        preds_list = preds.cpu().tolist()
        labels_list = labels.tolist()
        confs_list = confs.cpu().tolist()
        subjs = meta["subject_id"]

        all_preds.extend(preds_list)
        all_labels.extend(labels_list)
        all_confs.extend(confs_list)
        for s, yt, yp in zip(subjs, labels_list, preds_list):
            per_subject_true[str(s)].append(int(yt))
            per_subject_pred[str(s)].append(int(yp))

    acc = float(accuracy_score(all_labels, all_preds))
    macro_prec = float(precision_score(all_labels, all_preds, average="macro", zero_division=0))
    macro_rec = float(recall_score(all_labels, all_preds, average="macro", zero_division=0))
    macro_f1 = float(f1_score(all_labels, all_preds, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(all_labels, all_preds, average="weighted", zero_division=0))

    cls_report = classification_report(
        all_labels,
        all_preds,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(all_labels, all_preds, labels=list(range(len(class_names))))

    per_class_f1 = {c: round(float(cls_report[c]["f1-score"]), 5) for c in class_names}
    best_cls = max(per_class_f1.items(), key=lambda kv: kv[1])
    worst_cls = min(per_class_f1.items(), key=lambda kv: kv[1])

    per_subject_metrics = {}
    for s in sorted(per_subject_true.keys()):
        yt, yp = per_subject_true[s], per_subject_pred[s]
        per_subject_metrics[s] = {
            "samples": len(yt),
            "accuracy": round(float(accuracy_score(yt, yp)), 5),
            "macro_precision": round(float(precision_score(yt, yp, average="macro", zero_division=0)), 5),
            "macro_f1": round(float(f1_score(yt, yp, average="macro", zero_division=0)), 5),
        }

    target_acc = float(ev_cfg.get("target_min_accuracy", 0.70))
    target_prec = float(ev_cfg.get("target_min_macro_precision", 0.70))
    meets_target = (acc >= target_acc) and (macro_prec >= target_prec)

    metrics_path = resolve_project_path(ev_cfg.get("test_metrics_path", "reports/metrics/test_evaluation.json"))
    cm_path = resolve_project_path(ev_cfg.get("confusion_matrix_path", "reports/figures/confusion_matrix_test.png"))

    _plot_confusion_matrix(cm, class_names, accuracy=acc, macro_precision=macro_prec, out_path=cm_path)

    result: Dict[str, Any] = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint_path": str(ckpt_path),
        "best_epoch": ckpt.get("best_epoch"),
        "total_params": ckpt.get("total_params"),
        "training_duration_sec": ckpt.get("training_duration_sec"),
        "test_samples": len(all_labels),
        "test_subjects": sorted(per_subject_true.keys()),
        "overall_metrics": {
            "accuracy": round(acc, 5),
            "macro_precision": round(macro_prec, 5),
            "macro_recall": round(macro_rec, 5),
            "macro_f1": round(macro_f1, 5),
            "weighted_f1": round(weighted_f1, 5),
            "mean_confidence": round(float(np.mean(all_confs)), 5),
        },
        "target_check": {
            "target_min_accuracy": target_acc,
            "target_min_macro_precision": target_prec,
            "meets_target": meets_target,
        },
        "best_class_by_f1": {"class_name": best_cls[0], "f1_score": best_cls[1]},
        "weakest_class_by_f1": {"class_name": worst_cls[0], "f1_score": worst_cls[1]},
        "per_subject_metrics": per_subject_metrics,
        "per_class_report": {
            c: {
                "precision": round(float(cls_report[c]["precision"]), 5),
                "recall": round(float(cls_report[c]["recall"]), 5),
                "f1_score": round(float(cls_report[c]["f1-score"]), 5),
                "support": int(cls_report[c]["support"]),
            }
            for c in class_names
        },
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_figure": str(cm_path),
    }

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print("\n================ HASIL EVALUASI TEST SET (SUBJEK 08 & 09) ================")
    print(f"Accuracy        : {acc*100:6.2f}%  (target >= {target_acc*100:.0f}%)")
    print(f"Macro Precision : {macro_prec*100:6.2f}%  (target >= {target_prec*100:.0f}%)")
    print(f"Macro Recall    : {macro_rec*100:6.2f}%")
    print(f"Macro F1-Score  : {macro_f1*100:6.2f}%")
    print(f"Status Target   : {'TERCAPAI (>= 70%)' if meets_target else 'BELUM TERCAPAI (< 70%)'}")
    print(f"Kelas Terbaik   : {best_cls[0]} (F1 = {best_cls[1]*100:.2f}%)")
    print(f"Kelas Terlemah  : {worst_cls[0]} (F1 = {worst_cls[1]*100:.2f}%)")
    print("--- Per Subjek Uji ---")
    for s, m in per_subject_metrics.items():
        print(f"  Subjek {s}: Acc={m['accuracy']*100:.2f}% | Macro Prec={m['macro_precision']*100:.2f}% | Macro F1={m['macro_f1']*100:.2f}%")
    print(f"[OK] Metrik disimpan ke   : {metrics_path}")
    print(f"[OK] Confusion Matrix ke  : {cm_path}")
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluasi BaselineGestureCNN pada test.csv.")
    parser.add_argument("--config", type=Path, default=Path("configs/baseline_nir.yaml"))
    parser.add_argument("--checkpoint", type=Path, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_yaml_config(args.config)
    res = evaluate_checkpoint(cfg, checkpoint_path=args.checkpoint)
    return 0 if res["target_check"]["meets_target"] else 2


if __name__ == "__main__":
    sys.exit(main())
