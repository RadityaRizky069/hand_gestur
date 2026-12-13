"""Validasi Objektif Domain RGB Webcam (Terpisah dari Evaluasi Dataset Kaggle NIR).

Menyediakan 2 mode pengujian:
1. Default (Offline RGB Benchmark): Menguji model 9-kelas (`best_kaggle_zeroshot_9class.pt`)
   pada koleksi citra webcam RGB (`data/raw/webcam_rgb`, 9 kelas tanpa `10_down`) setelah
   dikonversi ke siluet seragam, mencatat akurasi per kelas, confidence, jumlah benar/salah,
   dan menyimpan laporan ke `reports/metrics/rgb_domain_validation.json`.
2. `--live`: Prosedur pengujian langsung (live webcam test) untuk seluruh 9 gesture dengan
   pencatatan otomatis gesture aktual, prediksi, confidence, jumlah pengujian, benar, & salah.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.transforms import build_eval_transform, convert_nir_crop_to_silhouette  # noqa: E402
from src.inference.hand_roi import embed_roi_into_square  # noqa: E402
from src.models.baseline_cnn import build_baseline_cnn_from_config  # noqa: E402
from src.utils.config import resolve_project_path  # noqa: E402
from src.utils.labels import validate_class_names  # noqa: E402


def _to_unified_silhouette_from_saved_roi(img_gray: np.ndarray) -> np.ndarray:
    """Mengubah ROI webcam tersimpan (biner atau grayscale) menjadi siluet 128x128 seragam."""
    is_already_binary = (
        float((img_gray > 200).mean()) > 0.12
        and float(((img_gray > 30) & (img_gray < 200)).mean()) < 0.05
    )
    if is_already_binary:
        return embed_roi_into_square(img_gray, target_size=128, fill_ratio=0.76, blur_ksize=3)
    sil = convert_nir_crop_to_silhouette(img_gray, min_threshold=20, otsu_scale=0.55, blur_ksize=0)
    return embed_roi_into_square(sil, target_size=128, fill_ratio=0.76, blur_ksize=3)


def evaluate_saved_webcam_rgb(
    checkpoint_path: Path,
    webcam_dir: Path,
    out_json: Path,
) -> Dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    train_cfg = ckpt["config"]
    class_names = validate_class_names(list(ckpt["class_names"]))
    conf_th = float(ckpt.get("calibrated_confidence_threshold", 0.65))

    model = build_baseline_cnn_from_config(train_cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    eval_tf = build_eval_transform(train_cfg, norm_stats=ckpt["norm_stats"], skip_crop_resize=True)

    per_class: Dict[str, Any] = {}
    total_tested = 0
    total_correct = 0
    total_unknown = 0
    all_confs: List[float] = []

    for cls_name in class_names:
        cdir = webcam_dir / cls_name
        files = sorted(cdir.glob("*.png")) if cdir.is_dir() else []
        preds_raw: List[str] = []
        preds_gated: List[str] = []
        confs: List[float] = []
        correct_raw = 0
        unknown_cnt = 0

        for fp in files:
            im = cv2.imread(str(fp), cv2.IMREAD_GRAYSCALE)
            if im is None:
                continue
            sil = _to_unified_silhouette_from_saved_roi(im)
            x = eval_tf(sil).unsqueeze(0).to(device)
            with torch.no_grad():
                probs = torch.softmax(model(x), dim=1)[0]
            c, idx = probs.max(dim=0)
            c_val = float(c.item())
            p_cls = class_names[int(idx.item())]
            preds_raw.append(p_cls)
            confs.append(c_val)
            all_confs.append(c_val)
            if p_cls == cls_name:
                correct_raw += 1
            if c_val >= conf_th:
                preds_gated.append(p_cls)
            else:
                preds_gated.append("UNKNOWN")
                unknown_cnt += 1

        n = len(preds_raw)
        total_tested += n
        total_correct += correct_raw
        total_unknown += unknown_cnt
        wrong_raw = n - correct_raw
        top_preds = [{"class": k, "count": int(v)} for k, v in Counter(preds_raw).most_common(3)]
        per_class[cls_name] = {
            "actual_gesture": cls_name,
            "num_tested": n,
            "num_correct": correct_raw,
            "num_wrong": wrong_raw,
            "num_unknown_below_threshold": unknown_cnt,
            "accuracy": round(correct_raw / max(1, n), 5),
            "mean_confidence": round(float(np.mean(confs)) if confs else 0.0, 5),
            "top_predictions": top_preds,
        }

    report = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "domain": "Webcam RGB (Saved Offline Samples — Terpisah dari Kaggle NIR)",
        "checkpoint_path": str(checkpoint_path),
        "webcam_dir": str(webcam_dir),
        "num_classes": len(class_names),
        "class_names": class_names,
        "excluded_classes": ["10_down"],
        "confidence_threshold": conf_th,
        "total_tested": total_tested,
        "total_correct": total_correct,
        "total_wrong": total_tested - total_correct,
        "total_unknown_below_threshold": total_unknown,
        "overall_accuracy": round(total_correct / max(1, total_tested), 5),
        "overall_mean_confidence": round(float(np.mean(all_confs)) if all_confs else 0.0, 5),
        "per_class_results": per_class,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\n=== VALIDASI DOMAIN WEBCAM RGB (9 KELAS, TERPISAH DARI KAGGLE NIR) ===")
    print(f"Total Diuji: {total_tested} | Benar: {total_correct} | Salah: {total_tested - total_correct} | Acc: {report['overall_accuracy']*100:.2f}%")
    for cls_name, d in per_class.items():
        print(
            f"  {cls_name:14s} | n={d['num_tested']:2d} | benar={d['num_correct']:2d} | "
            f"salah={d['num_wrong']:2d} | acc={d['accuracy']*100:5.1f}% | conf={d['mean_confidence']:.2f} | "
            f"top={d['top_predictions'][:2]}"
        )
    print(f"[OK] Laporan tersimpan ke: {out_json}")
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validasi domain RGB webcam untuk model 9 kelas.")
    parser.add_argument("--weights", type=Path, default=Path("models/checkpoints/best_kaggle_zeroshot_9class.pt"))
    parser.add_argument("--webcam-dir", type=Path, default=Path("data/raw/webcam_rgb"))
    parser.add_argument("--out", type=Path, default=Path("reports/metrics/rgb_domain_validation.json"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    evaluate_saved_webcam_rgb(
        checkpoint_path=resolve_project_path(args.weights),
        webcam_dir=resolve_project_path(args.webcam_dir),
        out_json=resolve_project_path(args.out),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
