"""Visualisasi Perbandingan 5 Tahap Preprocessing: Kaggle NIR vs Webcam RGB (9 Kelas).

Menghasilkan:
1. `reports/figures/preprocessing_comparison_9class.png` — Grid perbandingan siluet final
   9 kelas (Kaggle NIR vs Webcam RGB) yang masuk ke CNN 128x128.
2. `reports/figures/preprocessing_5stage_pipeline.png` — Visualisasi 5 tahap berurutan:
   (1) Frame asli, (2) Deteksi tangan / bbox, (3) Hasil cropping, (4) Hasil silhouette,
   (5) Gambar final 128x128 yang masuk ke CNN.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.transforms import (  # noqa: E402
    convert_nir_crop_to_silhouette,
    tight_square_hand_crop,
    tight_square_silhouette,
)
from src.inference.hand_roi import HAND_CONNECTIONS, HandROIDetector, embed_roi_into_square  # noqa: E402
from src.utils.config import load_yaml_config, resolve_project_path  # noqa: E402
from src.utils.labels import get_class_names  # noqa: E402


def generate_preprocessing_visualizations() -> None:
    class_names = get_class_names()
    kaggle_subj0 = resolve_project_path("data/raw/leapgestrecog/leapGestRecog/00")
    webcam_root = resolve_project_path("data/raw/webcam_rgb")
    figures_dir = resolve_project_path("reports/figures")
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Grid 9 kelas: Kaggle NIR Asli -> Kaggle Silhouette 128x128 -> Webcam RGB -> Webcam Silhouette 128x128
    fig, axes = plt.subplots(4, len(class_names), figsize=(18, 7.6), dpi=140)
    row_titles = [
        "1. Kaggle NIR\n(640x240)",
        "2. Kaggle Final\nSilhouette (128x128)",
        "3. Webcam RGB\nCrop (128x128)",
        "4. Webcam Final\nSilhouette (128x128)",
    ]

    for col, cls in enumerate(class_names):
        k_files = sorted((kaggle_subj0 / cls).glob("*.png"))
        k_raw = cv2.imread(str(k_files[min(50, len(k_files) - 1)]), cv2.IMREAD_GRAYSCALE)
        k_sil = tight_square_silhouette(k_raw, 128, 128, margin_ratio=0.16)

        w_files = sorted((webcam_root / cls).glob("*.png")) if (webcam_root / cls).is_dir() else []
        if w_files:
            w_raw = cv2.imread(str(w_files[min(20, len(w_files) - 1)]), cv2.IMREAD_GRAYSCALE)
            # Jika sudah berupa siluet biner (mis. 01_palm), cukup embed; jika grayscale, konversi ke siluet
            if float((w_raw > 200).mean()) > 0.12 and float(((w_raw > 30) & (w_raw < 200)).mean()) < 0.05:
                w_sil = embed_roi_into_square(w_raw, target_size=128, fill_ratio=0.76, blur_ksize=3)
            else:
                w_sil = embed_roi_into_square(
                    convert_nir_crop_to_silhouette(w_raw, min_threshold=20, otsu_scale=0.55, blur_ksize=0),
                    target_size=128,
                    fill_ratio=0.76,
                    blur_ksize=3,
                )
        else:
            w_raw = np.zeros((128, 128), dtype=np.uint8)
            w_sil = np.zeros((128, 128), dtype=np.uint8)

        imgs = [k_raw, k_sil, w_raw, w_sil]
        for row, im in enumerate(imgs):
            ax = axes[row, col]
            ax.imshow(im, cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(cls, fontsize=9, fontweight="bold")
            if col == 0:
                ax.set_ylabel(row_titles[row], fontsize=8.5, fontweight="bold")

    fig.suptitle(
        "Perbandingan Preprocessing 9 Kelas: Kaggle NIR vs Webcam RGB (Tanpa 10_down)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out1 = figures_dir / "preprocessing_comparison_9class.png"
    fig.savefig(out1, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved: {out1}")

    # 2. Visualisasi 5 tahap berurutan pada contoh 01_palm dan 03_fist (Kaggle + Webcam)
    fig2, axes2 = plt.subplots(2, 5, figsize=(15, 6.0), dpi=140)
    col_titles = [
        "1. Frame Asli",
        "2. Deteksi / BBox",
        "3. Hasil Cropping",
        "4. Hasil Silhouette",
        "5. Final Input CNN (128x128)",
    ]
    focus_classes = ["01_palm", "03_fist"]
    for row, cls in enumerate(focus_classes):
        k_fp = sorted((kaggle_subj0 / cls).glob("*.png"))[50]
        raw = cv2.imread(str(k_fp), cv2.IMREAD_GRAYSCALE)
        raw_bgr = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)

        # Hitung bbox pada citra NIR untuk tahap 2
        blurred = cv2.GaussianBlur(raw, (5, 5), 0)
        otsu_val, _ = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        binary = (blurred >= max(22, int(round(otsu_val * 0.55)))).astype(np.uint8) * 255
        ys, xs = np.where(binary > 0)
        det_vis = raw_bgr.copy()
        if ys.size > 0:
            cv2.rectangle(det_vis, (int(xs.min()), int(ys.min())), (int(xs.max()), int(ys.max())), (0, 255, 100), 3)

        crop = tight_square_hand_crop(raw, 128, 128, margin_ratio=0.16)
        sil = convert_nir_crop_to_silhouette(crop, blur_ksize=0)
        final_cnn = convert_nir_crop_to_silhouette(crop, blur_ksize=3)

        stages = [raw, cv2.cvtColor(det_vis, cv2.COLOR_BGR2RGB), crop, sil, final_cnn]
        for col, st in enumerate(stages):
            ax = axes2[row, col]
            if st.ndim == 2:
                ax.imshow(st, cmap="gray", vmin=0, vmax=255)
            else:
                ax.imshow(st)
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(col_titles[col], fontsize=9.5, fontweight="bold")
            if col == 0:
                ax.set_ylabel(f"Kelas {cls}", fontsize=9.5, fontweight="bold")

    fig2.suptitle(
        "Visualisasi 5 Tahap Pipeline Preprocessing (Fokus: 01_palm & 03_fist)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig2.tight_layout(rect=[0, 0, 1, 0.94])
    out2 = figures_dir / "preprocessing_5stage_pipeline.png"
    fig2.savefig(out2, bbox_inches="tight")
    plt.close(fig2)
    print(f"[OK] Saved: {out2}")


if __name__ == "__main__":
    generate_preprocessing_visualizations()
