"""Skrip Exploratory Data Analysis (EDA) Empiris untuk Dataset LeapGestRecog.

Tahap 2 Proyek Real-Time Hand Gesture Recognition (PyTorch CNN).
Skrip ini memverifikasi struktur folder aktual, jumlah file per subjek dan kelas,
integritas gambar, duplikat, pola nama file, properti citra (resolusi, kanal,
bit depth, distribusi intensitas), estimasi motion blur (Laplacian variance),
over-exposure, variasi antar-subjek, serta kemiripan antar-frame sekuensial.

Penggunaan:
    python src/data/eda_leapgestrecog.py
    python src/data/eda_leapgestrecog.py --raw-dir data/raw/leapgestrecog
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import matplotlib
import numpy as np
import yaml
from PIL import Image
from tqdm import tqdm

# Pastikan root repositori tersedia pada sys.path saat dijalankan sebagai skrip langsung
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.download_leapgestrecog import (  # noqa: E402
    DEFAULT_RAW_DIR,
    DatasetLocationInfo,
    print_manual_instructions,
    resolve_dataset_root,
)

# Gunakan backend non-interaktif ketika dijalankan sebagai skrip CLI
if __name__ == "__main__":
    matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

try:
    import seaborn as sns  # type: ignore

    HAS_SEABORN = True
except ImportError:
    sns = None
    HAS_SEABORN = False

DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "eda.yaml"
FILENAME_PATTERN = re.compile(r"^frame_(\d{2})_(\d{2})_(\d{4})\.png$")
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

MODE_BIT_DEPTH = {
    "1": 1,
    "L": 8,
    "P": 8,
    "RGB": 8,
    "RGBA": 8,
    "CMYK": 8,
    "YCbCr": 8,
    "I": 32,
    "I;16": 16,
    "I;16B": 16,
    "I;16L": 16,
    "F": 32,
}


def load_eda_config(config_path: Path = DEFAULT_CONFIG_PATH) -> Dict[str, Any]:
    """Memuat konfigurasi EDA dari file YAML dengan fallback default yang aman."""
    defaults: Dict[str, Any] = {
        "dataset": {
            "raw_dir": str(DEFAULT_RAW_DIR),
            "expected_subjects": [f"{i:02d}" for i in range(10)],
            "expected_classes": [
                "01_palm",
                "02_l",
                "03_fist",
                "04_fist_moved",
                "05_thumb",
                "06_index",
                "07_ok",
                "08_palm_moved",
                "09_c",
                "10_down",
            ],
            "expected_width": 640,
            "expected_height": 240,
            "expected_channels": 1,
            "expected_frames_per_class_subject": 200,
        },
        "quality_checks": {
            "overexposure_pixel_threshold": 250,
            "overexposure_area_ratio_flag": 0.05,
            "dark_frame_mean_threshold": 5.0,
            "low_blur_quantile": 0.05,
            "consecutive_frame_pairs_per_folder": 20,
        },
        "outputs": {
            "figures_dir": "reports/figures",
            "summary_json": "reports/metrics/eda_summary.json",
        },
    }
    if config_path.is_file():
        with open(config_path, "r", encoding="utf-8") as f:
            loaded = yaml.safe_load(f) or {}
        for section in ("dataset", "quality_checks", "outputs"):
            if isinstance(loaded.get(section), dict):
                defaults[section].update(loaded[section])
    return defaults


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_float(val: float) -> float:
    if math.isnan(val) or math.isinf(val):
        return 0.0
    return round(float(val), 4)


def _compute_stats(values: List[float]) -> Dict[str, float]:
    if not values:
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "p25": 0.0, "median": 0.0, "p75": 0.0, "max": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": _safe_float(float(np.mean(arr))),
        "std": _safe_float(float(np.std(arr))),
        "min": _safe_float(float(np.min(arr))),
        "p25": _safe_float(float(np.percentile(arr, 25))),
        "median": _safe_float(float(np.median(arr))),
        "p75": _safe_float(float(np.percentile(arr, 75))),
        "max": _safe_float(float(np.max(arr))),
    }


def _configure_plot_style() -> None:
    if HAS_SEABORN:
        sns.set_theme(style="whitegrid", context="notebook")
    else:
        plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")


def _plot_class_samples_grid(
    sample_paths_by_class: Dict[str, Path],
    expected_classes: List[str],
    out_path: Path,
) -> Optional[str]:
    available = [c for c in expected_classes if c in sample_paths_by_class]
    if not available:
        return None

    _configure_plot_style()
    cols = 5
    rows = math.ceil(len(available) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(16, 3.2 * rows), dpi=150)
    axes_flat = np.atleast_1d(axes).ravel()

    for idx, cls_name in enumerate(available):
        ax = axes_flat[idx]
        img_path = sample_paths_by_class[cls_name]
        img = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
        if img is not None:
            if img.ndim == 2:
                ax.imshow(img, cmap="gray", vmin=0, vmax=255)
            else:
                ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            h, w = img.shape[:2]
            ax.set_title(f"{cls_name}\n({w}x{h})", fontsize=10, fontweight="bold")
        else:
            ax.set_title(f"{cls_name}\n(gagal baca)", fontsize=10)
        ax.axis("off")

    for idx in range(len(available), len(axes_flat)):
        axes_flat[idx].axis("off")

    fig.suptitle("Contoh Citra NIR per Kelas Gesture — Dataset LeapGestRecog", fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


def _plot_subject_comparison(
    sample_paths_by_subj_cls: Dict[Tuple[str, str], Path],
    subjects: List[str],
    target_classes: List[str],
    out_path: Path,
) -> Optional[str]:
    valid_subjects = [s for s in subjects if any((s, c) in sample_paths_by_subj_cls for c in target_classes)]
    if not valid_subjects:
        return None

    _configure_plot_style()
    n_rows = len(target_classes)
    n_cols = len(valid_subjects)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.4 * n_cols, 2.3 * n_rows), dpi=150)
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)
    if n_cols == 1:
        axes = np.expand_dims(axes, axis=1)

    for r, cls_name in enumerate(target_classes):
        for c, subj in enumerate(valid_subjects):
            ax = axes[r, c]
            p = sample_paths_by_subj_cls.get((subj, cls_name))
            if p is not None:
                img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
                if img is not None:
                    ax.imshow(img, cmap="gray", vmin=0, vmax=255)
            if r == 0:
                ax.set_title(f"Subjek {subj}", fontsize=9, fontweight="bold")
            if c == 0:
                ax.set_ylabel(cls_name, fontsize=9, fontweight="bold")
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle(
        "Perbandingan Variasi Antar-Subjek (00–09) pada Gesture Representatif",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


def _plot_intensity_histogram(
    global_hist: np.ndarray,
    subject_means: Dict[str, List[float]],
    out_path: Path,
) -> Optional[str]:
    if global_hist.sum() == 0:
        return None

    _configure_plot_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4.8), dpi=150)

    # Panel 1: Histogram intensitas global 0-255 (skala log agar distribusi tangan tetap terlihat jelas)
    bins = np.arange(256)
    probs = global_hist / float(global_hist.sum())
    ax1.bar(bins, probs, width=1.0, color="#1d4ed8", alpha=0.85, edgecolor="none")
    ax1.set_yscale("log")
    ax1.set_xlim(0, 255)
    ax1.set_xlabel("Nilai Intensitas Piksel (0–255)")
    ax1.set_ylabel("Proporsi Piksel (Skala Log)")
    ax1.set_title("Distribusi Intensitas Piksel Global (NIR)")
    ax1.axvline(250, color="#dc2626", linestyle="--", linewidth=1.1, label="Ambang Over-Exposure (>=250)")
    ax1.legend(loc="upper right", fontsize=8.5)

    # Panel 2: Rata-rata & simpangan baku intensitas antar-subjek
    subjs = sorted(subject_means.keys())
    means = [float(np.mean(subject_means[s])) if subject_means[s] else 0.0 for s in subjs]
    stds = [float(np.std(subject_means[s])) if subject_means[s] else 0.0 for s in subjs]
    ax2.bar(subjs, means, yerr=stds, capsize=4, color="#0284c7", alpha=0.85, edgecolor="#0f172a", linewidth=0.6)
    ax2.set_xlabel("ID Subjek")
    ax2.set_ylabel("Rata-rata Intensitas Frame (+/- Std)")
    ax2.set_title("Variasi Rata-rata Kecerahan NIR Antar-Subjek")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


def _plot_quality_blur_exposure(
    blur_by_class: Dict[str, List[float]],
    overexp_by_class: Dict[str, List[float]],
    expected_classes: List[str],
    out_path: Path,
) -> Optional[str]:
    classes = [c for c in expected_classes if blur_by_class.get(c)]
    if not classes:
        return None

    _configure_plot_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.2), dpi=150)

    # Panel 1: Boxplot Laplacian variance per kelas (sorot kelas bergerak)
    data = [blur_by_class[c] for c in classes]
    bp = ax1.boxplot(data, tick_labels=classes, patch_artist=True, showfliers=False)
    for patch, cls_name in zip(bp["boxes"], classes):
        is_moved = "moved" in cls_name or cls_name == "10_down"
        patch.set_facecolor("#f59e0b" if is_moved else "#3b82f6")
        patch.set_alpha(0.75)
    ax1.set_title("Estimasi Ketajaman / Motion Blur per Kelas (Laplacian Variance)")
    ax1.set_ylabel("Laplacian Variance (Lebih Rendah = Lebih Buram)")
    ax1.tick_params(axis="x", rotation=35)

    # Panel 2: Rata-rata rasio piksel over-exposed (>=250) per kelas
    oe_means = [float(np.mean(overexp_by_class[c])) * 100.0 for c in classes]
    colors = ["#dc2626" if v >= 5.0 else "#0d9488" for v in oe_means]
    ax2.bar(classes, oe_means, color=colors, alpha=0.85, edgecolor="#0f172a", linewidth=0.6)
    ax2.set_title("Rata-rata Persentase Piksel Over-Exposed (>=250) per Kelas")
    ax2.set_ylabel("Persentase Area Piksel >= 250 (%)")
    ax2.tick_params(axis="x", rotation=35)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


def run_eda(
    raw_dir: Path,
    figures_dir: Path,
    summary_json_path: Path,
    config: Dict[str, Any],
    show_progress: bool = True,
) -> Dict[str, Any]:
    """Menjalankan audit EDA empiris penuh pada dataset lokal LeapGestRecog."""
    loc: DatasetLocationInfo = resolve_dataset_root(raw_dir)
    if not loc.found or loc.dataset_root is None:
        print(f"[ERROR] Dataset LeapGestRecog tidak ditemukan di: {raw_dir.resolve()}")
        print_manual_instructions(raw_dir)
        raise FileNotFoundError(f"Dataset LeapGestRecog belum tersedia di {raw_dir.resolve()}")

    dataset_root = loc.dataset_root
    expected_subjects: List[str] = config["dataset"]["expected_subjects"]
    expected_classes: List[str] = config["dataset"]["expected_classes"]
    exp_w: int = int(config["dataset"]["expected_width"])
    exp_h: int = int(config["dataset"]["expected_height"])
    exp_ch: int = int(config["dataset"]["expected_channels"])
    exp_per_folder: int = int(config["dataset"]["expected_frames_per_class_subject"])

    oe_thresh: int = int(config["quality_checks"]["overexposure_pixel_threshold"])
    oe_area_flag: float = float(config["quality_checks"]["overexposure_area_ratio_flag"])
    dark_thresh: float = float(config["quality_checks"]["dark_frame_mean_threshold"])
    low_blur_q: float = float(config["quality_checks"]["low_blur_quantile"])
    pair_limit: int = int(config["quality_checks"]["consecutive_frame_pairs_per_folder"])

    print(f"[INFO] Root dataset terdeteksi : {dataset_root}")
    print(f"[INFO] Struktur bersarang (rel): {loc.nesting_path}")
    if loc.duplicate_roots:
        print(f"[PERINGATAN] Terdeteksi {len(loc.duplicate_roots)} direktori duplikat bersarang!")

    # 1. Inventarisasi seluruh folder subjek & kelas (pisahkan direktori non-subjek spt folder duplikat)
    all_subdirs = sorted([p.name for p in dataset_root.iterdir() if p.is_dir()])
    actual_subjects = [d for d in all_subdirs if d in expected_subjects]
    unexpected_root_dirs = [d for d in all_subdirs if d not in expected_subjects]
    if unexpected_root_dirs:
        print(f"[PERINGATAN] Direktori non-subjek di dalam root diabaikan dari penghitungan: {unexpected_root_dirs}")
    subject_class_counts: Dict[str, Dict[str, int]] = {}
    unexpected_class_folders: Dict[str, List[str]] = {}
    missing_class_folders: Dict[str, List[str]] = {}
    non_image_files: List[str] = []
    file_records: List[Tuple[str, str, Path]] = []

    for subj in actual_subjects:
        subj_dir = dataset_root / subj
        class_dirs = sorted([p.name for p in subj_dir.iterdir() if p.is_dir()])
        subject_class_counts[subj] = {}

        unexpected = [c for c in class_dirs if c not in expected_classes]
        missing = [c for c in expected_classes if c not in class_dirs]
        if unexpected:
            unexpected_class_folders[subj] = unexpected
        if missing:
            missing_class_folders[subj] = missing

        for cls_name in class_dirs:
            cls_dir = subj_dir / cls_name
            files = sorted([p for p in cls_dir.iterdir() if p.is_file()])
            img_files = []
            for fp in files:
                if fp.suffix.lower() in IMAGE_EXTENSIONS:
                    img_files.append(fp)
                    file_records.append((subj, cls_name, fp))
                else:
                    non_image_files.append(str(fp.relative_to(dataset_root)))
            subject_class_counts[subj][cls_name] = len(img_files)

    # 2. Audit integritas, properti citra, duplikat, pola nama, & kualitas per gambar
    corrupt_files: List[Dict[str, str]] = []
    naming_anomalies: List[Dict[str, str]] = []
    hash_to_paths: Dict[str, List[str]] = defaultdict(list)

    resolution_counter: Counter[str] = Counter()
    channel_counter: Counter[int] = Counter()
    mode_counter: Counter[str] = Counter()
    bit_depth_counter: Counter[str] = Counter()
    extension_counter: Counter[str] = Counter()

    global_hist = np.zeros(256, dtype=np.int64)
    pixel_sum = 0.0
    pixel_sq_sum = 0.0
    total_pixels = 0
    global_min = 255
    global_max = 0

    all_blur_values: List[float] = []
    blur_by_class: Dict[str, List[float]] = defaultdict(list)
    blur_by_subject: Dict[str, List[float]] = defaultdict(list)
    mean_by_subject: Dict[str, List[float]] = defaultdict(list)
    mean_by_class: Dict[str, List[float]] = defaultdict(list)
    overexp_by_class: Dict[str, List[float]] = defaultdict(list)
    fg_coverage_by_subject: Dict[str, List[float]] = defaultdict(list)

    overexposed_frames: List[str] = []
    dark_frames: List[str] = []

    sample_paths_by_class: Dict[str, Path] = {}
    sample_paths_by_subj_cls: Dict[Tuple[str, str], Path] = {}
    files_by_folder: Dict[Tuple[str, str], List[Path]] = defaultdict(list)

    iterator = tqdm(file_records, desc="Audit EDA LeapGestRecog", unit="img", disable=not show_progress)
    for subj, cls_name, fp in iterator:
        rel_str = fp.relative_to(dataset_root).as_posix()
        extension_counter[fp.suffix.lower()] += 1
        files_by_folder[(subj, cls_name)].append(fp)

        # Cek pola nama berkas: frame_<id_subjek>_<id_kelas>_<nomor_frame>.png
        m = FILENAME_PATTERN.match(fp.name)
        cls_prefix = cls_name.split("_")[0]
        if not m:
            naming_anomalies.append({"path": rel_str, "reason": "tidak sesuai pola frame_XX_YY_ZZZZ.png"})
        else:
            fn_subj, fn_cls, _ = m.groups()
            if fn_subj != subj or fn_cls != cls_prefix:
                naming_anomalies.append(
                    {
                        "path": rel_str,
                        "reason": f"ketidakcocokan ID nama ({fn_subj}/{fn_cls}) vs folder ({subj}/{cls_prefix})",
                    }
                )

        # Hash SHA-256 untuk deteksi duplikat identik bit-per-bit
        try:
            digest = _sha256_file(fp)
            hash_to_paths[digest].append(rel_str)
        except OSError as exc:
            corrupt_files.append({"path": rel_str, "error": f"OS read error: {exc}"})
            continue

        # Baca dan decode citra via Pillow
        try:
            with Image.open(fp) as pil_img:
                pil_mode = pil_img.mode
                pil_w, pil_h = pil_img.size
                arr = np.asarray(pil_img)
        except Exception as exc:
            corrupt_files.append({"path": rel_str, "error": f"PIL decode error: {exc}"})
            continue

        if arr.size == 0:
            corrupt_files.append({"path": rel_str, "error": "array citra kosong"})
            continue

        ch = 1 if arr.ndim == 2 else int(arr.shape[2])
        resolution_counter[f"{pil_w}x{pil_h}"] += 1
        channel_counter[ch] += 1
        mode_counter[pil_mode] += 1
        bdepth = MODE_BIT_DEPTH.get(pil_mode, arr.dtype.itemsize * 8)
        bit_depth_counter[f"{bdepth}-bit ({arr.dtype})"] += 1

        # Konversi ke grayscale 2D untuk statistik intensitas & Laplacian blur
        if arr.ndim == 2:
            gray = arr
        else:
            gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)

        if gray.dtype != np.uint8:
            gray_u8 = np.clip(gray, 0, 255).astype(np.uint8)
        else:
            gray_u8 = gray

        # Akumulasi histogram & statistik intensitas global
        hist = np.bincount(gray_u8.ravel(), minlength=256)
        global_hist += hist
        g_float = gray_u8.astype(np.float64)
        img_mean = float(g_float.mean())
        pixel_sum += float(g_float.sum())
        pixel_sq_sum += float(np.square(g_float).sum())
        total_pixels += int(gray_u8.size)
        global_min = min(global_min, int(gray_u8.min()))
        global_max = max(global_max, int(gray_u8.max()))

        mean_by_subject[subj].append(img_mean)
        mean_by_class[cls_name].append(img_mean)
        fg_ratio = float(np.mean(gray_u8 > 30))
        fg_coverage_by_subject[subj].append(fg_ratio)

        # Estimasi ketajaman / motion blur via Laplacian variance
        lap_var = float(cv2.Laplacian(gray_u8, cv2.CV_64F).var())
        all_blur_values.append(lap_var)
        blur_by_class[cls_name].append(lap_var)
        blur_by_subject[subj].append(lap_var)

        # Over-exposure & dark frame check
        oe_ratio = float(np.mean(gray_u8 >= oe_thresh))
        overexp_by_class[cls_name].append(oe_ratio)
        if oe_ratio >= oe_area_flag:
            overexposed_frames.append(rel_str)
        if img_mean <= dark_thresh:
            dark_frames.append(rel_str)

        # Pilih sampel representatif (frame pertengahan ~ indeks 100 agar pose sudah mantap)
        if cls_name not in sample_paths_by_class and subj == "00":
            if len(files_by_folder[(subj, cls_name)]) >= 100:
                sample_paths_by_class[cls_name] = fp
        if (subj, cls_name) not in sample_paths_by_subj_cls:
            if len(files_by_folder[(subj, cls_name)]) >= 100:
                sample_paths_by_subj_cls[(subj, cls_name)] = fp

    # Fallback sampel jika ada folder dengan <100 frame atau tanpa subjek 00
    for (subj, cls_name), fps in files_by_folder.items():
        if not fps:
            continue
        mid_fp = fps[len(fps) // 2]
        if cls_name not in sample_paths_by_class:
            sample_paths_by_class[cls_name] = mid_fp
        if (subj, cls_name) not in sample_paths_by_subj_cls:
            sample_paths_by_subj_cls[(subj, cls_name)] = mid_fp

    # 3. Deteksi duplikat berbasis SHA-256
    duplicate_groups = [paths for paths in hash_to_paths.values() if len(paths) > 1]
    duplicate_extra_count = sum(len(g) - 1 for g in duplicate_groups)

    # 4. Estimasi redundansi temporal (kemiripan frame berurutan t vs t+1)
    consec_mads: List[float] = []
    consec_corrs: List[float] = []
    for (_, _), fps in sorted(files_by_folder.items()):
        if len(fps) < 2:
            continue
        step = max(1, (len(fps) - 1) // max(1, pair_limit))
        checked = 0
        for idx in range(0, len(fps) - 1, step):
            if checked >= pair_limit:
                break
            im1 = cv2.imread(str(fps[idx]), cv2.IMREAD_GRAYSCALE)
            im2 = cv2.imread(str(fps[idx + 1]), cv2.IMREAD_GRAYSCALE)
            if im1 is None or im2 is None or im1.shape != im2.shape:
                continue
            a = im1.astype(np.float32).ravel()
            b = im2.astype(np.float32).ravel()
            consec_mads.append(float(np.mean(np.abs(a - b))))
            if a.std() > 1e-6 and b.std() > 1e-6:
                corr = float(np.corrcoef(a, b)[0, 1])
                if not math.isnan(corr):
                    consec_corrs.append(corr)
            checked += 1

    # 5. Hitung statistik global & evaluasi hipotesis Tahap 1
    global_mean = pixel_sum / total_pixels if total_pixels > 0 else 0.0
    global_var = max(0.0, (pixel_sq_sum / total_pixels) - (global_mean ** 2)) if total_pixels > 0 else 0.0
    global_std = math.sqrt(global_var)

    # Kuantil intensitas dari histogram 256-bin
    cdf = np.cumsum(global_hist) / max(1, global_hist.sum())
    p05 = int(np.searchsorted(cdf, 0.05))
    p50 = int(np.searchsorted(cdf, 0.50))
    p95 = int(np.searchsorted(cdf, 0.95))

    low_blur_threshold = float(np.quantile(all_blur_values, low_blur_q)) if all_blur_values else 0.0
    low_blur_count = int(sum(1 for v in all_blur_values if v <= low_blur_threshold))

    # Ringkasan per kelas dan per subjek
    counts_per_class = {
        c: sum(subject_class_counts.get(s, {}).get(c, 0) for s in actual_subjects)
        for c in expected_classes
    }
    counts_per_subject = {
        s: sum(subject_class_counts.get(s, {}).values())
        for s in actual_subjects
    }
    folder_count_deviations = [
        {"subject": s, "class": c, "actual": cnt, "expected": exp_per_folder}
        for s, cmap in subject_class_counts.items()
        for c, cnt in cmap.items()
        if cnt != exp_per_folder
    ]

    # 6. Buat dan simpan visualisasi ke reports/figures/
    figures_dir.mkdir(parents=True, exist_ok=True)
    generated_figures: Dict[str, Optional[str]] = {}
    generated_figures["class_samples_grid"] = _plot_class_samples_grid(
        sample_paths_by_class,
        expected_classes,
        figures_dir / "eda_class_samples_grid.png",
    )
    generated_figures["subject_comparison"] = _plot_subject_comparison(
        sample_paths_by_subj_cls,
        actual_subjects,
        ["01_palm", "07_ok"],
        figures_dir / "eda_subject_comparison.png",
    )
    generated_figures["intensity_histogram"] = _plot_intensity_histogram(
        global_hist,
        mean_by_subject,
        figures_dir / "eda_intensity_histogram.png",
    )
    generated_figures["quality_blur_exposure"] = _plot_quality_blur_exposure(
        blur_by_class,
        overexp_by_class,
        expected_classes,
        figures_dir / "eda_quality_blur_exposure.png",
    )

    # Perbandingan khusus kelas statis vs moved (verifikasi hipotesis Tahap 1)
    static_vs_moved = {
        "01_palm_blur_mean": _compute_stats(blur_by_class.get("01_palm", []))["mean"],
        "08_palm_moved_blur_mean": _compute_stats(blur_by_class.get("08_palm_moved", []))["mean"],
        "03_fist_blur_mean": _compute_stats(blur_by_class.get("03_fist", []))["mean"],
        "04_fist_moved_blur_mean": _compute_stats(blur_by_class.get("04_fist_moved", []))["mean"],
    }

    summary: Dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_location": {
            "raw_dir": str(loc.raw_dir),
            "resolved_dataset_root": str(dataset_root),
            "nesting_relative_path": loc.nesting_path,
            "nested_folder_detected": loc.nesting_path != ".",
            "duplicate_roots_detected": [str(p) for p in loc.duplicate_roots],
            "ignored_non_subject_dirs_in_root": unexpected_root_dirs,
        },
        "structure_and_counts": {
            "total_image_files": len(file_records),
            "readable_image_files": len(file_records) - len(corrupt_files),
            "non_image_files_count": len(non_image_files),
            "non_image_files_sample": non_image_files[:20],
            "found_subjects": actual_subjects,
            "missing_subjects": [s for s in expected_subjects if s not in actual_subjects],
            "unexpected_class_folders": unexpected_class_folders,
            "missing_class_folders": missing_class_folders,
            "counts_per_subject": counts_per_subject,
            "counts_per_class": counts_per_class,
            "subject_x_class_matrix": subject_class_counts,
            "folder_count_deviations_from_200": folder_count_deviations,
            "is_perfectly_balanced": len(folder_count_deviations) == 0 and len(actual_subjects) == 10,
        },
        "integrity_checks": {
            "corrupt_or_unreadable_count": len(corrupt_files),
            "corrupt_or_unreadable_sample": corrupt_files[:20],
            "exact_duplicate_groups_count": len(duplicate_groups),
            "exact_duplicate_extra_files_count": duplicate_extra_count,
            "exact_duplicate_groups_sample": duplicate_groups[:10],
            "naming_anomalies_count": len(naming_anomalies),
            "naming_anomalies_sample": naming_anomalies[:20],
            "file_extensions_distribution": dict(extension_counter),
        },
        "image_properties": {
            "expected_resolution": f"{exp_w}x{exp_h}",
            "expected_channels": exp_ch,
            "resolution_distribution": dict(resolution_counter),
            "channel_distribution": {str(k): v for k, v in channel_counter.items()},
            "pil_mode_distribution": dict(mode_counter),
            "bit_depth_distribution": dict(bit_depth_counter),
            "all_match_expected_640x240_1ch": (
                list(resolution_counter.keys()) == [f"{exp_w}x{exp_h}"]
                and list(channel_counter.keys()) == [exp_ch]
            ),
            "pixel_intensity_global": {
                "mean": _safe_float(global_mean),
                "std": _safe_float(global_std),
                "min": global_min,
                "p05": p05,
                "median_p50": p50,
                "p95": p95,
                "max": global_max,
                "dark_background_pixel_ratio_le_15": _safe_float(
                    float(global_hist[:16].sum()) / max(1, int(global_hist.sum()))
                ),
            },
        },
        "quality_and_stage1_hypotheses": {
            "motion_blur_laplacian_variance_global": _compute_stats(all_blur_values),
            "motion_blur_low_sharpness_p05_threshold": _safe_float(low_blur_threshold),
            "motion_blur_low_sharpness_frame_count": low_blur_count,
            "motion_blur_per_class": {c: _compute_stats(blur_by_class[c]) for c in expected_classes if c in blur_by_class},
            "static_vs_moved_blur_comparison": static_vs_moved,
            "overexposure_check": {
                "pixel_threshold": oe_thresh,
                "area_ratio_flag": oe_area_flag,
                "flagged_frames_count": len(overexposed_frames),
                "flagged_frames_sample": overexposed_frames[:20],
                "mean_overexposed_ratio_per_class": {
                    c: _safe_float(float(np.mean(overexp_by_class[c])))
                    for c in expected_classes
                    if c in overexp_by_class
                },
            },
            "dark_frames_check": {
                "mean_intensity_threshold": dark_thresh,
                "flagged_frames_count": len(dark_frames),
                "flagged_frames_sample": dark_frames[:20],
            },
            "inter_subject_variation": {
                s: {
                    "intensity_mean_stats": _compute_stats(mean_by_subject[s]),
                    "blur_laplacian_stats": _compute_stats(blur_by_subject[s]),
                    "foreground_coverage_gt30_mean": _safe_float(
                        float(np.mean(fg_coverage_by_subject[s])) if fg_coverage_by_subject[s] else 0.0
                    ),
                }
                for s in actual_subjects
            },
            "temporal_redundancy_consecutive_frames": {
                "sampled_pairs_count": len(consec_mads),
                "mean_abs_pixel_diff": _compute_stats(consec_mads),
                "pearson_correlation": _compute_stats(consec_corrs),
            },
        },
        "generated_figures": generated_figures,
    }

    summary_json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n[OK] EDA selesai! Ringkasan JSON disimpan ke: {summary_json_path}")
    print(f"[OK] Visualisasi disimpan ke: {figures_dir}")
    print(
        f"[RINGKASAN] Total gambar: {summary['structure_and_counts']['total_image_files']} | "
        f"Korup: {summary['integrity_checks']['corrupt_or_unreadable_count']} | "
        f"Duplikat eksak: {summary['integrity_checks']['exact_duplicate_extra_files_count']} | "
        f"Anomali nama: {summary['integrity_checks']['naming_anomalies_count']}"
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Exploratory Data Analysis (EDA) empiris untuk dataset LeapGestRecog."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Jalur file konfigurasi YAML EDA (default: configs/eda.yaml).",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=None,
        help="Override direktori dataset mentah LeapGestRecog.",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=None,
        help="Override direktori keluaran grafik EDA.",
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=None,
        help="Override jalur berkas keluaran eda_summary.json.",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Nonaktifkan progress bar tqdm.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_eda_config(args.config)

    raw_dir = args.raw_dir if args.raw_dir is not None else PROJECT_ROOT / cfg["dataset"]["raw_dir"]
    figures_dir = args.figures_dir if args.figures_dir is not None else PROJECT_ROOT / cfg["outputs"]["figures_dir"]
    summary_json = args.summary_json if args.summary_json is not None else PROJECT_ROOT / cfg["outputs"]["summary_json"]

    try:
        run_eda(
            raw_dir=raw_dir,
            figures_dir=figures_dir,
            summary_json_path=summary_json,
            config=cfg,
            show_progress=not args.no_progress,
        )
        return 0
    except FileNotFoundError:
        return 1


if __name__ == "__main__":
    sys.exit(main())
