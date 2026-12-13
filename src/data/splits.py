"""Pembuatan Subject-Independent Split (anti data leakage) dan statistik normalisasi train.

Tahap 3 Proyek Real-Time Hand Gesture Recognition (PyTorch CNN).
- Memindai dataset dari root folder yang valid (mengacu pada eda_summary.json bila ada,
  atau mendeteksi otomatis via resolve_dataset_root) tanpa duplikasi nested folder.
- Menyaring file korup yang teridentifikasi pada EDA (jika ada).
- Membagi dataset secara ketat berdasarkan ID subjek:
    train : 00..06
    val   : 07
    test  : 08..09
- Menyimpan manifest CSV ke data/splits/{train,val,test}.csv.
- Menghitung mean & std normalisasi HANYA dari train.csv dan menyimpannya ke
  data/processed/train_norm_stats.json.

Penggunaan:
    python src/data/splits.py --config configs/baseline_nir.yaml
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.download_leapgestrecog import (  # noqa: E402
    print_manual_instructions,
    resolve_dataset_root,
)
from src.data.transforms import apply_resize_strategy  # noqa: E402
from src.utils.config import load_yaml_config, resolve_project_path  # noqa: E402

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
SPLIT_COLUMNS = ["filepath", "subject_id", "class_name", "class_id"]


def _load_eda_context(eda_summary_path: Path) -> Tuple[Optional[Path], Set[str]]:
    """Membaca root folder ter-resolve dan daftar berkas korup dari eda_summary.json (jika ada)."""
    if not eda_summary_path.is_file():
        return None, set()

    with open(eda_summary_path, "r", encoding="utf-8") as f:
        eda = json.load(f)

    resolved_root: Optional[Path] = None
    loc_root = eda.get("dataset_location", {}).get("resolved_dataset_root")
    if loc_root:
        candidate = Path(loc_root)
        if candidate.is_dir():
            resolved_root = candidate

    corrupt_rel_paths: Set[str] = set()
    for item in eda.get("integrity_checks", {}).get("corrupt_or_unreadable_sample", []):
        if isinstance(item, dict) and item.get("path"):
            corrupt_rel_paths.add(str(item["path"]).replace("\\", "/"))

    return resolved_root, corrupt_rel_paths


def validate_subject_disjoint(
    train_subjects: Iterable[str],
    val_subjects: Iterable[str],
    test_subjects: Iterable[str],
) -> None:
    """Memastikan tidak ada satu pun subject_id yang beririsan antar-split."""
    tr = set(train_subjects)
    va = set(val_subjects)
    te = set(test_subjects)

    if tr & va:
        raise ValueError(f"Data leakage terdeteksi! Irisan train & val: {sorted(tr & va)}")
    if tr & te:
        raise ValueError(f"Data leakage terdeteksi! Irisan train & test: {sorted(tr & te)}")
    if va & te:
        raise ValueError(f"Data leakage terdeteksi! Irisan val & test: {sorted(va & te)}")
    if not tr or not va or not te:
        raise ValueError("Seluruh split (train, val, test) wajib memiliki minimal satu subject_id.")


def _to_project_rel_posix(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def collect_records_from_root(
    dataset_root: Path,
    class_names: List[str],
    allowed_subjects: Set[str],
    corrupt_rel_paths: Optional[Set[str]] = None,
    verify_readable: bool = False,
) -> Tuple[List[Dict[str, Any]], int]:
    """Memindai berkas gambar dari dataset_root untuk subjek dan kelas yang diizinkan."""
    corrupt_set = corrupt_rel_paths or set()
    class_to_id = {name: idx for idx, name in enumerate(class_names)}
    records: List[Dict[str, Any]] = []
    seen_paths: Set[str] = set()
    skipped_corrupt = 0

    for subj in sorted(allowed_subjects):
        subj_dir = dataset_root / subj
        if not subj_dir.is_dir():
            raise FileNotFoundError(f"Folder subjek '{subj}' tidak ditemukan di {dataset_root}")

        for cls_name in class_names:
            cls_dir = subj_dir / cls_name
            if not cls_dir.is_dir():
                raise FileNotFoundError(f"Folder kelas '{cls_name}' tidak ditemukan di {subj_dir}")

            for fp in sorted(cls_dir.iterdir()):
                if not fp.is_file() or fp.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue

                rel_from_root = fp.relative_to(dataset_root).as_posix()
                if rel_from_root in corrupt_set:
                    skipped_corrupt += 1
                    continue

                if verify_readable:
                    probe = cv2.imread(str(fp), cv2.IMREAD_UNCHANGED)
                    if probe is None or probe.size == 0:
                        skipped_corrupt += 1
                        continue

                rel_proj = _to_project_rel_posix(fp)
                if rel_proj in seen_paths:
                    continue
                seen_paths.add(rel_proj)

                records.append(
                    {
                        "filepath": rel_proj,
                        "subject_id": str(subj),
                        "class_name": cls_name,
                        "class_id": int(class_to_id[cls_name]),
                    }
                )

    return records, skipped_corrupt


def compute_train_norm_stats(
    train_df: pd.DataFrame,
    input_height: int,
    input_width: int,
    resize_strategy: str = "tight_square_crop",
    pad_value: int = 0,
    crop_margin_ratio: float = 0.16,
    channels: int = 1,
    show_progress: bool = True,
) -> Dict[str, Any]:
    """Menghitung mean & std piksel (skala [0, 1]) HANYA dari data train.csv."""
    if train_df.empty:
        raise ValueError("train_df kosong; tidak dapat menghitung statistik normalisasi.")

    proc_sum = np.zeros(channels, dtype=np.float64)
    proc_sq_sum = np.zeros(channels, dtype=np.float64)
    proc_count = 0

    raw_sum = np.zeros(channels, dtype=np.float64)
    raw_sq_sum = np.zeros(channels, dtype=np.float64)
    raw_count = 0

    iterator = tqdm(
        train_df["filepath"].tolist(),
        desc="Hitung mean/std (TRAIN ONLY)",
        unit="img",
        disable=not show_progress,
    )
    for rel_fp in iterator:
        abs_fp = resolve_project_path(rel_fp)
        if channels == 1:
            img = cv2.imread(str(abs_fp), cv2.IMREAD_GRAYSCALE)
        else:
            img = cv2.imread(str(abs_fp), cv2.IMREAD_COLOR)
            if img is not None:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        if img is None:
            raise RuntimeError(f"Gagal membaca gambar latih saat hitung normalisasi: {abs_fp}")

        # Statistik mentah [0, 1]
        raw_arr = img.astype(np.float64) / 255.0
        if raw_arr.ndim == 2:
            raw_arr = raw_arr[..., None]
        raw_sum += raw_arr.sum(axis=(0, 1))
        raw_sq_sum += np.square(raw_arr).sum(axis=(0, 1))
        raw_count += int(raw_arr.shape[0] * raw_arr.shape[1])

        # Statistik setelah strategi resize/tight_crop [0, 1] (selaras dengan pipeline transform)
        resized = apply_resize_strategy(
            img,
            target_height=input_height,
            target_width=input_width,
            strategy=resize_strategy,
            pad_value=pad_value,
            crop_margin_ratio=crop_margin_ratio,
        )
        proc_arr = resized.astype(np.float64) / 255.0
        if proc_arr.ndim == 2:
            proc_arr = proc_arr[..., None]
        proc_sum += proc_arr.sum(axis=(0, 1))
        proc_sq_sum += np.square(proc_arr).sum(axis=(0, 1))
        proc_count += int(proc_arr.shape[0] * proc_arr.shape[1])

    proc_mean = proc_sum / proc_count
    proc_var = np.maximum(1e-12, (proc_sq_sum / proc_count) - np.square(proc_mean))
    proc_std = np.sqrt(proc_var)

    raw_mean = raw_sum / raw_count
    raw_var = np.maximum(1e-12, (raw_sq_sum / raw_count) - np.square(raw_mean))
    raw_std = np.sqrt(raw_var)

    train_subjects = sorted(train_df["subject_id"].astype(str).unique().tolist())

    return {
        "computed_at_utc": datetime.now(timezone.utc).isoformat(),
        "computed_from": "train.csv ONLY (subject-independent)",
        "train_subjects": train_subjects,
        "train_sample_count": int(len(train_df)),
        "channels": int(channels),
        "resize_strategy": resize_strategy,
        "input_height": int(input_height),
        "input_width": int(input_width),
        "pad_value": int(pad_value),
        "mean": [round(float(m), 6) for m in proc_mean],
        "std": [round(float(s), 6) for s in proc_std],
        "raw_mean_0_1": [round(float(m), 6) for m in raw_mean],
        "raw_std_0_1": [round(float(s), 6) for s in raw_std],
    }


def generate_subject_splits(
    cfg: Dict[str, Any],
    show_progress: bool = True,
) -> Dict[str, Any]:
    """Menjalankan seluruh alur pembuatan subject-independent split + statistik train."""
    ds_cfg = cfg["dataset"]
    sp_cfg = cfg["splits"]
    pp_cfg = cfg["preprocessing"]

    raw_dir = resolve_project_path(ds_cfg["raw_dir"])
    eda_summary_path = resolve_project_path(ds_cfg["eda_summary_path"])
    splits_dir = resolve_project_path(ds_cfg["splits_dir"])
    norm_stats_path = resolve_project_path(ds_cfg["norm_stats_path"])
    class_names: List[str] = list(ds_cfg["class_names"])

    train_subjects = [str(s) for s in sp_cfg["train_subjects"]]
    val_subjects = [str(s) for s in sp_cfg["val_subjects"]]
    test_subjects = [str(s) for s in sp_cfg["test_subjects"]]
    validate_subject_disjoint(train_subjects, val_subjects, test_subjects)

    # Prioritaskan root folder ter-resolve dari EDA empiris bila tersedia
    eda_root, eda_corrupt = _load_eda_context(eda_summary_path)
    if eda_root is not None:
        dataset_root = eda_root
        root_source = f"eda_summary.json ({eda_summary_path.name})"
    else:
        loc = resolve_dataset_root(raw_dir)
        if not loc.found or loc.dataset_root is None:
            print(f"[ERROR] Dataset LeapGestRecog belum ditemukan di: {raw_dir}")
            print_manual_instructions(raw_dir)
            raise FileNotFoundError(f"Dataset LeapGestRecog belum tersedia di {raw_dir}")
        dataset_root = loc.dataset_root
        root_source = "resolve_dataset_root()"

    exclude_corrupt = eda_corrupt if sp_cfg.get("exclude_corrupt_from_eda", True) else set()
    print(f"[INFO] Root dataset digunakan : {dataset_root} (sumber: {root_source})")
    print(f"[INFO] Daftar file korup EDA  : {len(exclude_corrupt)} file")

    splits_map = {
        "train": set(train_subjects),
        "val": set(val_subjects),
        "test": set(test_subjects),
    }

    splits_dir.mkdir(parents=True, exist_ok=True)
    dfs: Dict[str, pd.DataFrame] = {}
    skipped_summary: Dict[str, int] = {}

    for split_name, subj_set in splits_map.items():
        records, skipped = collect_records_from_root(
            dataset_root=dataset_root,
            class_names=class_names,
            allowed_subjects=subj_set,
            corrupt_rel_paths=exclude_corrupt,
            verify_readable=False,
        )
        df = pd.DataFrame(records, columns=SPLIT_COLUMNS)
        out_csv = splits_dir / f"{split_name}.csv"
        df.to_csv(out_csv, index=False, encoding="utf-8")
        dfs[split_name] = df
        skipped_summary[split_name] = skipped
        print(
            f"[OK] {split_name:5s}.csv -> {len(df):5d} sampel | "
            f"subjek: {sorted(subj_set)} | dilewati (korup): {skipped}"
        )

    # Hitung mean & std HANYA dari train.csv
    norm_stats = compute_train_norm_stats(
        train_df=dfs["train"],
        input_height=int(pp_cfg["input_height"]),
        input_width=int(pp_cfg["input_width"]),
        resize_strategy=str(pp_cfg["resize_strategy"]),
        pad_value=int(pp_cfg.get("pad_value", 0)),
        crop_margin_ratio=float(pp_cfg.get("crop_margin_ratio", 0.16)),
        channels=int(ds_cfg.get("channels", 1)),
        show_progress=show_progress,
    )

    norm_stats_path.parent.mkdir(parents=True, exist_ok=True)
    with open(norm_stats_path, "w", encoding="utf-8") as f:
        json.dump(norm_stats, f, indent=2, ensure_ascii=False)

    print(f"[OK] Statistik normalisasi TRAIN disimpan ke: {norm_stats_path}")
    print(
        f"     mean={norm_stats['mean']}, std={norm_stats['std']} "
        f"(strategi: {norm_stats['resize_strategy']} {norm_stats['input_width']}x{norm_stats['input_height']})"
    )

    return {
        "dataset_root": str(dataset_root),
        "counts": {k: int(len(v)) for k, v in dfs.items()},
        "skipped_corrupt": skipped_summary,
        "norm_stats": norm_stats,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Membuat subject-independent split (train/val/test CSV) & statistik normalisasi train."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/baseline_nir.yaml"),
        help="Jalur file konfigurasi YAML (default: configs/baseline_nir.yaml).",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Nonaktifkan progress bar tqdm.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_yaml_config(args.config)
    try:
        generate_subject_splits(cfg, show_progress=not args.no_progress)
        return 0
    except FileNotFoundError:
        return 1


if __name__ == "__main__":
    sys.exit(main())
