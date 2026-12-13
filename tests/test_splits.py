"""Unit test otomatis untuk Subject-Independent Split & anti data leakage."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.data.splits import SPLIT_COLUMNS, validate_subject_disjoint
from src.utils.config import PROJECT_ROOT, load_yaml_config, resolve_project_path

CFG = load_yaml_config(PROJECT_ROOT / "configs" / "baseline_nir.yaml")
SPLITS_DIR = resolve_project_path(CFG["dataset"]["splits_dir"])
NORM_STATS_PATH = resolve_project_path(CFG["dataset"]["norm_stats_path"])
EXPECTED_CLASSES = set(CFG["dataset"]["class_names"])


def _load_split_dfs():
    dfs = {}
    for name in ("train", "val", "test"):
        csv_path = SPLITS_DIR / f"{name}.csv"
        assert csv_path.is_file(), (
            f"File manifest split tidak ditemukan: {csv_path}. "
            "Jalankan 'python src/data/splits.py' terlebih dahulu."
        )
        df = pd.read_csv(csv_path, dtype={"subject_id": str, "class_name": str})
        assert list(df.columns) == SPLIT_COLUMNS
        assert len(df) > 0, f"Split {name} tidak boleh kosong."
        dfs[name] = df
    return dfs


def test_validate_subject_disjoint_detects_leakage():
    """Memastikan validator subject-disjoint melempar error jika ada irisan subjek."""
    validate_subject_disjoint(["00", "01"], ["02"], ["03", "04"])
    with pytest.raises(ValueError, match="Data leakage"):
        validate_subject_disjoint(["00", "01"], ["01"], ["02"])
    with pytest.raises(ValueError, match="Data leakage"):
        validate_subject_disjoint(["00", "01"], ["02"], ["00", "03"])
    with pytest.raises(ValueError, match="Data leakage"):
        validate_subject_disjoint(["00"], ["01", "02"], ["02", "03"])


def test_zero_subject_overlap_across_splits():
    """(a) Verifikasi nol irisan subject_id antara train, val, dan test."""
    dfs = _load_split_dfs()
    tr_subj = set(dfs["train"]["subject_id"].unique())
    va_subj = set(dfs["val"]["subject_id"].unique())
    te_subj = set(dfs["test"]["subject_id"].unique())

    assert len(tr_subj & va_subj) == 0, f"Kebocoran subjek train & val: {tr_subj & va_subj}"
    assert len(tr_subj & te_subj) == 0, f"Kebocoran subjek train & test: {tr_subj & te_subj}"
    assert len(va_subj & te_subj) == 0, f"Kebocoran subjek val & test: {va_subj & te_subj}"

    assert tr_subj == set(CFG["splits"]["train_subjects"])
    assert va_subj == set(CFG["splits"]["val_subjects"])
    assert te_subj == set(CFG["splits"]["test_subjects"])


def test_all_nine_classes_present_and_balanced_in_each_split():
    """(b) Verifikasi tepat 9 kelas hadir seimbang di tiap split dan ZERO 10_down."""
    dfs = _load_split_dfs()
    assert len(EXPECTED_CLASSES) == 9
    assert "10_down" not in EXPECTED_CLASSES
    expected_ids = set(range(9))

    for split_name, df in dfs.items():
        actual_classes = set(df["class_name"].unique())
        actual_ids = set(df["class_id"].astype(int).unique())
        assert "10_down" not in actual_classes, f"Kelas 10_down masih ditemukan pada {split_name}!"
        assert actual_classes == EXPECTED_CLASSES, f"Kelas tidak lengkap pada {split_name}: {actual_classes}"
        assert actual_ids == expected_ids, f"class_id tidak lengkap pada {split_name}: {actual_ids}"

        counts = df["class_name"].value_counts()
        # Toleransi sangat kecil hanya jika ada file korup yang tersaring; pada data bersih harus sama persis
        max_c, min_c = int(counts.max()), int(counts.min())
        assert (max_c - min_c) <= max(1, int(0.01 * max_c)), (
            f"Distribusi kelas tidak seimbang pada {split_name}: min={min_c}, max={max_c}"
        )


def test_no_duplicate_filepaths_within_or_across_splits():
    """(c) Verifikasi tidak ada filepath duplikat di dalam maupun lintas split."""
    dfs = _load_split_dfs()
    all_paths = []
    for split_name, df in dfs.items():
        paths = df["filepath"].tolist()
        assert len(paths) == len(set(paths)), f"Terdapat filepath duplikat di dalam {split_name}.csv"
        all_paths.extend(paths)

    assert len(all_paths) == len(set(all_paths)), "Terdapat filepath duplikat lintas split!"


def test_train_norm_stats_computed_strictly_from_train():
    """Verifikasi berkas statistik normalisasi ada, valid, dan berasal hanya dari subjek train."""
    assert NORM_STATS_PATH.is_file(), f"File normalisasi tidak ditemukan: {NORM_STATS_PATH}"
    with open(NORM_STATS_PATH, "r", encoding="utf-8") as f:
        stats = json.load(f)

    dfs = _load_split_dfs()
    assert stats["train_subjects"] == sorted(CFG["splits"]["train_subjects"])
    assert int(stats["train_sample_count"]) == len(dfs["train"])
    assert len(stats["mean"]) == int(CFG["dataset"]["channels"])
    assert len(stats["std"]) == int(CFG["dataset"]["channels"])
    assert all(0.0 <= m <= 1.0 for m in stats["mean"])
    assert all(s > 0.0 for s in stats["std"])
