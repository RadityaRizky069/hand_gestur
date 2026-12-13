"""Single Source of Truth untuk definisi 9 kelas gesture dan validasi konsistensi label.

Memuat `configs/labels_9class.yaml` agar seluruh modul (dataset split, training,
evaluasi, aplikasi webcam real-time, dan media controller) memakai urutan indeks,
nama kelas, serta pemetaan aksi yang 100% identik dan bebas dari `10_down`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence

from src.utils.config import PROJECT_ROOT, load_yaml_config

DEFAULT_LABELS_CONFIG_PATH = PROJECT_ROOT / "configs" / "labels_9class.yaml"
EXCLUDED_CLASSES = ("10_down",)


def load_label_spec(config_path: str | Path = DEFAULT_LABELS_CONFIG_PATH) -> Dict[str, Any]:
    """Memuat dan memvalidasi spesifikasi label kanonik 9 kelas."""
    spec = load_yaml_config(config_path)
    classes = spec.get("classes", [])
    if not isinstance(classes, list) or len(classes) != 9:
        raise ValueError(f"Spesifikasi label harus memiliki tepat 9 kelas, ditemukan: {len(classes)}")

    seen_ids = set()
    seen_names = set()
    for expected_idx, item in enumerate(classes):
        cid = int(item["id"])
        cname = str(item["name"])
        if cid != expected_idx:
            raise ValueError(f"Urutan id label tidak konsisten: indeks {expected_idx} memiliki id={cid}")
        if cname in EXCLUDED_CLASSES:
            raise ValueError(f"Kelas terlarang '{cname}' ditemukan pada konfigurasi label!")
        if cid in seen_ids or cname in seen_names:
            raise ValueError(f"Duplikasi label terdeteksi pada id={cid}, name={cname}")
        seen_ids.add(cid)
        seen_names.add(cname)

    return spec


def get_class_names(config_path: str | Path = DEFAULT_LABELS_CONFIG_PATH) -> List[str]:
    """Mengembalikan daftar 9 nama kelas berurutan sesuai indeks 0..8."""
    spec = load_label_spec(config_path)
    return [str(c["name"]) for c in spec["classes"]]


def get_class_to_idx(config_path: str | Path = DEFAULT_LABELS_CONFIG_PATH) -> Dict[str, int]:
    """Mengembalikan pemetaan nama kelas -> indeks integer (0..8)."""
    return {name: idx for idx, name in enumerate(get_class_names(config_path))}


def get_idx_to_class(config_path: str | Path = DEFAULT_LABELS_CONFIG_PATH) -> Dict[int, str]:
    """Mengembalikan pemetaan indeks integer (0..8) -> nama kelas."""
    return {idx: name for idx, name in enumerate(get_class_names(config_path))}


def get_action_map(config_path: str | Path = DEFAULT_LABELS_CONFIG_PATH) -> Dict[str, Dict[str, str]]:
    """Mengembalikan pemetaan kelas -> konfigurasi aksi media controller."""
    spec = load_label_spec(config_path)
    out: Dict[str, Dict[str, str]] = {}
    for item in spec["classes"]:
        act = item["action"]
        out[str(item["name"])] = {
            "type": str(act["type"]),
            "mode": str(act["mode"]),
            "label": str(act["label"]),
        }
    return out


def get_gesture_guide(config_path: str | Path = DEFAULT_LABELS_CONFIG_PATH) -> Dict[str, Dict[str, str]]:
    """Mengembalikan panduan UI sidebar yang 100% sinkron dengan action_map."""
    spec = load_label_spec(config_path)
    out: Dict[str, Dict[str, str]] = {}
    for item in spec["classes"]:
        out[str(item["name"])] = {
            "action": str(item["action"]["label"]),
            "description": str(item["description"]),
        }
    return out


def validate_class_names(
    names: Sequence[str],
    config_path: str | Path = DEFAULT_LABELS_CONFIG_PATH,
) -> List[str]:
    """Memastikan urutan nama kelas 100% cocok dengan sumber label kanonik 9 kelas."""
    canonical = get_class_names(config_path)
    actual = [str(n) for n in names]
    if any(n in EXCLUDED_CLASSES for n in actual):
        raise ValueError(f"Kelas terlarang ditemukan dalam daftar kelas: {actual}")
    if actual != canonical:
        raise ValueError(
            f"Inkonsistensi label terdeteksi!\n  Aktual  : {actual}\n  Kanonik : {canonical}"
        )
    return canonical
