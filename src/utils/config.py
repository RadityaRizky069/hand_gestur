"""Utilitas pembacaan dan validasi berkas konfigurasi YAML proyek."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_yaml_config(config_path: str | Path) -> Dict[str, Any]:
    """Memuat berkas konfigurasi YAML dan mengembalikannya sebagai dictionary.

    Args:
        config_path: Jalur berkas YAML (absolut atau relatif terhadap root proyek).

    Returns:
        Dictionary isi konfigurasi YAML.

    Raises:
        FileNotFoundError: Jika berkas konfigurasi tidak ditemukan.
        ValueError: Jika isi YAML kosong atau bukan pemetaan (dict).
    """
    path = Path(config_path)
    if not path.is_absolute() and not path.exists():
        path = PROJECT_ROOT / path

    if not path.is_file():
        raise FileNotFoundError(f"File konfigurasi YAML tidak ditemukan: {path}")

    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if not isinstance(data, dict):
        raise ValueError(f"Isi konfigurasi YAML harus berupa mapping (dict): {path}")

    return data


def resolve_project_path(rel_or_abs: str | Path) -> Path:
    """Mengubah jalur relatif menjadi jalur absolut terhadap root proyek."""
    path = Path(rel_or_abs)
    return path if path.is_absolute() else (PROJECT_ROOT / path)
