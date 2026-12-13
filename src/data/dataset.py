"""PyTorch Dataset dan helper DataLoader untuk dataset LeapGestRecog.

Tahap 3 Proyek Real-Time Hand Gesture Recognition (PyTorch CNN).
Modul ini hanya menyediakan antarmuka pemuatan data dan tidak berisi definisi
model CNN maupun loop pelatihan.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from src.data.transforms import build_eval_transform, build_train_transform
from src.utils.config import PROJECT_ROOT, resolve_project_path


class LeapGestRecogDataset(Dataset):
    """PyTorch Dataset untuk manifest split LeapGestRecog (train.csv / val.csv / test.csv)."""

    def __init__(
        self,
        csv_path: str | Path,
        transform: Optional[Callable[[np.ndarray], torch.Tensor]] = None,
        channels: int = 1,
        root_dir: str | Path = PROJECT_ROOT,
        return_metadata: bool = False,
    ) -> None:
        self.csv_path = Path(csv_path)
        if not self.csv_path.is_file():
            raise FileNotFoundError(f"File manifest split tidak ditemukan: {self.csv_path}")

        self.df = pd.read_csv(self.csv_path, dtype={"subject_id": str, "class_name": str})
        required_cols = {"filepath", "subject_id", "class_name", "class_id"}
        missing = required_cols - set(self.df.columns)
        if missing:
            raise ValueError(f"Kolom wajib tidak ditemukan pada {self.csv_path}: {sorted(missing)}")

        self.transform = transform
        self.channels = int(channels)
        self.root_dir = Path(root_dir)
        self.return_metadata = bool(return_metadata)

    def __len__(self) -> int:
        return int(len(self.df))

    def _resolve_image_path(self, raw_filepath: str) -> Path:
        p = Path(raw_filepath)
        return p if p.is_absolute() else (self.root_dir / p)

    def _read_image(self, img_path: Path) -> np.ndarray:
        if not img_path.is_file():
            raise FileNotFoundError(f"Berkas gambar tidak ditemukan: {img_path}")
        if self.channels == 1:
            img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        elif self.channels == 3:
            img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if img is not None:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        else:
            raise ValueError(f"Jumlah kanal tidak didukung: {self.channels}. Gunakan 1 atau 3.")

        if img is None:
            raise RuntimeError(f"Gagal membaca berkas gambar: {img_path}")
        return img

    def __getitem__(self, idx: int) -> Tuple[Any, ...]:
        row = self.df.iloc[idx]
        img_path = self._resolve_image_path(str(row["filepath"]))
        img = self._read_image(img_path)
        label = int(row["class_id"])

        if self.transform is not None:
            tensor = self.transform(img)
        else:
            arr = img.astype(np.float32) / 255.0
            if arr.ndim == 2:
                arr = arr[None, :, :]
            else:
                arr = np.transpose(arr, (2, 0, 1))
            tensor = torch.from_numpy(np.ascontiguousarray(arr)).to(dtype=torch.float32)

        if self.return_metadata:
            meta = {
                "filepath": str(row["filepath"]),
                "subject_id": str(row["subject_id"]),
                "class_name": str(row["class_name"]),
            }
            return tensor, label, meta

        return tensor, label


def _seed_worker(worker_id: int) -> None:
    """Menetapkan seed deterministik untuk setiap worker DataLoader."""
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def create_dataloaders(
    cfg: Dict[str, Any],
    norm_stats: Optional[Dict[str, Any]] = None,
    return_metadata: bool = False,
) -> Dict[str, DataLoader]:
    """Membuat kamus DataLoader PyTorch untuk split train, val, dan test."""
    ds_cfg = cfg["dataset"]
    dl_cfg = cfg.get("dataloader", {})
    exp_cfg = cfg.get("experiment", {})

    splits_dir = resolve_project_path(ds_cfg["splits_dir"])
    channels = int(ds_cfg.get("channels", 1))
    tr_cfg = cfg.get("training", {})
    batch_size = int(tr_cfg.get("batch_size", dl_cfg.get("batch_size", 64)))
    num_workers = int(dl_cfg.get("num_workers", 2))
    pin_memory = bool(dl_cfg.get("pin_memory", True)) and torch.cuda.is_available()
    drop_last_train = bool(dl_cfg.get("drop_last_train", False))
    persistent = num_workers > 0
    seed = int(exp_cfg.get("seed", 42))

    train_tf = build_train_transform(cfg, norm_stats=norm_stats, project_root=PROJECT_ROOT)
    eval_tf = build_eval_transform(cfg, norm_stats=norm_stats, project_root=PROJECT_ROOT)

    train_ds = LeapGestRecogDataset(
        csv_path=splits_dir / "train.csv",
        transform=train_tf,
        channels=channels,
        root_dir=PROJECT_ROOT,
        return_metadata=return_metadata,
    )
    val_ds = LeapGestRecogDataset(
        csv_path=splits_dir / "val.csv",
        transform=eval_tf,
        channels=channels,
        root_dir=PROJECT_ROOT,
        return_metadata=return_metadata,
    )
    test_ds = LeapGestRecogDataset(
        csv_path=splits_dir / "test.csv",
        transform=eval_tf,
        channels=channels,
        root_dir=PROJECT_ROOT,
        return_metadata=return_metadata,
    )

    g = torch.Generator()
    g.manual_seed(seed)

    return {
        "train": DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=drop_last_train,
            persistent_workers=persistent,
            worker_init_fn=_seed_worker,
            generator=g,
        ),
        "val": DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=False,
            persistent_workers=persistent,
        ),
        "test": DataLoader(
            test_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=False,
            persistent_workers=persistent,
        ),
    }
