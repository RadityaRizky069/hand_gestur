"""Utilitas penentuan random seed secara deterministik untuk reprodusibilitas eksperimen."""

from __future__ import annotations

import os
import random

import numpy as np


def seed_everything(seed: int = 42, deterministic_cudnn: bool = True) -> None:
    """Menetapkan seed global pada Python, NumPy, dan PyTorch (CPU & CUDA).

    Args:
        seed: Bilangan bulat seed acak (default: 42).
        deterministic_cudnn: Jika True, mengaktifkan mode deterministik cuDNN
            (mengorbankan sedikit kecepatan demi reprodusibilitas).
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)

        if deterministic_cudnn:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        # Memungkinkan pemakaian seed_everything pada lingkungan minimal tanpa torch
        pass
