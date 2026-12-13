"""Penghalusan temporal (Temporal Smoothing) probabilitas prediksi antar-frame.

Optimasi Tahap 5:
- Respons lebih sigap saat transisi gesture (default window=4, ema_alpha=0.60).
- Deteksi pergantian kelas cepat: jika argmax frame baru berkeyakinan tinggi namun berbeda
  dari EMA lama, bobot adaptif membantu label berpindah tanpa terasa lamban/stuck.
- Mendukung reset manual (tombol 'c' di aplikasi webcam) maupun reset otomatis saat standby.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from typing import Deque, Optional

import numpy as np


@dataclass
class SmoothedPrediction:
    """Hasil prediksi yang telah dihaluskan dan disaring oleh confidence threshold."""

    class_id: Optional[int]
    confidence: float
    is_confident: bool
    smoothed_probs: np.ndarray


class TemporalSmoothingFilter:
    """Filter temporal responsif berbasis EMA atau Majority Voting."""

    def __init__(
        self,
        num_classes: int = 10,
        method: str = "ema",
        window_size: int = 4,
        ema_alpha: float = 0.60,
        confidence_threshold: float = 0.60,
        standby_reset_frames: int = 2,
    ) -> None:
        self.num_classes = int(num_classes)
        self.method = str(method).lower()
        self.window_size = max(1, int(window_size))
        self.ema_alpha = float(np.clip(ema_alpha, 0.05, 1.0))
        self.confidence_threshold = float(confidence_threshold)
        self.standby_reset_frames = max(1, int(standby_reset_frames))

        if self.method not in {"ema", "majority"}:
            raise ValueError(f"Metode smoothing tidak didukung: '{self.method}'. Pilih 'ema' atau 'majority'.")

        self._prob_window: Deque[np.ndarray] = deque(maxlen=self.window_size)
        self._ema_probs: Optional[np.ndarray] = None
        self._empty_streak = 0

    def reset(self) -> None:
        """Mengatur ulang riwayat probabilitas (manual via tombol 'c' atau saat standby)."""
        self._prob_window.clear()
        self._ema_probs = None
        self._empty_streak = 0

    def update_no_hand(self) -> SmoothedPrediction:
        """Dipanggil saat tidak ada tangan terdeteksi pada frame saat ini."""
        self._empty_streak += 1
        if self._empty_streak >= self.standby_reset_frames:
            self.reset()
        return SmoothedPrediction(
            class_id=None,
            confidence=0.0,
            is_confident=False,
            smoothed_probs=np.zeros(self.num_classes, dtype=np.float32),
        )

    def update(self, probs: np.ndarray) -> SmoothedPrediction:
        """Memasukkan vektor probabilitas softmax frame baru dan mengembalikan hasil halus."""
        self._empty_streak = 0
        p = np.asarray(probs, dtype=np.float32).reshape(-1)
        if p.shape[0] != self.num_classes:
            raise ValueError(f"Panjang vektor probabilitas ({p.shape[0]}) != num_classes ({self.num_classes}).")

        self._prob_window.append(p)

        if self.method == "ema":
            if self._ema_probs is None:
                self._ema_probs = p.copy()
            else:
                # Percepat respons jika kelas dominan berubah dengan keyakinan kuat
                prev_top = int(np.argmax(self._ema_probs))
                curr_top = int(np.argmax(p))
                alpha = min(0.85, self.ema_alpha + 0.15) if (curr_top != prev_top and float(p[curr_top]) >= 0.70) else self.ema_alpha
                self._ema_probs = alpha * p + (1.0 - alpha) * self._ema_probs

            win_mean = np.mean(np.stack(self._prob_window, axis=0), axis=0)
            smoothed = 0.70 * self._ema_probs + 0.30 * win_mean
            pred_id = int(np.argmax(smoothed))
            conf = float(smoothed[pred_id])
        else:
            stacked = np.stack(self._prob_window, axis=0)
            votes = [int(np.argmax(row)) for row in stacked]
            pred_id = Counter(votes).most_common(1)[0][0]
            smoothed = np.mean(stacked, axis=0)
            conf = float(smoothed[pred_id])

        is_conf = conf >= self.confidence_threshold
        return SmoothedPrediction(
            class_id=pred_id if is_conf else None,
            confidence=conf,
            is_confident=is_conf,
            smoothed_probs=smoothed.astype(np.float32),
        )
