"""Aplikasi Webcam Real-Time 30 FPS (Dioptimalkan) + Panel Panduan Gesture Sisi Kanan.

Optimasi Tahap 5:
1. `ThreadedCamera`: pembacaan frame webcam berjalan di background thread terpisah dengan
   backend `cv2.CAP_DSHOW` (Windows), format `MJPG`, resolusi 640x480, 30 FPS, dan
   `CAP_PROP_BUFFERSIZE = 1` agar I/O kamera tidak pernah memblokir loop inferensi.
2. `SidebarPanelRenderer`: panel panduan kanan di-pre-render 1 kali saat startup menjadi
   template gambar; tiap frame hanya menyalin template dan menggambar highlight aktif +
   mini confidence bar.
3. MediaPipe HandLandmarker berjalan pada frame downscaled 320px + masker latar hitam murni.
4. Dukungan otomatis model terkalibrasi (`best_webcam_calibrated.pt`) via `--weights` atau
   deteksi otomatis, indikator nama model di HUD, serta tombol `c` untuk reset filter manual.

Penggunaan:
    Jalankan aplikasi webcam (otomatis memilih model terkalibrasi jika tersedia):
        python src/inference/realtime_webcam.py --config configs/realtime_app.yaml
    Pilih checkpoint spesifik:
        python src/inference/realtime_webcam.py --weights models/checkpoints/best_baseline_cnn.pt
    Jalankan benchmark kecepatan inferensi:
        python src/inference/realtime_webcam.py --benchmark
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.transforms import build_eval_transform  # noqa: E402
from src.inference.action_controller import (  # noqa: E402
    ActionController,
    ActionStatus,
    build_action_controller_from_config,
)
from src.inference.hand_roi import (  # noqa: E402
    HAND_CONNECTIONS,
    HandROIDetection,
    HandROIDetector,
    apply_landmark_disambiguation,
)
from src.inference.temporal_filter import SmoothedPrediction, TemporalSmoothingFilter  # noqa: E402
from src.models.baseline_cnn import build_baseline_cnn_from_config  # noqa: E402
from src.utils.config import load_yaml_config, resolve_project_path  # noqa: E402
from src.utils.labels import get_gesture_guide, validate_class_names  # noqa: E402

# Palet warna BGR (OpenCV) tema gelap kontras tinggi
COLOR_BG_SIDEBAR = (32, 24, 20)
COLOR_HEADER_BG = (42, 32, 26)
COLOR_CARD_IDLE = (48, 38, 32)
COLOR_CARD_ACTIVE = (52, 92, 34)
COLOR_ACCENT_ACTIVE = (95, 225, 110)
COLOR_ACCENT_DANGER = (75, 80, 235)
COLOR_ACCENT_WARN = (60, 190, 245)
COLOR_ACCENT_BLUE = (240, 165, 65)
COLOR_TEXT_PRIMARY = (245, 247, 250)
COLOR_TEXT_MUTED = (170, 178, 190)
COLOR_BAR_BG = (72, 62, 56)


class ThreadedCamera:
    """Pembaca webcam non-blocking pada background thread dengan optimasi DSHOW + MJPG."""

    def __init__(
        self,
        device_index: int = 0,
        width: int = 640,
        height: int = 480,
        target_fps: int = 30,
        force_mjpg: bool = True,
        use_dshow_on_windows: bool = True,
        capture: Optional[Any] = None,
    ) -> None:
        self.device_index = int(device_index)
        self.width = int(width)
        self.height = int(height)
        self.target_fps = int(target_fps)
        self.force_mjpg = bool(force_mjpg)
        self.use_dshow_on_windows = bool(use_dshow_on_windows)

        self._cap = capture if capture is not None else self._open_capture()
        if not self._cap.isOpened():
            raise RuntimeError(f"Tidak dapat membuka webcam pada index {self.device_index}.")

        self._lock = threading.Lock()
        self._latest_frame: Optional[np.ndarray] = None
        self._frame_id: int = 0
        self._running = False
        self._thread: Optional[threading.Thread] = None

    def _open_capture(self) -> cv2.VideoCapture:
        cap: Optional[cv2.VideoCapture] = None
        if sys.platform == "win32" and self.use_dshow_on_windows:
            cap = cv2.VideoCapture(self.device_index, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap.release()
                cap = None

        if cap is None:
            cap = cv2.VideoCapture(self.device_index)

        if cap.isOpened():
            # Paksa MJPG dulu sebelum set resolusi & FPS agar webcam Windows tidak terkunci 15 FPS (YUY2)
            if self.force_mjpg:
                try:
                    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
                    cap.set(cv2.CAP_PROP_FOURCC, fourcc)
                except Exception:
                    pass
            try:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                cap.set(cv2.CAP_PROP_FPS, self.target_fps)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass
        return cap

    def start(self) -> "ThreadedCamera":
        """Memulai thread pembacaan frame kamera di latar belakang."""
        if self._running:
            return self
        self._running = True
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()
        return self

    def _reader_loop(self) -> None:
        while self._running:
            ok, frame = self._cap.read()
            if not ok or frame is None:
                time.sleep(0.002)
                continue
            with self._lock:
                self._latest_frame = frame
                self._frame_id += 1

    def read(self, copy: bool = True) -> Tuple[bool, Optional[np.ndarray], int]:
        """Mengambil frame terbaru tanpa memblokir pada I/O kamera."""
        with self._lock:
            if self._latest_frame is None:
                return False, None, self._frame_id
            frame = self._latest_frame.copy() if copy else self._latest_frame
            return True, frame, self._frame_id

    def wait_for_first_frame(self, timeout_sec: float = 3.0) -> bool:
        deadline = time.perf_counter() + timeout_sec
        while time.perf_counter() < deadline:
            ok, _, _ = self.read(copy=False)
            if ok:
                return True
            time.sleep(0.01)
        return False

    def get_actual_settings(self) -> Dict[str, Any]:
        try:
            fourcc_int = int(self._cap.get(cv2.CAP_PROP_FOURCC))
            fourcc_str = "".join(chr((fourcc_int >> (8 * i)) & 0xFF) for i in range(4))
            return {
                "width": int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                "height": int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                "fps": round(float(self._cap.get(cv2.CAP_PROP_FPS)), 1),
                "fourcc": fourcc_str.strip(),
            }
        except Exception:
            return {"width": self.width, "height": self.height, "fps": self.target_fps, "fourcc": "N/A"}

    def stop(self) -> None:
        self._running = False
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        if self._cap is not None:
            self._cap.release()


class SidebarPanelRenderer:
    """Renderer panel panduan sisi kanan berbasis template pre-rendered (ultra cepat)."""

    def __init__(
        self,
        height: int,
        width: int,
        class_names: List[str],
        gesture_guide: Dict[str, Dict[str, str]],
        conf_threshold: float,
    ) -> None:
        self.height = int(height)
        self.width = int(width)
        self.class_names = list(class_names)
        self.gesture_guide = gesture_guide
        self.conf_threshold = float(conf_threshold)

        # Hitung geometri kartu 1 kali saat inisialisasi
        self.top_y = 64
        self.footer_h = 30
        avail_h = self.height - self.top_y - self.footer_h - 6
        self.row_step = avail_h // max(1, len(self.class_names))
        self.card_h = max(32, self.row_step - 4)
        self.bar_x1 = self.width - 116
        self.bar_x2 = self.width - 18

        self._template = self._build_static_template()

    def _build_static_template(self) -> np.ndarray:
        panel = np.full((self.height, self.width, 3), COLOR_BG_SIDEBAR, dtype=np.uint8)

        # Header statis
        cv2.rectangle(panel, (0, 0), (self.width, 56), COLOR_HEADER_BG, -1)
        cv2.line(panel, (0, 56), (self.width, 56), (75, 65, 58), 1)
        cv2.putText(
            panel,
            f"PANDUAN GESTURE ({len(self.class_names)} KELAS)",
            (14, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.56,
            COLOR_TEXT_PRIMARY,
            2,
            cv2.LINE_AA,
        )

        # Pre-render 10 kartu statis (teks judul, deskripsi, dan track bar kosong)
        for idx, cls_name in enumerate(self.class_names):
            y1 = self.top_y + idx * self.row_step
            y2 = y1 + self.card_h
            info = self.gesture_guide.get(cls_name, {"action": cls_name.upper(), "description": cls_name})
            action_txt = info.get("action", cls_name.upper())
            desc_txt = info.get("description", cls_name)

            cv2.rectangle(panel, (10, y1), (self.width - 10, y2), COLOR_CARD_IDLE, -1)
            cv2.rectangle(panel, (10, y1), (self.width - 10, y2), (65, 55, 48), 1)
            cv2.putText(
                panel,
                f"{idx + 1:02d}. {action_txt}",
                (22, y1 + 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.46,
                COLOR_TEXT_PRIMARY,
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                panel,
                f"{desc_txt} ({cls_name})",
                (22, y1 + 31),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.36,
                COLOR_TEXT_MUTED,
                1,
                cv2.LINE_AA,
            )
            cv2.rectangle(panel, (self.bar_x1, y1 + 23), (self.bar_x2, y1 + 31), COLOR_BAR_BG, -1)

        # Footer statis
        cv2.line(panel, (0, self.height - self.footer_h), (self.width, self.height - self.footer_h), (75, 65, 58), 1)
        cv2.putText(
            panel,
            "[Q]Exit [A]Ctrl [T]Top [M]ROI [C]Reset",
            (12, self.height - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.39,
            COLOR_TEXT_MUTED,
            1,
            cv2.LINE_AA,
        )
        return panel

    def render(self, pred: SmoothedPrediction, hand_found: bool) -> np.ndarray:
        """Menyalin template pre-rendered lalu hanya menggambar status + highlight aktif + bar."""
        panel = self._template.copy()

        # 1. Subjudul status aktif/standby (1 cv2.putText)
        if pred.is_confident and pred.class_id is not None:
            active_cls = self.class_names[pred.class_id]
            status_text = f"AKTIF: {self.gesture_guide.get(active_cls, {}).get('action', active_cls)}"
            status_color = COLOR_ACCENT_ACTIVE
        elif hand_found:
            status_text = f"STATUS: Tangan Terdeteksi (< {int(self.conf_threshold * 100)}%)"
            status_color = COLOR_ACCENT_WARN
        else:
            status_text = "STATUS: No Hand / Standby"
            status_color = COLOR_TEXT_MUTED

        cv2.putText(
            panel,
            status_text,
            (14, 46),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            status_color,
            1,
            cv2.LINE_AA,
        )

        if not hand_found:
            return panel

        # 2. Gambar ulang HANYA kartu aktif (jika confident) & isi mini confidence bars
        bar_span = self.bar_x2 - self.bar_x1
        for idx, cls_name in enumerate(self.class_names):
            y1 = self.top_y + idx * self.row_step
            y2 = y1 + self.card_h
            prob_val = float(pred.smoothed_probs[idx]) if idx < len(pred.smoothed_probs) else 0.0
            is_active = pred.is_confident and (pred.class_id == idx)

            if is_active:
                info = self.gesture_guide.get(cls_name, {"action": cls_name.upper(), "description": cls_name})
                action_txt = info.get("action", cls_name.upper())
                desc_txt = info.get("description", cls_name)

                cv2.rectangle(panel, (10, y1), (self.width - 10, y2), COLOR_CARD_ACTIVE, -1)
                cv2.rectangle(panel, (10, y1), (16, y2), COLOR_ACCENT_ACTIVE, -1)
                cv2.rectangle(panel, (10, y1), (self.width - 10, y2), COLOR_ACCENT_ACTIVE, 1)
                cv2.putText(
                    panel,
                    f"{idx + 1:02d}. {action_txt}",
                    (22, y1 + 16),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.46,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    panel,
                    f"{desc_txt} ({cls_name})",
                    (22, y1 + 31),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.36,
                    (220, 245, 225),
                    1,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    panel,
                    f"{prob_val * 100:4.0f}%",
                    (self.width - 56, y1 + 16),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    COLOR_ACCENT_ACTIVE,
                    2,
                    cv2.LINE_AA,
                )
                cv2.rectangle(panel, (self.bar_x1, y1 + 23), (self.bar_x2, y1 + 31), COLOR_BAR_BG, -1)

            fill_w = int(round(bar_span * np.clip(prob_val, 0.0, 1.0)))
            if fill_w > 0:
                bar_col = COLOR_ACCENT_ACTIVE if is_active else COLOR_ACCENT_BLUE
                cv2.rectangle(panel, (self.bar_x1, y1 + 23), (self.bar_x1 + fill_w, y1 + 31), bar_col, -1)

        return panel


def resolve_checkpoint_and_label(
    app_cfg: Dict[str, Any],
    weights_override: Optional[Path] = None,
) -> Tuple[Path, str]:
    """Menentukan bobot checkpoint aktif: --weights atau SELALU Pure Kaggle (best_kaggle_zeroshot.pt).

    Tahap 8: Aplikasi real-time tidak lagi memuat `best_webcam_calibrated.pt` secara otomatis
    agar sistem 100% menggunakan model murni hasil pelatihan dataset Kaggle (LeapGestRecog).
    """
    m_cfg = app_cfg["model"]

    if weights_override is not None:
        p = resolve_project_path(weights_override)
        if not p.is_file():
            raise FileNotFoundError(f"File bobot --weights tidak ditemukan: {p}")
        label = (
            "Pure Kaggle (LeapGestRecog)"
            if "kaggle" in p.name.lower()
            else f"Custom ({p.stem})"
        )
        return p, label

    kaggle_rel = m_cfg.get(
        "kaggle_zeroshot_checkpoint_path",
        m_cfg.get("checkpoint_path", "models/checkpoints/best_kaggle_zeroshot.pt"),
    )
    kaggle_path = resolve_project_path(kaggle_rel)
    if kaggle_path.is_file():
        return kaggle_path, "Pure Kaggle (LeapGestRecog)"

    raise FileNotFoundError(
        f"Checkpoint Pure Kaggle tidak ditemukan: {kaggle_path}. "
        "Jalankan 'python src/training/train_kaggle_zeroshot.py' terlebih dahulu."
    )


def load_inference_model(
    app_cfg: Dict[str, Any],
    weights_override: Optional[Path] = None,
) -> Tuple[torch.nn.Module, Any, List[str], torch.device, bool, str, Path]:
    """Memuat bobot checkpoint CNN, transform evaluasi, daftar kelas, device, dan label model."""
    m_cfg = app_cfg["model"]
    ckpt_path, default_label = resolve_checkpoint_and_label(app_cfg, weights_override=weights_override)

    use_cuda = bool(m_cfg.get("use_cuda_if_available", True)) and torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    use_amp = bool(m_cfg.get("use_amp", True)) and device.type == "cuda"

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    train_cfg = ckpt["config"]
    norm_stats = ckpt["norm_stats"]
    class_names = validate_class_names(list(ckpt["class_names"]))
    model_label = str(ckpt.get("model_tag", default_label))

    # Sinkronkan confidence_threshold dengan hasil kalibrasi validation pada checkpoint (jika tersedia)
    if "calibrated_confidence_threshold" in ckpt and app_cfg.get("inference", {}).get("use_calibrated_threshold", True):
        app_cfg.setdefault("inference", {})["confidence_threshold"] = float(ckpt["calibrated_confidence_threshold"])

    model = build_baseline_cnn_from_config(train_cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # ROI dari HandROIDetector sudah berupa kotak persegi 1:1 (128x128) berlatar hitam murni,
    # sehingga eval_tf cukup resize/ensure 128x128 + normalisasi memakai train_norm_stats terbaru
    eval_tf = build_eval_transform(
        train_cfg,
        norm_stats=norm_stats,
        project_root=PROJECT_ROOT,
        skip_crop_resize=True,
    )

    # Warm-up 5 iterasi di GPU agar frame awal langsung cepat
    if device.type == "cuda":
        h = int(train_cfg["preprocessing"]["input_height"])
        w = int(train_cfg["preprocessing"]["input_width"])
        c = int(train_cfg["dataset"].get("channels", 1))
        dummy = torch.zeros((1, c, h, w), device=device, dtype=torch.float32)
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp):
            for _ in range(5):
                _ = model(dummy)
        torch.cuda.synchronize()

    return model, eval_tf, class_names, device, use_amp, model_label, ckpt_path


@torch.no_grad()
def predict_nir_canvas(
    model: torch.nn.Module,
    eval_tf: Any,
    nir_canvas: np.ndarray,
    device: torch.device,
    use_amp: bool,
) -> np.ndarray:
    """Menjalankan inferensi CNN pada kanvas grayscale NIR dan mengembalikan probabilitas softmax."""
    tensor = eval_tf(nir_canvas).unsqueeze(0).to(device, non_blocking=True)
    with torch.amp.autocast(device_type=device.type, enabled=use_amp):
        logits = model(tensor)
        probs = torch.softmax(logits.float(), dim=1)[0]
    return probs.detach().cpu().numpy()


def draw_camera_overlay(
    frame_bgr: np.ndarray,
    detection: HandROIDetection,
    pred: SmoothedPrediction,
    class_names: List[str],
    gesture_guide: Dict[str, Dict[str, str]],
    fps_actual: float,
    infer_ms: float,
    device_label: str,
    model_label: str,
    show_roi_preview: bool,
    show_landmarks: bool,
    reset_flash: bool = False,
    action_status: Optional[ActionStatus] = None,
    always_on_top: bool = False,
) -> np.ndarray:
    """Menggambar bounding box tangan, FPS, status kontrol ON/OFF, hold bar, toast, & preview ROI."""
    canvas = frame_bgr
    h, w = canvas.shape[:2]

    if detection.found and detection.bbox is not None:
        x1, y1, x2, y2 = detection.bbox
        box_color = COLOR_ACCENT_ACTIVE if pred.is_confident else COLOR_ACCENT_WARN
        cv2.rectangle(canvas, (x1, y1), (x2, y2), box_color, 2)

        if show_landmarks and detection.landmarks_px:
            pts = detection.landmarks_px
            for a, b in HAND_CONNECTIONS:
                cv2.line(canvas, pts[a], pts[b], (210, 225, 235), 1, cv2.LINE_AA)
            for px, py in pts:
                cv2.circle(canvas, (px, py), 2, box_color, -1)

        if pred.is_confident and pred.class_id is not None:
            cls_name = class_names[pred.class_id]
            action = gesture_guide.get(cls_name, {}).get("action", cls_name)
            tag = f"{action} ({cls_name}) {pred.confidence * 100:.1f}%"
        else:
            tag = f"UNKNOWN ({pred.confidence * 100:.0f}%)"

        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 2)
        ty1 = max(0, y1 - th - 12)
        cv2.rectangle(canvas, (x1, ty1), (min(w, x1 + tw + 12), ty1 + th + 10), (24, 20, 18), -1)
        cv2.putText(canvas, tag, (x1 + 6, ty1 + th + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.50, box_color, 2, cv2.LINE_AA)

        # Progress bar Hold-to-Trigger di bawah bounding box saat menahan gesture menuju eksekusi
        if action_status is not None and action_status.enabled and pred.is_confident and action_status.hold_progress > 0.0:
            bar_x1 = x1
            bar_x2 = max(x1 + 120, min(w - 10, x2))
            bar_y1 = min(h - 54, y2 + 6)
            bar_y2 = bar_y1 + 10
            cv2.rectangle(canvas, (bar_x1, bar_y1), (bar_x2, bar_y2), (28, 24, 22), -1)
            cv2.rectangle(canvas, (bar_x1, bar_y1), (bar_x2, bar_y2), (90, 82, 75), 1)
            fill_w = int(round((bar_x2 - bar_x1 - 2) * np.clip(action_status.hold_progress, 0.0, 1.0)))
            if fill_w > 0:
                fill_col = COLOR_ACCENT_ACTIVE if action_status.hold_progress >= 1.0 else COLOR_ACCENT_WARN
                cv2.rectangle(canvas, (bar_x1 + 1, bar_y1 + 1), (bar_x1 + 1 + fill_w, bar_y2 - 1), fill_col, -1)
            hold_lbl = (
                f"HOLD {int(action_status.hold_progress * 100)}%"
                if action_status.hold_progress < 1.0
                else (f"COOLDOWN {action_status.cooldown_remaining:.1f}s" if action_status.cooldown_remaining > 0.05 else "SIAP")
            )
            cv2.putText(
                canvas,
                hold_lbl,
                (bar_x1, min(h - 42, bar_y2 + 13)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                COLOR_TEXT_PRIMARY,
                1,
                cv2.LINE_AA,
            )

    # HUD Pojok Kiri Atas: FPS, Latensi, Device, Model, serta Status CONTROL ON/OFF & TOPMOST
    cv2.rectangle(canvas, (10, 10), (305, 108), (24, 20, 18), -1)
    cv2.rectangle(canvas, (10, 10), (305, 108), (75, 65, 58), 1)
    fps_col = COLOR_ACCENT_ACTIVE if fps_actual >= 25.0 else COLOR_ACCENT_WARN
    cv2.putText(
        canvas,
        f"FPS: {fps_actual:5.1f}  |  CNN: {infer_ms:4.2f} ms",
        (18, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        fps_col,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"Device: {device_label}",
        (18, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.39,
        COLOR_TEXT_MUTED,
        1,
        cv2.LINE_AA,
    )
    model_col = COLOR_ACCENT_ACTIVE if "kaggle" in model_label.lower() else COLOR_ACCENT_BLUE
    cv2.putText(
        canvas,
        f"Model : {model_label}",
        (18, 69),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        model_col,
        1,
        cv2.LINE_AA,
    )

    ctrl_on = action_status.enabled if action_status is not None else False
    ctrl_bg = (35, 95, 40) if ctrl_on else (38, 35, 130)
    ctrl_fg = COLOR_ACCENT_ACTIVE if ctrl_on else COLOR_ACCENT_DANGER
    cv2.rectangle(canvas, (18, 78), (154, 100), ctrl_bg, -1)
    cv2.rectangle(canvas, (18, 78), (154, 100), ctrl_fg, 1)
    cv2.putText(
        canvas,
        f"CONTROL: {'ON' if ctrl_on else 'OFF'} [A]",
        (24, 93),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.40,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    top_bg = (45, 78, 108) if always_on_top else (46, 38, 34)
    top_fg = COLOR_ACCENT_WARN if always_on_top else COLOR_TEXT_MUTED
    cv2.rectangle(canvas, (164, 78), (296, 100), top_bg, -1)
    cv2.rectangle(canvas, (164, 78), (296, 100), top_fg, 1)
    cv2.putText(
        canvas,
        f"TOP: {'ON' if always_on_top else 'OFF'} [T]",
        (174, 93),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.40,
        (255, 255, 255) if always_on_top else COLOR_TEXT_MUTED,
        1,
        cv2.LINE_AA,
    )

    if reset_flash:
        cv2.rectangle(canvas, (316, 12), (476, 42), (35, 95, 45), -1)
        cv2.putText(canvas, "Filter Di-reset [C]", (324, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

    # Toast Notifikasi Aksi Dieksekusi (~1.2 detik) di pojok kanan atas feed kamera agar tidak menutupi tangan
    if action_status is not None and action_status.toast_message:
        toast = action_status.toast_message
        (ttw, tth), _ = cv2.getTextSize(toast, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        box_w = min(w - 322, ttw + 20)
        tx1 = max(314, w - box_w - 10)
        ty1 = 10
        cv2.rectangle(canvas, (tx1, ty1), (tx1 + box_w, ty1 + tth + 18), (32, 118, 46), -1)
        cv2.rectangle(canvas, (tx1, ty1), (tx1 + box_w, ty1 + tth + 18), COLOR_ACCENT_ACTIVE, 2)
        cv2.putText(
            canvas,
            toast,
            (tx1 + 10, ty1 + tth + 9),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    # Banner status bawah
    cv2.rectangle(canvas, (0, h - 38), (w, h), (22, 18, 16), -1)
    if pred.is_confident and pred.class_id is not None:
        cls_name = class_names[pred.class_id]
        info = gesture_guide.get(cls_name, {"action": cls_name, "description": cls_name})
        banner = f"TERDETEKSI: {info['action']}  -  {info['description']} ({pred.confidence * 100:.1f}%)"
        bcol = COLOR_ACCENT_ACTIVE
    elif detection.found:
        banner = f"UNKNOWN - Gesture di bawah threshold ({pred.confidence * 100:.0f}%)"
        bcol = COLOR_ACCENT_WARN
    else:
        banner = "No Hand / Standby - Tunjukkan tangan Anda di depan kamera"
        bcol = COLOR_TEXT_MUTED
    cv2.putText(canvas, banner, (14, h - 13), cv2.FONT_HERSHEY_SIMPLEX, 0.47, bcol, 1, cv2.LINE_AA)

    # Preview kecil ROI kotak persegi 1:1 (128x128 -> 112x112) berlatar hitam murni (toggle 'm')
    if show_roi_preview:
        prev_w, prev_h = 112, 112
        px1, py1 = w - prev_w - 12, h - 38 - prev_h - 12
        if detection.found and detection.nir_canvas is not None:
            roi_small = cv2.resize(detection.nir_canvas, (prev_w, prev_h), interpolation=cv2.INTER_AREA)
            roi_bgr = cv2.cvtColor(roi_small, cv2.COLOR_GRAY2BGR)
        else:
            roi_bgr = np.full((prev_h, prev_w, 3), 12, dtype=np.uint8)
            cv2.putText(roi_bgr, "ROI 1:1", (28, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.46, COLOR_TEXT_MUTED, 1)
        canvas[py1 : py1 + prev_h, px1 : px1 + prev_w] = roi_bgr
        cv2.rectangle(canvas, (px1, py1), (px1 + prev_w, py1 + prev_h), COLOR_ACCENT_BLUE, 1)
        cv2.putText(
            canvas,
            "ROI 1:1 [M]",
            (px1, py1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            COLOR_TEXT_PRIMARY,
            1,
            cv2.LINE_AA,
        )

    return canvas


def _build_hand_detector(app_cfg: Dict[str, Any]) -> HandROIDetector:
    hd_cfg = app_cfg["hand_detector"]
    return HandROIDetector(
        task_model_path=resolve_project_path(hd_cfg["task_model_path"]),
        task_model_url=hd_cfg["task_model_url"],
        detect_width=int(hd_cfg.get("detect_width", 320)),
        min_detection_confidence=float(hd_cfg.get("min_detection_confidence", 0.45)),
        min_presence_confidence=float(hd_cfg.get("min_presence_confidence", 0.45)),
        min_tracking_confidence=float(hd_cfg.get("min_tracking_confidence", 0.45)),
        roi_margin_ratio=float(hd_cfg.get("roi_margin_ratio", 0.16)),
        roi_output_size=int(hd_cfg.get("roi_output_size", 128)),
        silhouette_mode=bool(hd_cfg.get("silhouette_mode", True)),
        use_skin_refinement=bool(hd_cfg.get("use_skin_refinement", True)),
        pure_black_background_mask=bool(hd_cfg.get("pure_black_background_mask", True)),
        apply_clahe=bool(hd_cfg.get("apply_clahe", False)),
    )


def run_benchmark(
    app_cfg: Dict[str, Any],
    num_iters: int = 200,
    weights_override: Optional[Path] = None,
) -> Dict[str, Any]:
    """Mengukur latensi pipeline teroptimasi Tahap 5 (MediaPipe 320px + CNN CUDA + Pre-rendered UI)."""
    model, eval_tf, class_names, device, use_amp, model_label, ckpt_path = load_inference_model(
        app_cfg, weights_override=weights_override
    )
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    detector = _build_hand_detector(app_cfg)

    inf_cfg = app_cfg["inference"]
    smoother = TemporalSmoothingFilter(
        num_classes=len(class_names),
        method=inf_cfg["smoothing_method"],
        window_size=inf_cfg["smoothing_window"],
        ema_alpha=inf_cfg["ema_alpha"],
        confidence_threshold=inf_cfg["confidence_threshold"],
        standby_reset_frames=inf_cfg["standby_reset_frames"],
    )

    cam_cfg = app_cfg["camera"]
    ui_cfg = app_cfg["ui"]
    guide = app_cfg["gesture_guide"]
    sidebar_renderer = SidebarPanelRenderer(
        height=int(cam_cfg["display_height"]),
        width=int(ui_cfg["sidebar_width"]),
        class_names=class_names,
        gesture_guide=guide,
        conf_threshold=float(inf_cfg["confidence_threshold"]),
    )

    dummy_nir = np.zeros((128, 128), dtype=np.uint8)
    dummy_nir[16:112, 16:112] = 210
    dummy_frame_base = np.full((cam_cfg["display_height"], cam_cfg["display_width"], 3), 45, dtype=np.uint8)
    dummy_det = HandROIDetection(
        found=True,
        bbox=(240, 140, 480, 380),
        landmarks_px=[(360, 260)] * 21,
        roi_gray=dummy_nir,
        nir_canvas=dummy_nir,
    )

    # Warm-up MediaPipe 5 iterasi
    for i in range(5):
        _ = detector.detect(dummy_frame_base, timestamp_ms=(i + 1) * 33)

    # 1. Benchmark CNN + Preprocess murni
    cnn_times_ms: List[float] = []
    for _ in range(num_iters):
        t0 = time.perf_counter()
        probs = predict_nir_canvas(model, eval_tf, dummy_nir, device, use_amp)
        if device.type == "cuda":
            torch.cuda.synchronize()
        cnn_times_ms.append((time.perf_counter() - t0) * 1000.0)

    # 2. Benchmark MediaPipe 320px saja
    mp_times_ms: List[float] = []
    for i in range(min(num_iters, 120)):
        t0 = time.perf_counter()
        _ = detector.detect(dummy_frame_base, timestamp_ms=(i + 10) * 33)
        mp_times_ms.append((time.perf_counter() - t0) * 1000.0)

    # 3. Benchmark End-to-End penuh (MediaPipe 320px + CNN CUDA + EMA + ActionController + Pre-rendered UI)
    action_ctrl = build_action_controller_from_config(app_cfg, PROJECT_ROOT, dry_run=True)
    e2e_times_ms: List[float] = []
    for i in range(min(num_iters, 120)):
        frame_copy = dummy_frame_base.copy()
        t0 = time.perf_counter()
        _ = detector.detect(frame_copy, timestamp_ms=(i + 200) * 33)
        probs = predict_nir_canvas(model, eval_tf, dummy_nir, device, use_amp)
        pred = smoother.update(probs)
        det_cls = class_names[pred.class_id] if (pred.is_confident and pred.class_id is not None) else None
        act_status = action_ctrl.update(det_cls, now=i * 0.033)
        left = draw_camera_overlay(
            frame_copy,
            dummy_det,
            pred,
            class_names,
            guide,
            fps_actual=60.0,
            infer_ms=cnn_times_ms[-1],
            device_label=device_name,
            model_label=model_label,
            show_roi_preview=True,
            show_landmarks=True,
            action_status=act_status,
            always_on_top=False,
        )
        right = sidebar_renderer.render(pred, hand_found=True)
        _ = np.hstack([left, right])
        if device.type == "cuda":
            torch.cuda.synchronize()
        e2e_times_ms.append((time.perf_counter() - t0) * 1000.0)

    detector.close()

    cnn_mean, cnn_p95 = float(np.mean(cnn_times_ms)), float(np.percentile(cnn_times_ms, 95))
    mp_mean, mp_p95 = float(np.mean(mp_times_ms)), float(np.percentile(mp_times_ms, 95))
    e2e_mean, e2e_p95 = float(np.mean(e2e_times_ms)), float(np.percentile(e2e_times_ms, 95))

    result = {
        "benchmarked_at_utc": datetime.now(timezone.utc).isoformat(),
        "stage": "Tahap 8 (Pure Kaggle Zero-Shot Silhouette + MediaPipe 320px + ActionController + Pre-rendered UI)",
        "device": str(device),
        "device_name": device_name,
        "use_amp": use_amp,
        "active_model": model_label,
        "checkpoint_path": str(ckpt_path),
        "mediapipe_detect_width": int(app_cfg["hand_detector"].get("detect_width", 320)),
        "cnn_preprocess_and_inference": {
            "iterations": len(cnn_times_ms),
            "mean_latency_ms": round(cnn_mean, 3),
            "p95_latency_ms": round(cnn_p95, 3),
            "max_theoretical_fps": round(1000.0 / max(1e-6, cnn_mean), 1),
        },
        "mediapipe_downscaled_detection": {
            "iterations": len(mp_times_ms),
            "mean_latency_ms": round(mp_mean, 3),
            "p95_latency_ms": round(mp_p95, 3),
        },
        "end_to_end_pipeline_with_mediapipe_and_ui": {
            "iterations": len(e2e_times_ms),
            "mean_latency_ms": round(e2e_mean, 3),
            "p95_latency_ms": round(e2e_p95, 3),
            "estimated_fps": round(1000.0 / max(1e-6, e2e_mean), 1),
            "meets_30fps_target": (1000.0 / max(1e-6, e2e_mean)) >= 30.0,
        },
    }

    out_json = resolve_project_path("reports/metrics/realtime_benchmark.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print("\n============= BENCHMARK KECEPATAN INFERENSI REAL-TIME (TAHAP 5) =============")
    print(f"Device               : {device_name} (AMP={use_amp}) | Model: {model_label}")
    print(f"MediaPipe (320px)    : {mp_mean:.2f} ms/frame (p95: {mp_p95:.2f} ms)")
    print(
        f"CNN + Preprocess     : {cnn_mean:.2f} ms/frame (p95: {cnn_p95:.2f} ms) "
        f"-> ~{result['cnn_preprocess_and_inference']['max_theoretical_fps']:.1f} FPS"
    )
    print(
        f"End-to-End (MP+CNN+UI): {e2e_mean:.2f} ms/frame (p95: {e2e_p95:.2f} ms) "
        f"-> ~{result['end_to_end_pipeline_with_mediapipe_and_ui']['estimated_fps']:.1f} FPS"
    )
    print(
        f"Target >= 30 FPS     : "
        f"{'TERCAPAI (Jauh di bawah 33 ms/frame)' if e2e_mean < 33.3 else 'BELUM TERCAPAI'}"
    )
    print(f"[OK] Hasil disimpan ke: {out_json}")
    return result


def run_webcam_app(
    app_cfg: Dict[str, Any],
    camera_index_override: Optional[int] = None,
    weights_override: Optional[Path] = None,
) -> int:
    """Menjalankan aplikasi webcam real-time 30 FPS dengan ThreadedCamera & pre-rendered sidebar."""
    model, eval_tf, class_names, device, use_amp, model_label, ckpt_path = load_inference_model(
        app_cfg, weights_override=weights_override
    )
    device_label = (
        f"CUDA ({torch.cuda.get_device_name(0).replace('NVIDIA GeForce ', '')})"
        if device.type == "cuda"
        else "CPU"
    )

    detector = _build_hand_detector(app_cfg)
    inf_cfg = app_cfg["inference"]
    smoother = TemporalSmoothingFilter(
        num_classes=len(class_names),
        method=inf_cfg["smoothing_method"],
        window_size=inf_cfg["smoothing_window"],
        ema_alpha=inf_cfg["ema_alpha"],
        confidence_threshold=inf_cfg["confidence_threshold"],
        standby_reset_frames=inf_cfg["standby_reset_frames"],
    )

    cam_cfg = app_cfg["camera"]
    ui_cfg = app_cfg["ui"]
    guide = app_cfg["gesture_guide"]

    cam_idx = int(camera_index_override if camera_index_override is not None else cam_cfg["device_index"])
    try:
        camera = ThreadedCamera(
            device_index=cam_idx,
            width=int(cam_cfg["capture_width"]),
            height=int(cam_cfg["capture_height"]),
            target_fps=int(cam_cfg["target_fps"]),
            force_mjpg=bool(cam_cfg.get("force_mjpg", True)),
            use_dshow_on_windows=bool(cam_cfg.get("use_dshow_on_windows", True)),
        ).start()
    except RuntimeError as exc:
        detector.close()
        print(f"[ERROR] {exc}")
        return 1

    if not camera.wait_for_first_frame(timeout_sec=3.5):
        camera.stop()
        detector.close()
        print("[ERROR] Timeout menunggu frame pertama dari webcam.")
        return 1

    cam_settings = camera.get_actual_settings()
    disp_w = int(cam_cfg["display_width"])
    disp_h = int(cam_cfg["display_height"])
    sidebar_w = int(ui_cfg["sidebar_width"])
    mirror = bool(cam_cfg.get("mirror_horizontal", True))
    show_roi_preview = bool(ui_cfg.get("show_roi_preview_default", True))
    show_landmarks = bool(ui_cfg.get("show_landmarks", True))
    always_on_top = bool(ui_cfg.get("always_on_top_default", False))
    win_title = str(ui_cfg.get("window_title", "Real-Time Hand Gesture Recognition"))

    action_controller = build_action_controller_from_config(app_cfg, PROJECT_ROOT, dry_run=False)
    sidebar_renderer = SidebarPanelRenderer(
        height=disp_h,
        width=sidebar_w,
        class_names=class_names,
        gesture_guide=guide,
        conf_threshold=float(inf_cfg["confidence_threshold"]),
    )

    cv2.namedWindow(win_title, cv2.WINDOW_AUTOSIZE)
    try:
        cv2.setWindowProperty(win_title, cv2.WND_PROP_TOPMOST, 1 if always_on_top else 0)
    except Exception:
        pass

    print(f"[INFO] Webcam aktif (index {cam_idx}) | Settings: {cam_settings}")
    print(f"[INFO] Model aktif : {model_label} ({ckpt_path.name}) | Device: {device_label}")
    print(f"[INFO] Action Ctrl : {'ON' if action_controller.enabled else 'OFF'} | Always-On-Top: {'ON' if always_on_top else 'OFF'}")
    print("[INFO] Kontrol     : [q] Keluar | [a] Toggle Kontrol ON/OFF | [t] Always-On-Top | [m] ROI | [c] Reset")

    fps_smooth = float(cam_cfg["target_fps"])
    prev_t = time.perf_counter()
    start_t = prev_t
    last_frame_id = -1
    last_infer_ms = 0.0
    reset_flash_until = 0.0

    def _handle_key(key_code: int) -> bool:
        nonlocal show_roi_preview, always_on_top, reset_flash_until
        if key_code == ord("q") or key_code == 27:
            return False
        if key_code == ord("m"):
            show_roi_preview = not show_roi_preview
        elif key_code == ord("c"):
            smoother.reset()
            action_controller.reset_hold()
            reset_flash_until = time.perf_counter() + 0.8
        elif key_code == ord("a"):
            new_state = action_controller.toggle_enabled()
            print(f"[INFO] Action Control -> {'ON' if new_state else 'OFF'}")
        elif key_code == ord("t"):
            always_on_top = not always_on_top
            try:
                cv2.setWindowProperty(win_title, cv2.WND_PROP_TOPMOST, 1 if always_on_top else 0)
            except Exception:
                pass
            print(f"[INFO] Always-On-Top -> {'ON' if always_on_top else 'OFF'}")
        return True

    try:
        while True:
            ok, frame, fid = camera.read(copy=True)
            if not ok or frame is None:
                time.sleep(0.002)
                continue

            if fid == last_frame_id:
                if not _handle_key(cv2.waitKey(1) & 0xFF):
                    break
                continue
            last_frame_id = fid

            if mirror:
                frame = cv2.flip(frame, 1)

            if frame.shape[1] != disp_w or frame.shape[0] != disp_h:
                frame = cv2.resize(frame, (disp_w, disp_h), interpolation=cv2.INTER_LINEAR)

            now = time.perf_counter()
            ts_ms = int((now - start_t) * 1000.0)
            detection = detector.detect(frame, timestamp_ms=ts_ms)

            if detection.found and detection.nir_canvas is not None:
                t_inf0 = time.perf_counter()
                probs = predict_nir_canvas(model, eval_tf, detection.nir_canvas, device, use_amp)
                probs = apply_landmark_disambiguation(probs, detection.landmarks_px, class_names)
                last_infer_ms = (time.perf_counter() - t_inf0) * 1000.0
                pred = smoother.update(probs)
            else:
                last_infer_ms = 0.0
                pred = smoother.update_no_hand()

            frame_now = time.perf_counter()
            detected_cls = class_names[pred.class_id] if (pred.is_confident and pred.class_id is not None) else None
            act_status = action_controller.update(detected_cls, now=frame_now)

            dt = max(1e-5, frame_now - prev_t)
            prev_t = frame_now
            fps_smooth = 0.85 * fps_smooth + 0.15 * (1.0 / dt)

            left_panel = draw_camera_overlay(
                frame_bgr=frame,
                detection=detection,
                pred=pred,
                class_names=class_names,
                gesture_guide=guide,
                fps_actual=fps_smooth,
                infer_ms=last_infer_ms,
                device_label=device_label,
                model_label=model_label,
                show_roi_preview=show_roi_preview,
                show_landmarks=show_landmarks,
                reset_flash=(frame_now < reset_flash_until),
                action_status=act_status,
                always_on_top=always_on_top,
            )
            right_panel = sidebar_renderer.render(pred=pred, hand_found=detection.found)
            combined = np.hstack([left_panel, right_panel])
            cv2.imshow(win_title, combined)

            if not _handle_key(cv2.waitKey(1) & 0xFF):
                break
    finally:
        camera.stop()
        detector.close()
        cv2.destroyAllWindows()

    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aplikasi Webcam Real-Time Hand Gesture Recognition 30 FPS.")
    parser.add_argument("--config", type=Path, default=Path("configs/realtime_app.yaml"))
    parser.add_argument("--camera", type=int, default=None, help="Override indeks kamera webcam (default: 0).")
    parser.add_argument(
        "--weights",
        type=Path,
        default=None,
        help="Override jalur checkpoint (.pt). Default otomatis: best_webcam_calibrated.pt jika ada, lalu best_baseline_cnn.pt.",
    )
    parser.add_argument("--benchmark", action="store_true", help="Jalankan benchmark latensi & FPS tanpa membuka kamera.")
    parser.add_argument("--iters", type=int, default=200, help="Jumlah iterasi benchmark (default: 200).")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    app_cfg = load_yaml_config(args.config)
    if args.benchmark:
        run_benchmark(app_cfg, num_iters=args.iters, weights_override=args.weights)
        return 0
    return run_webcam_app(app_cfg, camera_index_override=args.camera, weights_override=args.weights)


if __name__ == "__main__":
    sys.exit(main())
