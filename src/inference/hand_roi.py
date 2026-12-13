"""Deteksi ROI Tangan Real-Time (MediaPipe 320px) + Unified Finger-Preserving Silhouette.

Tahap 8 (Pure Kaggle Zero-Shot Webcam Adaptation):
- TIDAK menggunakan convex hull penuh yang menutup sela antar-jari.
- Membangun siluet tangan yang mempertahankan sela jari secara presisi:
  1. Poligon telapak tangan ketat hanya dari 6 titik pangkal (`0, 1, 5, 9, 13, 17`).
  2. Garis tebal proporsional untuk setiap ruas tulang jari berdasarkan skala telapak.
  3. Kombinasi segmentasi warna kulit lokal adaptif (YCrCb + Otsu di dalam amplop landmark)
     agar siluet jari tampak natural dan identik dengan siluet hasil Otsu pada dataset Kaggle.
  4. Penempatan ke kotak persegi 1:1 (`128x128`) dengan pengisian ~76-78% area kotak +
     Gaussian blur tipis `3x3` (persis seperti pipeline `tight_square_silhouette` Kaggle).
"""

from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np

DEFAULT_TASK_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)

# Koneksi standar 21 landmark tangan MediaPipe
HAND_CONNECTIONS: List[Tuple[int, int]] = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # Ibu jari
    (0, 5), (5, 6), (6, 7), (7, 8),        # Telunjuk
    (5, 9), (9, 10), (10, 11), (11, 12),   # Jari tengah
    (9, 13), (13, 14), (14, 15), (15, 16), # Jari manis
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),  # Kelingking & telapak
]

# 6 titik batas telapak tangan (tidak mencakup ujung jari sehingga sela jari tetap terbuka)
PALM_POLYGON_INDICES: List[int] = [0, 1, 5, 9, 13, 17]


@dataclass
class HandROIDetection:
    """Hasil deteksi tangan dan siluet 1:1 (128x128) untuk satu frame."""

    found: bool
    bbox: Optional[Tuple[int, int, int, int]] = None
    landmarks_px: Optional[List[Tuple[int, int]]] = None
    crop_bgr: Optional[np.ndarray] = None
    roi_gray: Optional[np.ndarray] = None
    nir_canvas: Optional[np.ndarray] = None


def ensure_hand_landmarker_model(model_path: Path, model_url: str = DEFAULT_TASK_MODEL_URL) -> Path:
    """Memastikan file hand_landmarker.task tersedia secara lokal (unduh otomatis jika belum ada)."""
    if model_path.is_file() and model_path.stat().st_size > 100_000:
        return model_path

    model_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Mengunduh model MediaPipe HandLandmarker ke {model_path} ...")
    urllib.request.urlretrieve(model_url, str(model_path))
    print(f"[OK] Model MediaPipe HandLandmarker tersimpan ({model_path.stat().st_size:,} byte).")
    return model_path


def build_pure_black_hand_mask(
    roi_shape: Tuple[int, int],
    bbox: Tuple[int, int, int, int],
    landmarks_px: List[Tuple[int, int]],
) -> np.ndarray:
    """Membangun mask siluet finger-preserving (0 di luar tangan, 255 di dalam tangan).

    Menggabungkan poligon telapak ketat (`0, 1, 5, 9, 13, 17`) + segmen tulang jari
    dengan ketebalan proporsional terhadap ukuran tangan tanpa menutup sela antar-jari.
    """
    ch, cw = int(roi_shape[0]), int(roi_shape[1])
    x1, y1, _, _ = bbox
    mask = np.zeros((ch, cw), dtype=np.uint8)

    rel_pts = np.array([(px - x1, py - y1) for (px, py) in landmarks_px], dtype=np.int32)
    rel_pts[:, 0] = np.clip(rel_pts[:, 0], 0, max(0, cw - 1))
    rel_pts[:, 1] = np.clip(rel_pts[:, 1], 0, max(0, ch - 1))

    # Estimasi skala tangan dari jarak pergelangan (0) ke pangkal jari tengah (9)
    palm_span = float(np.linalg.norm(rel_pts[9] - rel_pts[0]))
    ref_scale = max(palm_span, min(ch, cw) * 0.30)
    finger_thick = max(6, int(round(ref_scale * 0.23)))
    joint_radius = max(4, int(round(finger_thick * 0.58)))

    # 1. Poligon telapak tangan ketat (HANYA landmark 0, 1, 5, 9, 13, 17 — sela jari terbuka)
    palm_pts = rel_pts[PALM_POLYGON_INDICES]
    cv2.fillConvexPoly(mask, cv2.convexHull(palm_pts), 255)

    # 2. Segmen tulang tiap jari dengan ketebalan proporsional
    for a, b in HAND_CONNECTIONS:
        cv2.line(mask, tuple(rel_pts[a]), tuple(rel_pts[b]), 255, thickness=finger_thick, lineType=cv2.LINE_AA)
    for pt in rel_pts:
        cv2.circle(mask, tuple(pt), joint_radius, 255, -1, lineType=cv2.LINE_AA)

    return mask


def build_finger_preserving_silhouette(
    crop_bgr: np.ndarray,
    bbox: Tuple[int, int, int, int],
    landmarks_px: List[Tuple[int, int]],
    use_skin_refinement: bool = True,
) -> np.ndarray:
    """Menggabungkan mask 21 landmark + segmentasi warna kulit/Otsu lokal menjadi siluet bersih.

    - Area di luar amplop tangan tetap bernilai 0 (hitam murni).
    - Sela antar-jari dan lubang gesture (mis. OK, L, C) tetap terbuka tajam.
    """
    ch, cw = crop_bgr.shape[:2]
    core_mask = build_pure_black_hand_mask((ch, cw), bbox, landmarks_px)

    if not use_skin_refinement or crop_bgr.ndim != 3:
        return core_mask

    # Amplop pencarian sedikit lebih lebar di sekitar tulang jari & telapak untuk menangkap tepi kulit asli
    dil_k = max(5, int(round(min(ch, cw) * 0.05)) | 1)
    kernel_env = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_k, dil_k))
    search_envelope = cv2.dilate(core_mask, kernel_env, iterations=1)

    # 1. Segmentasi warna kulit adaptif di ruang YCrCb berdasar warna telapak pengguna sendiri
    ycrcb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2YCrCb)
    palm_pixels = ycrcb[core_mask > 0]
    skin_mask = np.zeros((ch, cw), dtype=np.uint8)
    if palm_pixels.size >= 30:
        med_cr = float(np.median(palm_pixels[:, 1]))
        med_cb = float(np.median(palm_pixels[:, 2]))
        std_cr = max(10.0, min(24.0, float(np.std(palm_pixels[:, 1])) * 1.8))
        std_cb = max(10.0, min(24.0, float(np.std(palm_pixels[:, 2])) * 1.8))

        cr = ycrcb[:, :, 1].astype(np.float32)
        cb = ycrcb[:, :, 2].astype(np.float32)
        # Gabungkan rentang adaptif di sekitar median telapak + batas YCrCb kulit standar
        adaptive_skin = (np.abs(cr - med_cr) <= std_cr) & (np.abs(cb - med_cb) <= std_cb)
        standard_skin = (cr >= 128) & (cr <= 185) & (cb >= 72) & (cb <= 135)
        skin_mask = np.where(adaptive_skin | standard_skin, 255, 0).astype(np.uint8)

    # Refinemen warna kulit adaptif di dalam search_envelope (tanpa Otsu luminance agresif
    # yang berisiko memotong sisi bayangan kepalan 03_fist), lalu union dengan core_mask
    refined = cv2.bitwise_and(skin_mask, search_envelope)
    combined = cv2.bitwise_or(core_mask, refined)

    # Opening + Closing mikro 3x3 sinkron dengan convert_nir_crop_to_silhouette (Kaggle)
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, k3)
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, k3)
    return combined


def embed_roi_into_square(
    roi_gray: np.ndarray,
    target_size: int = 128,
    fill_ratio: float = 0.76,
    blur_ksize: int = 3,
) -> np.ndarray:
    """Menempatkan siluet tangan ke kotak persegi 1:1 (128x128) + Gaussian blur tipis 3x3."""
    canvas = np.zeros((target_size, target_size), dtype=np.uint8)
    if roi_gray.size == 0:
        return canvas

    ys, xs = np.where(roi_gray > 0)
    if ys.size > 16 and xs.size > 16:
        tight = roi_gray[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]
    else:
        tight = roi_gray

    th, tw = tight.shape[:2]
    if th == 0 or tw == 0:
        return canvas

    max_dim = max(1, int(round(target_size * float(fill_ratio))))
    scale = max_dim / float(max(th, tw))
    new_h = min(target_size, max(1, int(round(th * scale))))
    new_w = min(target_size, max(1, int(round(tw * scale))))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(tight, (new_w, new_h), interpolation=interp)

    y_off = (target_size - new_h) // 2
    x_off = (target_size - new_w) // 2
    canvas[y_off : y_off + new_h, x_off : x_off + new_w] = resized

    if blur_ksize >= 3 and (blur_ksize % 2 == 1):
        canvas = cv2.GaussianBlur(canvas, (blur_ksize, blur_ksize), 0)

    return canvas


def embed_roi_into_nir_canvas(roi_gray: np.ndarray, target_size: int = 128) -> np.ndarray:
    """Alias kompatibel yang mengembalikan kotak persegi 1:1 (128x128) siluet tangan."""
    return embed_roi_into_square(roi_gray, target_size=target_size, fill_ratio=0.76, blur_ksize=3)


def apply_landmark_disambiguation(
    probs: np.ndarray,
    landmarks_px: Optional[List[Tuple[int, int]]],
    class_names: List[str],
) -> np.ndarray:
    """Disambiguasi probabilitas CNN menggunakan geometri 21 landmark MediaPipe pada webcam RGB.

    Mengatasi ambiguitas sudut pandang NIR (Leap Motion bawah-ke-atas) vs RGB (webcam depan)
    dimana siluet 2D kepalan (`03_fist`) dan telapak rapat (`01_palm`) tampak serupa.
    """
    if landmarks_px is None or len(landmarks_px) < 21:
        return probs

    p = np.asarray(probs, dtype=np.float32).copy()
    idx_map = {name: i for i, name in enumerate(class_names)}
    pts = np.asarray(landmarks_px, dtype=np.float32)
    wrist = pts[0]

    # Cek status ekstensi 4 jari utama (telunjuk, tengah, manis, kelingking)
    finger_pairs = [(6, 8), (10, 12), (14, 16), (18, 20)]
    extended = 0
    curled = 0
    for pip_i, tip_i in finger_pairs:
        d_pip = float(np.linalg.norm(pts[pip_i] - wrist))
        d_tip = float(np.linalg.norm(pts[tip_i] - wrist))
        if d_pip < 1e-3:
            continue
        if d_tip > d_pip * 1.18:
            extended += 1
        elif d_tip < d_pip * 1.05:
            curled += 1

    # Kasus 1: Seluruh 4 jari terlipat rapat -> Kepalan (03_fist / 04_fist_moved), BUKAN 01_palm
    if curled == 4:
        for palm_cls in ("01_palm", "08_palm_moved", "07_ok"):
            if palm_cls in idx_map:
                p[idx_map[palm_cls]] *= 0.05
        if "03_fist" in idx_map:
            fist_i = idx_map["03_fist"]
            fm_i = idx_map.get("04_fist_moved")
            if fm_i is None or p[fm_i] < 0.70:
                p[fist_i] = max(p[fist_i] * 2.5, 0.72)

    # Kasus 2: Seluruh 4 jari terbuka penuh -> Telapak Terbuka (01_palm), BUKAN 03_fist
    elif extended == 4:
        for fist_cls in ("03_fist", "04_fist_moved"):
            if fist_cls in idx_map:
                p[idx_map[fist_cls]] *= 0.05
        # Cek rasio lebar vs tinggi tangan agar telapak menyamping (08_palm_moved) tidak tertimpa
        xs = pts[:, 0]
        ys = pts[:, 1]
        aspect_w_h = float(xs.max() - xs.min()) / max(1.0, float(ys.max() - ys.min()))
        if "01_palm" in idx_map and aspect_w_h >= 0.50:
            p[idx_map["01_palm"]] = max(p[idx_map["01_palm"]] * 2.5, 0.75)

    total = float(p.sum())
    if total > 1e-8:
        p /= total
    return p


class HandROIDetector:
    """Detektor ROI tangan real-time berbasis MediaPipe (downscaled 320px) -> Siluet 128x128."""

    def __init__(
        self,
        task_model_path: Path,
        task_model_url: str = DEFAULT_TASK_MODEL_URL,
        detect_width: int = 320,
        min_detection_confidence: float = 0.45,
        min_presence_confidence: float = 0.45,
        min_tracking_confidence: float = 0.45,
        roi_margin_ratio: float = 0.16,
        roi_output_size: int = 128,
        silhouette_mode: bool = True,
        use_skin_refinement: bool = True,
        pure_black_background_mask: bool = True,
        apply_clahe: bool = True,
        nir_background_suppression: Optional[bool] = None,
    ) -> None:
        self.model_path = ensure_hand_landmarker_model(Path(task_model_path), task_model_url)
        self.detect_width = max(160, int(detect_width))
        self.roi_margin_ratio = float(roi_margin_ratio)
        self.roi_output_size = int(roi_output_size)
        self.silhouette_mode = bool(silhouette_mode)
        self.use_skin_refinement = bool(use_skin_refinement)
        self.pure_black_background_mask = (
            bool(nir_background_suppression) if nir_background_suppression is not None else bool(pure_black_background_mask)
        )
        self.apply_clahe = bool(apply_clahe)
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self._last_ts_ms = -1

        base_options = mp.tasks.BaseOptions(model_asset_path=str(self.model_path))
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=float(min_detection_confidence),
            min_hand_presence_confidence=float(min_presence_confidence),
            min_tracking_confidence=float(min_tracking_confidence),
        )
        self._landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)

    def close(self) -> None:
        if hasattr(self, "_landmarker") and self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def _build_unified_roi(
        self,
        frame_bgr: np.ndarray,
        bbox: Tuple[int, int, int, int],
        landmarks_px: List[Tuple[int, int]],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Menghasilkan siluet tangan bersih 1:1 (128x128) yang sinkron dengan siluet Kaggle."""
        x1, y1, x2, y2 = bbox
        crop_bgr = frame_bgr[y1:y2, x1:x2]

        if self.silhouette_mode:
            sil_roi = build_finger_preserving_silhouette(
                crop_bgr=crop_bgr,
                bbox=bbox,
                landmarks_px=landmarks_px,
                use_skin_refinement=self.use_skin_refinement,
            )
            square_sil = embed_roi_into_square(
                sil_roi,
                target_size=self.roi_output_size,
                fill_ratio=0.76,
                blur_ksize=3,
            )
            return sil_roi, square_sil

        # Mode fallback grayscale bermasker hitam (bila silhouette_mode=False)
        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        if self.apply_clahe:
            gray = self._clahe.apply(gray)
        if self.pure_black_background_mask:
            mask = build_pure_black_hand_mask(gray.shape[:2], bbox, landmarks_px)
            gray = np.where(mask > 0, gray, 0).astype(np.uint8)
        square_roi = embed_roi_into_square(gray, target_size=self.roi_output_size, fill_ratio=0.76, blur_ksize=0)
        return gray, square_roi

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int) -> HandROIDetection:
        """Mendeteksi tangan pada frame downscaled 320px lalu membangun siluet ROI 128x128."""
        if timestamp_ms <= self._last_ts_ms:
            timestamp_ms = self._last_ts_ms + 1
        self._last_ts_ms = timestamp_ms

        fh, fw = frame_bgr.shape[:2]
        if fw > self.detect_width:
            scale_det = self.detect_width / float(fw)
            det_w = self.detect_width
            det_h = max(1, int(round(fh * scale_det)))
            small_bgr = cv2.resize(frame_bgr, (det_w, det_h), interpolation=cv2.INTER_LINEAR)
        else:
            small_bgr = frame_bgr

        small_rgb = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=small_rgb)

        result = self._landmarker.detect_for_video(mp_image, timestamp_ms)
        if not result.hand_landmarks:
            return HandROIDetection(found=False)

        hand_lms = result.hand_landmarks[0]
        pts: List[Tuple[int, int]] = []
        xs: List[int] = []
        ys: List[int] = []
        for lm in hand_lms:
            px = int(np.clip(round(lm.x * fw), 0, fw - 1))
            py = int(np.clip(round(lm.y * fh), 0, fh - 1))
            pts.append((px, py))
            xs.append(px)
            ys.append(py)

        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        box_w = max(16, max_x - min_x)
        box_h = max(16, max_y - min_y)
        side = max(box_w, box_h)
        margin = int(round(side * self.roi_margin_ratio))

        cx = (min_x + max_x) // 2
        cy = (min_y + max_y) // 2
        half = side // 2 + margin

        x1 = max(0, cx - half)
        y1 = max(0, cy - half)
        x2 = min(fw, cx + half)
        y2 = min(fh, cy + half)

        if (x2 - x1) < 16 or (y2 - y1) < 16:
            return HandROIDetection(found=False)

        bbox = (x1, y1, x2, y2)
        crop_bgr = frame_bgr[y1:y2, x1:x2].copy()
        roi_gray, square_sil = self._build_unified_roi(frame_bgr, bbox, pts)
        return HandROIDetection(
            found=True,
            bbox=bbox,
            landmarks_px=pts,
            crop_bgr=crop_bgr,
            roi_gray=roi_gray,
            nir_canvas=square_sil,
        )
