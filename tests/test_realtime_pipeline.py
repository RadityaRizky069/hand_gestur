"""Unit test untuk komponen real-time Tahap 5 (ThreadedCamera, Masking ROI, Filter, Kalibrasi)."""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.inference.hand_roi import (
    apply_landmark_disambiguation,
    build_pure_black_hand_mask,
    embed_roi_into_nir_canvas,
)
from src.inference.realtime_webcam import (
    SidebarPanelRenderer,
    ThreadedCamera,
    resolve_checkpoint_and_label,
)
from src.inference.temporal_filter import SmoothedPrediction, TemporalSmoothingFilter
from src.training.calibrate_webcam import finetune_from_webcam_samples
from src.utils.config import PROJECT_ROOT, load_yaml_config


class _MockCapture:
    """Mock cv2.VideoCapture untuk menguji ThreadedCamera tanpa perangkat kamera fisik."""

    def __init__(self, width: int = 640, height: int = 480) -> None:
        self._opened = True
        self._released = False
        self._count = 0
        self._frame = np.full((height, width, 3), 120, dtype=np.uint8)

    def isOpened(self) -> bool:
        return self._opened

    def read(self):
        self._count += 1
        time.sleep(0.005)
        frame = self._frame.copy()
        frame[0, 0, 0] = self._count % 255
        return True, frame

    def get(self, prop_id: int) -> float:
        return 30.0

    def release(self) -> None:
        self._opened = False
        self._released = True


def test_threaded_camera_reads_non_blocking_and_stops_cleanly():
    """Memastikan ThreadedCamera membaca frame di background thread & berhenti rapi."""
    mock_cap = _MockCapture()
    cam = ThreadedCamera(capture=mock_cap).start()
    try:
        assert cam.wait_for_first_frame(timeout_sec=1.0)
        ok1, f1, id1 = cam.read()
        assert ok1 and f1 is not None and f1.shape == (480, 640, 3)
        time.sleep(0.03)
        ok2, f2, id2 = cam.read()
        assert ok2 and f2 is not None and id2 > id1
    finally:
        cam.stop()
    assert mock_cap._released is True


def test_pure_black_hand_mask_zeros_outside_background():
    """Memastikan area di luar mask tangan bernilai tepat 0 (hitam murni) tanpa bocoran latar."""
    bbox = (100, 100, 300, 300)  # ROI 200x200
    # 21 landmark sederhana terpusat di tengah ROI (x ~ 160..240, y ~ 150..250)
    landmarks = [(200, 240)]  # 0: wrist
    for i in range(1, 21):
        finger = (i - 1) // 4
        joint = (i - 1) % 4
        px = 165 + finger * 18
        py = 225 - joint * 20
        landmarks.append((px, py))

    mask = build_pure_black_hand_mask((200, 200), bbox, landmarks)
    assert mask.shape == (200, 200)
    assert mask.dtype == np.uint8

    # Sudut-sudut jauh di luar tangan WAJIB bernilai 0 (hitam murni)
    assert int(mask[0, 0]) == 0
    assert int(mask[0, 199]) == 0
    assert int(mask[199, 0]) == 0
    assert int(mask[199, 199]) == 0

    # Area tengah telapak WAJIB bernilai 255
    assert int(mask[115, 100]) == 255

    # Simulasi penekanan latar belakang pada citra penuh noise 180
    noisy_roi = np.full((200, 200), 180, dtype=np.uint8)
    masked_roi = np.where(mask > 0, noisy_roi, 0).astype(np.uint8)
    assert int(masked_roi[0, 0]) == 0
    assert int(masked_roi[199, 199]) == 0

    canvas = embed_roi_into_nir_canvas(masked_roi)
    assert canvas.shape == (128, 128)
    assert int(canvas[0, 0]) == 0
    assert int(canvas[127, 127]) == 0
    assert int(canvas.max()) >= 170


def test_temporal_filter_responsive_transition_and_manual_reset():
    """Memastikan filter temporal sigap berpindah kelas (9 kelas) dan bersih setelah reset manual."""
    filt = TemporalSmoothingFilter(num_classes=9, method="ema", window_size=4, ema_alpha=0.60, confidence_threshold=0.60)

    p_palm = np.full(9, 0.01, dtype=np.float32)
    p_palm[0] = 0.92
    res1 = filt.update(p_palm)
    assert res1.is_confident and res1.class_id == 0

    # Berpindah ke kelas 6 (07_ok) -> harus cepat berganti dalam <= 2 frame
    p_ok = np.full(9, 0.01, dtype=np.float32)
    p_ok[6] = 0.92
    _ = filt.update(p_ok)
    res2 = filt.update(p_ok)
    assert res2.is_confident and res2.class_id == 6

    # Reset manual (tombol 'c')
    filt.reset()
    res_idle = filt.update_no_hand()
    assert res_idle.class_id is None and res_idle.confidence == 0.0


def test_sidebar_prerendered_renderer_and_checkpoint_resolution(tmp_path):
    """Memastikan SidebarPanelRenderer dan resolve_checkpoint_and_label bekerja konsisten."""
    cfg = load_yaml_config(PROJECT_ROOT / "configs" / "realtime_app.yaml")
    guide = cfg["gesture_guide"]
    class_names = list(guide.keys())

    renderer = SidebarPanelRenderer(height=540, width=360, class_names=class_names, gesture_guide=guide, conf_threshold=0.60)
    assert len(class_names) == 9 and "10_down" not in class_names
    probs = np.zeros(9, dtype=np.float32)
    probs[6] = 0.88
    pred_active = SmoothedPrediction(class_id=6, confidence=0.88, is_confident=True, smoothed_probs=probs)
    img_active = renderer.render(pred_active, hand_found=True)
    img_standby = renderer.render(SmoothedPrediction(None, 0.0, False, np.zeros(9, dtype=np.float32)), hand_found=False)

    assert img_active.shape == (540, 360, 3)
    assert img_standby.shape == (540, 360, 3)
    assert not np.array_equal(img_active, img_standby)

    # Uji prioritas Tahap 8: SELALU Pure Kaggle (tidak auto-load calibrated), kecuali --weights eksplisit
    fake_kaggle = tmp_path / "best_kaggle_zeroshot.pt"
    fake_calib = tmp_path / "best_webcam_calibrated.pt"
    fake_custom = tmp_path / "custom_model.pt"
    fake_kaggle.write_bytes(b"kaggle")
    fake_calib.write_bytes(b"calib")

    cfg_copy = copy.deepcopy(cfg)
    cfg_copy["model"]["kaggle_zeroshot_checkpoint_path"] = str(fake_kaggle)
    cfg_copy["model"]["calibrated_checkpoint_path"] = str(fake_calib)

    p1, lbl1 = resolve_checkpoint_and_label(cfg_copy)
    assert p1 == fake_kaggle and lbl1 == "Pure Kaggle (LeapGestRecog)"

    fake_custom.write_bytes(b"custom")
    p2, lbl2 = resolve_checkpoint_and_label(cfg_copy, weights_override=fake_custom)
    assert p2 == fake_custom and "Custom" in lbl2


def test_calibration_finetune_pipeline_smoke(tmp_path):
    """Smoke test cepat fine-tuning kalibrasi (2 epoch) tanpa menyentuh checkpoint asli."""
    cfg = copy.deepcopy(load_yaml_config(PROJECT_ROOT / "configs" / "realtime_app.yaml"))
    base_ckpt = PROJECT_ROOT / "models" / "checkpoints" / "best_baseline_cnn.pt"
    if not base_ckpt.is_file():
        pytest.skip("Checkpoint baseline belum tersedia.")

    sample_dir = tmp_path / "webcam_rgb"
    for cls_idx, cls_name in enumerate(["01_palm", "07_ok"]):
        cdir = sample_dir / cls_name
        cdir.mkdir(parents=True, exist_ok=True)
        for i in range(6):
            canvas = np.zeros((128, 128), dtype=np.uint8)
            if cls_idx == 0:
                canvas[16:112, 24:104] = 200
            else:
                canvas[20:108, 28:100] = 220
                canvas[44:84, 48:80] = 0
            cv2.imwrite(str(cdir / f"calib_{i:02d}.png"), canvas)

    out_ckpt = tmp_path / "best_webcam_calibrated.pt"
    out_metrics = tmp_path / "webcam_calibration.json"
    cfg["calibration"]["output_dir"] = str(sample_dir)
    cfg["calibration"]["metrics_path"] = str(out_metrics)
    cfg["calibration"]["finetune_batch_size"] = 4
    cfg["model"]["baseline_checkpoint_path"] = str(base_ckpt)
    cfg["model"]["calibrated_checkpoint_path"] = str(out_ckpt)

    summary = finetune_from_webcam_samples(cfg, epochs_override=2)
    assert out_ckpt.is_file()
    assert out_metrics.is_file()
    assert summary["train_samples"] > 0 and summary["val_samples"] > 0
    saved = json.loads(out_metrics.read_text(encoding="utf-8"))
    assert "best_validation_metrics" in saved


def test_landmark_disambiguation_guarantees_fist_and_palm():
    """Memastikan disambiguasi landmark mencegah kepalan (03_fist) tertukar dengan telapak (01_palm)."""
    from src.utils.labels import get_class_names

    class_names = get_class_names()
    # 1. Simulasi tangan mengepal (tip lebih dekat ke pergelangan daripada PIP)
    fist_lms = [(200, 300)] * 21
    for pip_i, tip_i, x in [(6, 8, 170), (10, 12, 190), (14, 16, 210), (18, 20, 230)]:
        fist_lms[pip_i] = (x, 200)   # dist = 100
        fist_lms[tip_i] = (x, 235)   # dist = 65 (curled)
    raw_confused = np.full(9, 0.02, dtype=np.float32)
    raw_confused[0] = 0.84  # CNN keliru menebak 01_palm
    fixed_fist = apply_landmark_disambiguation(raw_confused, fist_lms, class_names)
    assert class_names[int(np.argmax(fixed_fist))] == "03_fist"

    # 2. Simulasi telapak terbuka (tip jauh lebih jauh dari pergelangan daripada PIP)
    palm_lms = [(200, 300)] * 21
    for pip_i, tip_i, x in [(6, 8, 140), (10, 12, 180), (14, 16, 220), (18, 20, 260)]:
        palm_lms[pip_i] = (x, 210)   # dist ~ 95
        palm_lms[tip_i] = (x, 120)   # dist ~ 185 (extended)
    raw_confused_palm = np.full(9, 0.02, dtype=np.float32)
    raw_confused_palm[2] = 0.84  # CNN keliru menebak 03_fist
    fixed_palm = apply_landmark_disambiguation(raw_confused_palm, palm_lms, class_names)
    assert class_names[int(np.argmax(fixed_palm))] == "01_palm"
