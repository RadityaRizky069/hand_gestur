"""Skrip Kalibrasi & Fine-Tuning Cepat Webcam (PyTorch CUDA RTX 4050).

Menjembatani domain shift antara dataset NIR bottom-up (LeapGestRecog) dengan webcam RGB
front-facing milik pengguna melalui 2 langkah cepat dalam 1 perintah:
1. Perekaman interaktif sampel ROI tangan (berlatar hitam murni hasil MediaPipe) langsung
   dari webcam pengguna ke `data/raw/webcam_rgb/<nama_kelas>/`:
     - Tekan angka `1`..`9`, `0` untuk memilih kelas (1=01_palm .. 9=09_c, 0=10_down)
     - Atau biarkan mode otomatis berurutan (tekan `a` untuk toggle auto-advance)
     - Tekan `SPACE` untuk burst-capture ~60 frame per gesture
     - Tekan `r` untuk mengulang/menghapus sampel kelas yang sedang dipilih
     - Tekan `t` (atau setelah semua 10 kelas terisi) untuk memulai fine-tuning cepat
2. Fine-tuning PyTorch CUDA pada `models/checkpoints/best_baseline_cnn.pt` (18 epoch,
   lr=3e-4, augmentasi ringan, AMP) dan menyimpan bobot hasil kalibrasi ke
   `models/checkpoints/best_webcam_calibrated.pt` + metrik validasi ke
   `reports/metrics/webcam_calibration.json`.

Penggunaan:
    Mode interaktif lengkap (rekam + langsung fine-tuning):
        python src/training/calibrate_webcam.py --config configs/realtime_app.yaml
    Fine-tuning ulang saja dari sampel yang sudah terekam di data/raw/webcam_rgb/:
        python src/training/calibrate_webcam.py --train-only
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.transforms import (  # noqa: E402
    apply_resize_strategy,
    build_eval_transform,
    build_train_transform,
)
from src.inference.hand_roi import HAND_CONNECTIONS, HandROIDetection, HandROIDetector  # noqa: E402
from src.inference.realtime_webcam import ThreadedCamera, _build_hand_detector  # noqa: E402
from src.models.baseline_cnn import build_baseline_cnn_from_config  # noqa: E402
from src.utils.config import load_yaml_config, resolve_project_path  # noqa: E402
from src.utils.seed import seed_everything  # noqa: E402

# Pemetaan tombol keyboard angka -> indeks kelas (0..9)
KEY_TO_CLASS_IDX = {
    ord("1"): 0,
    ord("2"): 1,
    ord("3"): 2,
    ord("4"): 3,
    ord("5"): 4,
    ord("6"): 5,
    ord("7"): 6,
    ord("8"): 7,
    ord("9"): 8,
    ord("0"): 9,
}


class InMemoryCalibrationDataset(Dataset):
    """Dataset PyTorch ringkas di RAM untuk fine-tuning cepat sampel kalibrasi webcam."""

    def __init__(self, images: List[np.ndarray], labels: List[int], transform: Any) -> None:
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        tensor = self.transform(self.images[idx])
        return tensor, int(self.labels[idx])


def _count_existing_samples(output_dir: Path, class_names: List[str]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for cls_name in class_names:
        cdir = output_dir / cls_name
        counts[cls_name] = len(list(cdir.glob("*.png"))) if cdir.is_dir() else 0
    return counts


def _draw_calibration_ui(
    frame_bgr: np.ndarray,
    detection: HandROIDetection,
    class_names: List[str],
    guide: Dict[str, Dict[str, str]],
    active_idx: int,
    counts: Dict[str, int],
    target_per_class: int,
    is_capturing: bool,
    captured_burst: int,
    auto_advance: bool,
    sidebar_w: int = 360,
) -> np.ndarray:
    """Merender tampilan kalibrasi webcam split-screen dengan progress tiap kelas."""
    canvas = frame_bgr.copy()
    h, w = canvas.shape[:2]

    active_cls = class_names[active_idx]
    info = guide.get(active_cls, {"action": active_cls, "description": active_cls})

    if detection.found and detection.bbox is not None:
        x1, y1, x2, y2 = detection.bbox
        col = (80, 235, 100) if is_capturing else (240, 180, 60)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), col, 2)
        if detection.landmarks_px:
            for a, b in HAND_CONNECTIONS:
                cv2.line(canvas, detection.landmarks_px[a], detection.landmarks_px[b], (210, 225, 235), 1, cv2.LINE_AA)

    # Header instruksi atas kamera
    cv2.rectangle(canvas, (0, 0), (w, 72), (24, 20, 18), -1)
    cv2.putText(
        canvas,
        f"KALIBRASI KELAS [{active_idx + 1}/10]: {info['action']} - {info['description']} ({active_cls})",
        (14, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        (95, 225, 110) if is_capturing else (245, 247, 250),
        2,
        cv2.LINE_AA,
    )
    if is_capturing:
        sub = f"MEREKAM BURST... {captured_burst}/{target_per_class} frame (gerakkan sedikit sudut/jarak tangan)"
        sub_col = (80, 235, 100)
    else:
        sub = (
            f"Tunjukkan pose '{info['description']}', lalu tekan [SPACE] untuk rekam {target_per_class} frame "
            f"(Auto-Next: {'ON' if auto_advance else 'OFF'})"
        )
        sub_col = (180, 205, 235)
    cv2.putText(canvas, sub, (14, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.42, sub_col, 1, cv2.LINE_AA)

    # Preview ROI kotak persegi 1:1 berlatar hitam murni di pojok kanan bawah kamera
    prev_w, prev_h = 112, 112
    px1, py1 = w - prev_w - 14, h - prev_h - 44
    if detection.found and detection.nir_canvas is not None:
        roi_s = cv2.resize(detection.nir_canvas, (prev_w, prev_h), interpolation=cv2.INTER_AREA)
        roi_bgr = cv2.cvtColor(roi_s, cv2.COLOR_GRAY2BGR)
    else:
        roi_bgr = np.full((prev_h, prev_w, 3), 12, dtype=np.uint8)
        cv2.putText(roi_bgr, "ROI 1:1", (28, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 165, 175), 1)
    canvas[py1 : py1 + prev_h, px1 : px1 + prev_w] = roi_bgr
    cv2.rectangle(canvas, (px1, py1), (px1 + prev_w, py1 + prev_h), (240, 165, 65), 1)
    cv2.putText(canvas, "ROI 1:1 Direkam", (px1, py1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (240, 245, 250), 1, cv2.LINE_AA)

    # Footer kontrol kamera
    cv2.rectangle(canvas, (0, h - 34), (w, h), (22, 18, 16), -1)
    cv2.putText(
        canvas,
        "[SPACE] Rekam  |  [1-9,0] Pilih Kelas  |  [R] Ulang Kelas  |  [T] Mulai Fine-Tune  |  [Q] Keluar",
        (12, h - 11),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.41,
        (200, 210, 220),
        1,
        cv2.LINE_AA,
    )

    # Sidebar progress 10 kelas di sisi kanan
    panel = np.full((h, sidebar_w, 3), (32, 24, 20), dtype=np.uint8)
    cv2.rectangle(panel, (0, 0), (sidebar_w, 54), (42, 32, 26), -1)
    total_done_classes = sum(1 for c in class_names if counts.get(c, 0) >= target_per_class)
    cv2.putText(panel, "PROGRES REKAMAN KALIBRASI", (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (245, 247, 250), 2, cv2.LINE_AA)
    cv2.putText(
        panel,
        f"Selesai: {total_done_classes}/10 kelas (Target: {target_per_class}/kelas)",
        (14, 44),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (95, 225, 110) if total_done_classes == len(class_names) else (60, 190, 245),
        1,
        cv2.LINE_AA,
    )

    top_y = 62
    row_step = (h - top_y - 34) // max(1, len(class_names))
    card_h = max(32, row_step - 4)

    for idx, cls_name in enumerate(class_names):
        y1 = top_y + idx * row_step
        y2 = y1 + card_h
        cnt = counts.get(cls_name, 0)
        is_sel = idx == active_idx
        is_done = cnt >= target_per_class
        c_info = guide.get(cls_name, {"action": cls_name, "description": cls_name})

        bg = (68, 52, 34) if is_sel else ((38, 66, 36) if is_done else (48, 38, 32))
        cv2.rectangle(panel, (10, y1), (sidebar_w - 10, y2), bg, -1)
        border = (240, 180, 60) if is_sel else ((95, 225, 110) if is_done else (65, 55, 48))
        cv2.rectangle(panel, (10, y1), (sidebar_w - 10, y2), border, 2 if is_sel else 1)

        key_lbl = "0" if idx == 9 else str(idx + 1)
        cv2.putText(
            panel,
            f"[{key_lbl}] {c_info['action']}",
            (18, y1 + 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (255, 255, 255),
            2 if is_sel else 1,
            cv2.LINE_AA,
        )
        cv2.putText(
            panel,
            f"{cnt:3d}/{target_per_class}",
            (sidebar_w - 72, y1 + 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            (95, 225, 110) if is_done else (220, 225, 235),
            2 if is_done else 1,
            cv2.LINE_AA,
        )
        cv2.putText(
            panel,
            f"{c_info['description']} ({cls_name})",
            (18, y1 + 31),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.36,
            (185, 195, 205),
            1,
            cv2.LINE_AA,
        )

    cv2.putText(
        panel,
        "[A] Toggle Auto-Next  |  [T] Train Sekarang",
        (16, h - 11),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.40,
        (170, 178, 190),
        1,
        cv2.LINE_AA,
    )
    return np.hstack([canvas, panel])


def capture_webcam_calibration_samples(
    app_cfg: Dict[str, Any],
    camera_index_override: Optional[int] = None,
) -> bool:
    """Menjalankan sesi perekaman interaktif ROI tangan untuk kalibrasi webcam."""
    cam_cfg = app_cfg["camera"]
    cal_cfg = app_cfg["calibration"]
    guide = app_cfg["gesture_guide"]
    class_names = list(guide.keys())

    output_dir = resolve_project_path(cal_cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    for cls_name in class_names:
        (output_dir / cls_name).mkdir(parents=True, exist_ok=True)

    target_per_class = int(cal_cfg.get("frames_per_class", 60))
    interval = max(1, int(cal_cfg.get("capture_interval_frames", 1)))
    disp_w = int(cam_cfg["display_width"])
    disp_h = int(cam_cfg["display_height"])
    mirror = bool(cam_cfg.get("mirror_horizontal", True))

    detector = _build_hand_detector(app_cfg)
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
        return False

    if not camera.wait_for_first_frame(timeout_sec=3.5):
        camera.stop()
        detector.close()
        print("[ERROR] Timeout menunggu frame pertama dari webcam.")
        return False

    counts = _count_existing_samples(output_dir, class_names)
    # Pilih kelas pertama yang belum penuh
    active_idx = next((i for i, c in enumerate(class_names) if counts[c] < target_per_class), 0)
    auto_advance = True
    is_capturing = False
    burst_captured = 0
    frame_tick = 0
    trigger_training = False

    win_name = "Kalibrasi Cepat Webcam - Tekan [SPACE] Rekam, [T] Fine-Tune"
    start_t = time.perf_counter()
    last_fid = -1

    print("[INFO] Jendela kalibrasi aktif. Ikuti instruksi di layar untuk merekam sampel ROI tangan.")
    try:
        while True:
            ok, frame, fid = camera.read(copy=True)
            if not ok or frame is None:
                time.sleep(0.002)
                continue
            if fid == last_fid:
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q") or key == 27:
                    break
                continue
            last_fid = fid
            frame_tick += 1

            if mirror:
                frame = cv2.flip(frame, 1)
            if frame.shape[1] != disp_w or frame.shape[0] != disp_h:
                frame = cv2.resize(frame, (disp_w, disp_h), interpolation=cv2.INTER_LINEAR)

            ts_ms = int((time.perf_counter() - start_t) * 1000.0)
            detection = detector.detect(frame, timestamp_ms=ts_ms)

            active_cls = class_names[active_idx]
            if is_capturing and detection.found and detection.nir_canvas is not None:
                if (frame_tick % interval) == 0:
                    ts_tag = int(time.time() * 1000)
                    save_path = output_dir / active_cls / f"calib_{active_cls}_{ts_tag}_{burst_captured:03d}.png"
                    cv2.imwrite(str(save_path), detection.nir_canvas)
                    burst_captured += 1
                    counts[active_cls] += 1

                    if burst_captured >= target_per_class:
                        is_capturing = False
                        burst_captured = 0
                        print(f"[OK] Selesai merekam {active_cls} (total: {counts[active_cls]} frame).")
                        if auto_advance:
                            next_idx = next(
                                (i for i in range(active_idx + 1, len(class_names)) if counts[class_names[i]] < target_per_class),
                                None,
                            )
                            if next_idx is not None:
                                active_idx = next_idx
                            elif all(counts[c] >= target_per_class for c in class_names):
                                print("[INFO] Seluruh 10 kelas selesai direkam! Memulai fine-tuning cepat...")
                                trigger_training = True
                                break

            ui_img = _draw_calibration_ui(
                frame_bgr=frame,
                detection=detection,
                class_names=class_names,
                guide=guide,
                active_idx=active_idx,
                counts=counts,
                target_per_class=target_per_class,
                is_capturing=is_capturing,
                captured_burst=burst_captured,
                auto_advance=auto_advance,
            )
            cv2.imshow(win_name, ui_img)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:
                break
            elif key == ord(" "):
                if not is_capturing:
                    is_capturing = True
                    burst_captured = 0
                    print(f"[INFO] Burst-capture dimulai untuk {active_cls} ({target_per_class} frame)...")
                else:
                    is_capturing = False
            elif key in KEY_TO_CLASS_IDX:
                is_capturing = False
                burst_captured = 0
                active_idx = KEY_TO_CLASS_IDX[key]
            elif key == ord("a"):
                auto_advance = not auto_advance
            elif key == ord("r"):
                is_capturing = False
                burst_captured = 0
                for fp in (output_dir / active_cls).glob("*.png"):
                    fp.unlink()
                counts[active_cls] = 0
                print(f"[INFO] Sampel kelas {active_cls} dihapus; siap direkam ulang.")
            elif key == ord("t"):
                trigger_training = True
                break
    finally:
        camera.stop()
        detector.close()
        cv2.destroyAllWindows()

    return trigger_training


def finetune_from_webcam_samples(
    app_cfg: Dict[str, Any],
    epochs_override: Optional[int] = None,
) -> Dict[str, Any]:
    """Menjalankan fine-tuning cepat PyTorch CUDA dari sampel ROI di data/raw/webcam_rgb/."""
    seed_everything(42)

    m_cfg = app_cfg["model"]
    cal_cfg = app_cfg["calibration"]
    guide = app_cfg["gesture_guide"]
    class_names = list(guide.keys())

    base_ckpt_path = resolve_project_path(
        m_cfg.get("baseline_checkpoint_path", m_cfg.get("checkpoint_path", "models/checkpoints/best_baseline_cnn.pt"))
    )
    out_ckpt_path = resolve_project_path(
        m_cfg.get("calibrated_checkpoint_path", "models/checkpoints/best_webcam_calibrated.pt")
    )
    sample_dir = resolve_project_path(cal_cfg["output_dir"])
    metrics_path = resolve_project_path(cal_cfg.get("metrics_path", "reports/metrics/webcam_calibration.json"))

    if not base_ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint baseline tidak ditemukan: {base_ckpt_path}")

    # Muat seluruh sampel ROI per kelas dengan split blok temporal (80% awal train, 20% akhir val)
    val_ratio = float(cal_cfg.get("val_ratio", 0.2))
    train_imgs: List[np.ndarray] = []
    train_lbls: List[int] = []
    val_imgs: List[np.ndarray] = []
    val_lbls: List[int] = []
    per_class_counts: Dict[str, int] = {}

    for cls_id, cls_name in enumerate(class_names):
        cdir = sample_dir / cls_name
        files = sorted(cdir.glob("*.png")) if cdir.is_dir() else []
        loaded_cls: List[np.ndarray] = []
        for fp in files:
            im = cv2.imread(str(fp), cv2.IMREAD_GRAYSCALE)
            if im is not None and im.size > 0:
                loaded_cls.append(im)

        per_class_counts[cls_name] = len(loaded_cls)
        if len(loaded_cls) < 2:
            continue

        n_val = max(1, int(round(len(loaded_cls) * val_ratio)))
        n_train = len(loaded_cls) - n_val
        train_imgs.extend(loaded_cls[:n_train])
        train_lbls.extend([cls_id] * n_train)
        val_imgs.extend(loaded_cls[n_train:])
        val_lbls.extend([cls_id] * n_val)

    active_classes = [c for c, n in per_class_counts.items() if n >= 2]
    if len(active_classes) < 2 or len(train_imgs) < 4:
        raise RuntimeError(
            f"Sampel kalibrasi belum cukup pada {sample_dir} (ditemukan: {per_class_counts}). "
            "Rekam minimal 2 kelas dengan beberapa sampel per kelas terlebih dahulu."
        )

    device = torch.device("cuda" if (m_cfg.get("use_cuda_if_available", True) and torch.cuda.is_available()) else "cpu")
    use_amp = bool(m_cfg.get("use_amp", True)) and device.type == "cuda"
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"

    base_ckpt = torch.load(base_ckpt_path, map_location=device, weights_only=False)
    train_cfg = copy.deepcopy(base_ckpt["config"])

    # Hitung mean & std normalisasi HANYA dari sampel kalibrasi train
    pp_cfg = train_cfg["preprocessing"]
    in_h = int(pp_cfg["input_height"])
    in_w = int(pp_cfg["input_width"])
    strategy = str(pp_cfg["resize_strategy"])
    pad_val = int(pp_cfg.get("pad_value", 0))

    pix_sum = 0.0
    pix_sq = 0.0
    pix_cnt = 0
    for im in train_imgs:
        rz = apply_resize_strategy(im, in_h, in_w, strategy="direct_resize", pad_value=pad_val)
        arr = rz.astype(np.float64) / 255.0
        pix_sum += float(arr.sum())
        pix_sq += float(np.square(arr).sum())
        pix_cnt += int(arr.size)

    cal_mean = pix_sum / max(1, pix_cnt)
    cal_std = float(np.sqrt(max(1e-8, (pix_sq / max(1, pix_cnt)) - cal_mean ** 2)))
    norm_stats = {"mean": [round(cal_mean, 6)], "std": [round(cal_std, 6)]}

    # Augmentasi ringan khusus fine-tuning webcam (ROI sudah tight-cropped 1:1 128x128)
    train_cfg["augmentation"] = {
        "enabled": True,
        "rotation_limit_deg": 20,
        "shift_limit": 0.08,
        "scale_limit": 0.12,
        "shear_limit_deg": 6,
        "brightness_limit": 0.20,
        "contrast_limit": 0.20,
        "affine_prob": 0.75,
        "brightness_contrast_prob": 0.5,
        "coarse_dropout_prob": 0.25,
        "horizontal_flip_prob": 0.0,
    }

    train_tf = build_train_transform(train_cfg, norm_stats=norm_stats, skip_crop_resize=True)
    eval_tf = build_eval_transform(train_cfg, norm_stats=norm_stats, skip_crop_resize=True)

    batch_size = min(int(cal_cfg.get("finetune_batch_size", 32)), len(train_imgs))
    train_loader = DataLoader(
        InMemoryCalibrationDataset(train_imgs, train_lbls, train_tf),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        InMemoryCalibrationDataset(val_imgs, val_lbls, eval_tf),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    model = build_baseline_cnn_from_config(train_cfg).to(device)
    model.load_state_dict(base_ckpt["model_state_dict"])

    epochs = int(epochs_override if epochs_override is not None else cal_cfg.get("finetune_epochs", 18))
    lr = float(cal_cfg.get("finetune_lr", 3e-4))
    wd = float(cal_cfg.get("finetune_weight_decay", 5e-4))

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    print(
        f"\n[INFO] Memulai Fine-Tuning Kalibrasi Webcam pada {device_name} (AMP={use_amp}) | "
        f"Train={len(train_imgs)}, Val={len(val_imgs)}, Epochs={epochs}, LR={lr}"
    )

    best_val_f1 = -1.0
    best_val_loss = float("inf")
    best_state = None
    best_metrics: Dict[str, float] = {}
    best_epoch = 0

    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        for bx, by in train_loader:
            bx = bx.to(device, non_blocking=True)
            by = by.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(bx)
                loss = criterion(logits, by)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            tr_loss_sum += float(loss.item()) * by.size(0)
        scheduler.step()

        model.eval()
        val_loss_sum = 0.0
        v_preds: List[int] = []
        v_true: List[int] = []
        with torch.no_grad():
            for bx, by in val_loader:
                bx = bx.to(device, non_blocking=True)
                by = by.to(device, non_blocking=True)
                with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                    logits = model(bx)
                    loss = criterion(logits, by)
                val_loss_sum += float(loss.item()) * by.size(0)
                v_preds.extend(logits.argmax(dim=1).cpu().tolist())
                v_true.extend(by.cpu().tolist())

        tr_loss = tr_loss_sum / max(1, len(train_imgs))
        v_loss = val_loss_sum / max(1, len(val_imgs))
        v_acc = float(accuracy_score(v_true, v_preds))
        v_prec = float(precision_score(v_true, v_preds, average="macro", zero_division=0))
        v_rec = float(recall_score(v_true, v_preds, average="macro", zero_division=0))
        v_f1 = float(f1_score(v_true, v_preds, average="macro", zero_division=0))

        improved = (v_f1 > best_val_f1 + 1e-4) or (abs(v_f1 - best_val_f1) <= 1e-4 and v_loss < best_val_loss)
        tag = ""
        if improved:
            best_val_f1 = v_f1
            best_val_loss = v_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            best_metrics = {
                "val_loss": round(v_loss, 5),
                "val_accuracy": round(v_acc, 5),
                "val_macro_precision": round(v_prec, 5),
                "val_macro_recall": round(v_rec, 5),
                "val_macro_f1": round(v_f1, 5),
            }
            tag = " *BEST*"

        print(
            f"Epoch {epoch:02d}/{epochs:02d} | tr_loss={tr_loss:.4f} | "
            f"val_loss={v_loss:.4f} val_acc={v_acc*100:5.1f}% val_prec={v_prec*100:5.1f}% val_f1={v_f1*100:5.1f}%{tag}"
        )

    duration = time.perf_counter() - t0
    out_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": best_state if best_state is not None else model.state_dict(),
            "config": train_cfg,
            "norm_stats": norm_stats,
            "class_names": class_names,
            "model_tag": "Webcam Calibrated",
            "source_baseline_checkpoint": str(base_ckpt_path),
            "best_epoch": best_epoch,
            "calibration_metrics": best_metrics,
            "calibration_duration_sec": round(duration, 2),
            "device_name": device_name,
        },
        out_ckpt_path,
    )

    summary = {
        "calibrated_at_utc": datetime.now(timezone.utc).isoformat(),
        "device_name": device_name,
        "use_amp": use_amp,
        "source_baseline_checkpoint": str(base_ckpt_path),
        "calibrated_checkpoint_path": str(out_ckpt_path),
        "train_samples": len(train_imgs),
        "val_samples": len(val_imgs),
        "per_class_sample_counts": per_class_counts,
        "norm_stats_train": norm_stats,
        "epochs": epochs,
        "best_epoch": best_epoch,
        "duration_sec": round(duration, 2),
        "best_validation_metrics": best_metrics,
    }

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n[OK] Kalibrasi selesai dalam {duration:.2f} detik!")
    print(f"[OK] Model terkalibrasi : {out_ckpt_path}")
    print(
        f"[OK] Validasi kalibrasi : Acc={best_metrics['val_accuracy']*100:.2f}% | "
        f"Macro Prec={best_metrics['val_macro_precision']*100:.2f}% | "
        f"Macro F1={best_metrics['val_macro_f1']*100:.2f}%"
    )
    print(f"[OK] Metrik disimpan ke : {metrics_path}")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Kalibrasi & Fine-Tuning Cepat Webcam untuk Gesture CNN.")
    parser.add_argument("--config", type=Path, default=Path("configs/realtime_app.yaml"))
    parser.add_argument("--camera", type=int, default=None, help="Override indeks kamera webcam (default: 0).")
    parser.add_argument("--train-only", action="store_true", help="Langsung fine-tuning dari sampel di data/raw/webcam_rgb/.")
    parser.add_argument("--epochs", type=int, default=None, help="Override jumlah epoch fine-tuning (default: 18).")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    app_cfg = load_yaml_config(args.config)

    if args.train_only:
        finetune_from_webcam_samples(app_cfg, epochs_override=args.epochs)
        return 0

    should_train = capture_webcam_calibration_samples(app_cfg, camera_index_override=args.camera)
    if should_train:
        finetune_from_webcam_samples(app_cfg, epochs_override=args.epochs)
    else:
        print("[INFO] Kalibrasi ditutup tanpa menjalankan fine-tuning. Gunakan --train-only bila ingin melatih sampel tersimpan.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
