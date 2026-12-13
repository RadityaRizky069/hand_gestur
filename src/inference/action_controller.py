"""Controller Aksi Sistem & Media Windows Real-Time (Global Media Keys + Brave/YouTube).

Tahap 7 Proyek Real-Time Hand Gesture Recognition:
- Mengirim Global Media Keys via Windows API (`ctypes.windll.user32.keybd_event`) agar
  kontrol pemutaran YouTube di browser Brave tetap berjalan mulus meskipun jendela
  aplikasi webcam sedang aktif/fokus.
- Menerapkan mekanisme Anti-Spam & Stabilitas:
  * Hold-to-Trigger (~0.45 detik): gesture harus stabil sebelum aksi dieksekusi.
  * Cooldown Diskrit (1.5 detik): untuk Play/Pause, Mute, Next, Prev, Seek, Screenshot.
  * Cooldown Kontinu (0.25 detik): untuk Volume Up & Volume Down agar naik/turun bertahap.
- Screenshot (`09_c`) dieksekusi pada background thread menggunakan `PIL.ImageGrab` agar
  tidak pernah mengganggu kelancaran loop 30 FPS.
"""

from __future__ import annotations

import ctypes
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Optional

# Windows Virtual-Key Codes (User32)
VK_VOLUME_MUTE = 0xAD
VK_VOLUME_DOWN = 0xAE
VK_VOLUME_UP = 0xAF
VK_MEDIA_NEXT_TRACK = 0xB0
VK_MEDIA_PREV_TRACK = 0xB1
VK_MEDIA_PLAY_PAUSE = 0xB3
VK_RIGHT = 0x27

KEYEVENTF_EXTENDEDKEY = 0x0001
KEYEVENTF_KEYUP = 0x0002

from src.utils.labels import get_action_map

DEFAULT_ACTION_MAP: Dict[str, Dict[str, str]] = get_action_map()


@dataclass
class ActionStatus:
    """Status evaluasi kontrol aksi pada satu frame untuk kebutuhan feedback UI."""

    enabled: bool
    active_class: Optional[str]
    hold_progress: float
    cooldown_remaining: float
    triggered: bool
    triggered_action_label: Optional[str]
    toast_message: Optional[str]


def send_windows_vk(vk_code: int) -> bool:
    """Mengirim satu ketukan tombol virtual Windows (press + release) via user32.keybd_event."""
    if sys.platform != "win32":
        return False
    user32 = ctypes.windll.user32
    flags_down = KEYEVENTF_EXTENDEDKEY
    flags_up = KEYEVENTF_EXTENDEDKEY | KEYEVENTF_KEYUP
    user32.keybd_event(int(vk_code), 0, flags_down, 0)
    user32.keybd_event(int(vk_code), 0, flags_up, 0)
    return True


def get_foreground_window_title() -> str:
    """Mengambil judul jendela Windows yang sedang aktif/fokus (untuk deteksi fokus Brave)."""
    if sys.platform != "win32":
        return ""
    try:
        user32 = ctypes.windll.user32
        hwnd = user32.GetForegroundWindow()
        if not hwnd:
            return ""
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return ""
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        return str(buf.value)
    except Exception:
        return ""


def capture_screenshot_async(screenshots_dir: Path) -> Path:
    """Mengambil tangkapan layar penuh pada background thread agar tidak memblokir loop 30 FPS."""
    screenshots_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    out_path = screenshots_dir / f"screenshot_{ts}.png"

    def _worker() -> None:
        try:
            from PIL import ImageGrab

            img = ImageGrab.grab()
            img.save(str(out_path))
        except Exception as exc:
            print(f"[PERINGATAN] Gagal mengambil screenshot: {exc}")

    threading.Thread(target=_worker, daemon=True).start()
    return out_path


class ActionController:
    """Mesin status eksekusi aksi gesture dengan Hold-to-Trigger, Cooldown, dan toggle ON/OFF."""

    def __init__(
        self,
        enabled: bool = True,
        hold_seconds: float = 0.45,
        discrete_cooldown: float = 1.5,
        continuous_cooldown: float = 0.25,
        toast_duration_sec: float = 1.2,
        screenshots_dir: Path | str = Path("reports/screenshots"),
        action_map: Optional[Dict[str, Dict[str, str]]] = None,
        dry_run: bool = False,
        key_sender: Optional[Callable[[int], Any]] = None,
        foreground_title_provider: Optional[Callable[[], str]] = None,
        screenshot_handler: Optional[Callable[[Path], Any]] = None,
    ) -> None:
        self.enabled = bool(enabled)
        self.hold_seconds = max(0.0, float(hold_seconds))
        self.discrete_cooldown = max(0.0, float(discrete_cooldown))
        self.continuous_cooldown = max(0.0, float(continuous_cooldown))
        self.toast_duration_sec = max(0.1, float(toast_duration_sec))
        self.screenshots_dir = Path(screenshots_dir)
        self.action_map = dict(action_map) if action_map is not None else dict(DEFAULT_ACTION_MAP)
        self.dry_run = bool(dry_run)

        self._key_sender = key_sender if key_sender is not None else send_windows_vk
        self._fg_provider = (
            foreground_title_provider if foreground_title_provider is not None else get_foreground_window_title
        )
        self._screenshot_handler = (
            screenshot_handler if screenshot_handler is not None else capture_screenshot_async
        )

        self._held_class: Optional[str] = None
        self._hold_start_t: float = 0.0
        self._last_trigger_by_class: Dict[str, float] = {}
        self._toast_message: Optional[str] = None
        self._toast_until: float = 0.0

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = bool(enabled)
        if not self.enabled:
            self.reset_hold()

    def toggle_enabled(self) -> bool:
        self.set_enabled(not self.enabled)
        return self.enabled

    def reset_hold(self) -> None:
        """Mereset status penahanan gesture (mis. saat tombol 'c' ditekan atau tangan hilang)."""
        self._held_class = None
        self._hold_start_t = 0.0

    def _get_cooldown_for_mode(self, mode: str) -> float:
        return self.continuous_cooldown if str(mode).lower() == "continuous" else self.discrete_cooldown

    def _execute_action(self, class_name: str, action_info: Dict[str, str]) -> str:
        """Menjalankan aksi sistem nyata (atau simulasi saat dry_run=True) dan mengembalikan label."""
        atype = str(action_info.get("type", "")).lower()
        label = str(action_info.get("label", atype.upper()))

        if atype == "play_pause":
            if not self.dry_run:
                self._key_sender(VK_MEDIA_PLAY_PAUSE)
            return label

        if atype == "volume_up":
            if not self.dry_run:
                self._key_sender(VK_VOLUME_UP)
            return label

        if atype == "volume_down":
            if not self.dry_run:
                self._key_sender(VK_VOLUME_DOWN)
            return label

        if atype == "mute":
            if not self.dry_run:
                self._key_sender(VK_VOLUME_MUTE)
            return label

        if atype == "next_track":
            if not self.dry_run:
                self._key_sender(VK_MEDIA_NEXT_TRACK)
            return label

        if atype == "prev_track":
            if not self.dry_run:
                self._key_sender(VK_MEDIA_PREV_TRACK)
            return label

        if atype == "seek_forward":
            fg_title = self._fg_provider().lower()
            is_brave_or_yt = ("brave" in fg_title) or ("youtube" in fg_title)
            vk = VK_RIGHT if is_brave_or_yt else VK_MEDIA_NEXT_TRACK
            if not self.dry_run:
                self._key_sender(vk)
            return "SEEK FORWARD +5s" if is_brave_or_yt else "NEXT VIDEO (Fallback)"

        if atype == "screenshot":
            if not self.dry_run:
                self._screenshot_handler(self.screenshots_dir)
            return label

        return label

    def update(self, class_name: Optional[str], now: Optional[float] = None) -> ActionStatus:
        """Memperbarui state hold-to-trigger dan cooldown untuk frame saat ini."""
        t = time.perf_counter() if now is None else float(now)

        # Bersihkan toast jika sudah melewati durasi tampilan
        if self._toast_message is not None and t >= self._toast_until:
            self._toast_message = None

        if not self.enabled:
            self.reset_hold()
            return ActionStatus(
                enabled=False,
                active_class=class_name,
                hold_progress=0.0,
                cooldown_remaining=0.0,
                triggered=False,
                triggered_action_label=None,
                toast_message=self._toast_message,
            )

        if class_name is None or class_name not in self.action_map:
            self.reset_hold()
            return ActionStatus(
                enabled=True,
                active_class=None,
                hold_progress=0.0,
                cooldown_remaining=0.0,
                triggered=False,
                triggered_action_label=None,
                toast_message=self._toast_message,
            )

        action_info = self.action_map[class_name]
        mode = str(action_info.get("mode", "discrete")).lower()
        cooldown_sec = self._get_cooldown_for_mode(mode)

        # Mulai penghitungan hold baru jika gesture berbeda dari frame sebelumnya
        if class_name != self._held_class:
            self._held_class = class_name
            self._hold_start_t = t

        held_elapsed = max(0.0, t - self._hold_start_t)
        hold_progress = 1.0 if self.hold_seconds <= 1e-6 else min(1.0, held_elapsed / self.hold_seconds)

        last_t = self._last_trigger_by_class.get(class_name, -1e9)
        since_last = t - last_t
        cooldown_rem = max(0.0, cooldown_sec - since_last)

        triggered = False
        triggered_label: Optional[str] = None

        if hold_progress >= 1.0 and cooldown_rem <= 0.0:
            triggered_label = self._execute_action(class_name, action_info)
            self._last_trigger_by_class[class_name] = t
            triggered = True
            cooldown_rem = cooldown_sec
            self._toast_message = f"AKSI DIEKSEKUSI: {triggered_label} ({class_name})"
            self._toast_until = t + self.toast_duration_sec

        return ActionStatus(
            enabled=True,
            active_class=class_name,
            hold_progress=hold_progress,
            cooldown_remaining=cooldown_rem,
            triggered=triggered,
            triggered_action_label=triggered_label,
            toast_message=self._toast_message,
        )


def build_action_controller_from_config(
    app_cfg: Dict[str, Any],
    project_root: Path,
    dry_run: bool = False,
) -> ActionController:
    """Membangun ActionController langsung dari section `action_control` di realtime_app.yaml."""
    ac_cfg = app_cfg.get("action_control", {})
    raw_ss_dir = Path(ac_cfg.get("screenshots_dir", "reports/screenshots"))
    ss_dir = raw_ss_dir if raw_ss_dir.is_absolute() else (project_root / raw_ss_dir)

    return ActionController(
        enabled=bool(ac_cfg.get("enabled", True)),
        hold_seconds=float(ac_cfg.get("hold_seconds", 0.45)),
        discrete_cooldown=float(ac_cfg.get("discrete_cooldown", 1.5)),
        continuous_cooldown=float(ac_cfg.get("continuous_cooldown", 0.25)),
        toast_duration_sec=float(ac_cfg.get("toast_duration_sec", 1.2)),
        screenshots_dir=ss_dir,
        action_map=ac_cfg.get("action_map", DEFAULT_ACTION_MAP),
        dry_run=dry_run,
    )
