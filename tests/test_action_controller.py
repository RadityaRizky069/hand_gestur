"""Unit test untuk ActionController (mock/dry-run aman tanpa mengganggu audio sistem)."""

from __future__ import annotations

from pathlib import Path
from typing import List

import pytest

from src.inference.action_controller import (
    VK_MEDIA_NEXT_TRACK,
    VK_MEDIA_PLAY_PAUSE,
    VK_MEDIA_PREV_TRACK,
    VK_RIGHT,
    VK_VOLUME_DOWN,
    VK_VOLUME_MUTE,
    VK_VOLUME_UP,
    ActionController,
    build_action_controller_from_config,
)
from src.utils.config import PROJECT_ROOT, load_yaml_config


def _make_mock_controller(
    sent_keys: List[int],
    screenshots: List[Path],
    fg_title: str = "YouTube - Brave",
    enabled: bool = True,
    hold_seconds: float = 0.45,
    discrete_cooldown: float = 1.5,
    continuous_cooldown: float = 0.25,
) -> ActionController:
    cfg = load_yaml_config(PROJECT_ROOT / "configs" / "realtime_app.yaml")
    return ActionController(
        enabled=enabled,
        hold_seconds=hold_seconds,
        discrete_cooldown=discrete_cooldown,
        continuous_cooldown=continuous_cooldown,
        toast_duration_sec=1.2,
        screenshots_dir=Path("reports/screenshots"),
        action_map=cfg["action_control"]["action_map"],
        dry_run=False,
        key_sender=lambda vk: sent_keys.append(vk),
        foreground_title_provider=lambda: fg_title,
        screenshot_handler=lambda d: screenshots.append(d),
    )


def test_hold_to_trigger_and_discrete_cooldown():
    """Memastikan gesture tidak langsung terpicu sebelum 0.45s dan mematuhi cooldown 1.5s."""
    keys: List[int] = []
    shots: List[Path] = []
    ctrl = _make_mock_controller(keys, shots)

    # t=0.00 -> mulai tahan 03_fist
    s0 = ctrl.update("03_fist", now=0.00)
    assert not s0.triggered and s0.hold_progress == pytest.approx(0.0)

    # t=0.30 -> belum mencapai 0.45s
    s1 = ctrl.update("03_fist", now=0.30)
    assert not s1.triggered and 0.6 < s1.hold_progress < 0.7
    assert len(keys) == 0

    # t=0.46 -> melewati 0.45s -> MUTE terpicu 1x + toast muncul
    s2 = ctrl.update("03_fist", now=0.46)
    assert s2.triggered and s2.hold_progress == pytest.approx(1.0)
    assert keys == [VK_VOLUME_MUTE]
    assert s2.toast_message is not None and "03_fist" in s2.toast_message

    # t=1.00 -> masih dalam cooldown 1.5s -> tidak boleh terpicu ulang
    s3 = ctrl.update("03_fist", now=1.00)
    assert not s3.triggered and s3.cooldown_remaining > 0.9
    assert len(keys) == 1

    # t=2.00 -> lewat cooldown (2.00 - 0.46 = 1.54s >= 1.5s) -> boleh terpicu lagi
    s4 = ctrl.update("03_fist", now=2.00)
    assert s4.triggered and len(keys) == 2

    # t=3.50 -> toast sudah menghilang setelah 1.2s
    s5 = ctrl.update(None, now=3.50)
    assert s5.toast_message is None


def test_continuous_cooldown_allows_smooth_volume_stepping():
    """Memastikan Volume Up/Down (continuous) dapat berulang tiap 0.25s saat ditahan."""
    keys: List[int] = []
    shots: List[Path] = []
    ctrl = _make_mock_controller(keys, shots)

    ctrl.update("02_l", now=0.00)
    s1 = ctrl.update("02_l", now=0.50)  # trigger ke-1
    assert s1.triggered and keys == [VK_VOLUME_UP]

    s2 = ctrl.update("02_l", now=0.65)  # baru 0.15s < 0.25s -> tahan
    assert not s2.triggered and len(keys) == 1

    s3 = ctrl.update("02_l", now=0.76)  # 0.26s >= 0.25s -> trigger ke-2
    assert s3.triggered and keys == [VK_VOLUME_UP, VK_VOLUME_UP]


def test_toggle_on_off_suppresses_all_actions():
    """Memastikan mode CONTROL: OFF memblokir 100% eksekusi tombol sistem & screenshot."""
    keys: List[int] = []
    shots: List[Path] = []
    ctrl = _make_mock_controller(keys, shots, enabled=True)

    assert ctrl.toggle_enabled() is False
    ctrl.update("01_palm", now=0.00)
    s = ctrl.update("01_palm", now=1.00)
    assert not s.enabled and not s.triggered
    assert len(keys) == 0 and len(shots) == 0

    assert ctrl.toggle_enabled() is True
    ctrl.update("01_palm", now=2.00)
    s2 = ctrl.update("01_palm", now=2.50)
    assert s2.enabled and s2.triggered and keys == [VK_MEDIA_PLAY_PAUSE]


def test_all_nine_gesture_mappings_and_brave_seek_fallback():
    """Memverifikasi pemetaan seluruh 9 kelas gesture (tanpa 10_down) + fallback 06_index."""
    keys: List[int] = []
    shots: List[Path] = []
    ctrl_brave = _make_mock_controller(keys, shots, fg_title="Lofi Girl - YouTube - Brave")

    expected_vk_map = {
        "01_palm": VK_MEDIA_PLAY_PAUSE,
        "02_l": VK_VOLUME_UP,
        "03_fist": VK_VOLUME_MUTE,
        "04_fist_moved": VK_MEDIA_PREV_TRACK,
        "05_thumb": VK_MEDIA_PLAY_PAUSE,
        "06_index": VK_RIGHT,
        "07_ok": VK_VOLUME_DOWN,
        "08_palm_moved": VK_MEDIA_NEXT_TRACK,
    }
    assert "10_down" not in ctrl_brave.action_map

    t = 0.0
    for cls_name, expected_vk in expected_vk_map.items():
        keys.clear()
        ctrl_brave.update(cls_name, now=t)
        st = ctrl_brave.update(cls_name, now=t + 0.50)
        assert st.triggered, f"Kelas {cls_name} seharusnya terpicu"
        assert keys == [expected_vk], f"Kelas {cls_name} mengirim {keys}, diharapkan {[expected_vk]}"
        t += 3.0

    # Uji 09_c (Screenshot)
    ctrl_brave.update("09_c", now=t)
    st_ss = ctrl_brave.update("09_c", now=t + 0.50)
    assert st_ss.triggered and len(shots) == 1

    # 2. Uji 06_index fallback ke VK_MEDIA_NEXT_TRACK ketika Brave TIDAK fokus
    keys_other: List[int] = []
    ctrl_other = _make_mock_controller(keys_other, [], fg_title="Real-Time Hand Gesture Recognition")
    ctrl_other.update("06_index", now=0.0)
    st_fb = ctrl_other.update("06_index", now=0.50)
    assert st_fb.triggered and keys_other == [VK_MEDIA_NEXT_TRACK]


def test_build_action_controller_from_yaml_config_dry_run():
    """Memastikan loader YAML membangun seluruh 9 mapping (tanpa 10_down) dan menghormati dry_run=True."""
    cfg = load_yaml_config(PROJECT_ROOT / "configs" / "realtime_app.yaml")
    ctrl = build_action_controller_from_config(cfg, PROJECT_ROOT, dry_run=True)
    assert len(ctrl.action_map) == 9
    assert "10_down" not in ctrl.action_map
    assert set(ctrl.action_map.keys()) == set(cfg["gesture_guide"].keys())
    ctrl.update("09_c", now=0.0)
    st = ctrl.update("09_c", now=0.6)
    assert st.triggered and st.toast_message is not None
