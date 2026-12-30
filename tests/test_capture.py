import sys
import types

import pytest
from PIL import Image

from vision_eye.capture import WindowInfo, apply_crop, parse_crop


def test_parse_crop_panel_and_none():
    assert parse_crop("panel") == (0.75, 0.37, 0.995, 0.97)
    assert parse_crop("none") is None
    assert parse_crop("0.1,0.2,0.5,0.6") == (0.1, 0.2, 0.5, 0.6)


def test_apply_crop_supports_relative_and_absolute_coordinates():
    image = Image.new("RGB", (100, 100), "white")
    relative = apply_crop(image, parse_crop("0.25,0.25,0.75,0.75"))
    assert relative.size == (50, 50)
    absolute = apply_crop(image, (10, 20, 60, 70))
    assert absolute.size == (50, 50)


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS capture path")
def test_macos_capture_window_uses_screencapture(monkeypatch):
    import vision_eye.capture as capture

    monkeypatch.setattr(capture, "_require_macos_screen_capture", lambda: None)
    monkeypatch.setattr(
        capture,
        "_list_windows_macos",
        lambda: [WindowInfo(123, "测试窗口", 10, 20, 210, 220)],
    )

    def fake_run(args, **_kwargs):
        Image.new("RGB", (64, 48), "red").save(args[-1])
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(capture.subprocess, "run", fake_run)
    captured = capture.capture_window("测试")
    assert captured.window.hwnd == 123
    assert captured.image.size == (64, 48)


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS permission check")
def test_macos_capture_reports_missing_screen_recording(monkeypatch):
    import vision_eye.capture as capture

    monkeypatch.setattr(capture, "_macos_screen_capture_allowed", lambda: False)
    with pytest.raises(RuntimeError, match="屏幕录制权限"):
        capture.capture_screen()
