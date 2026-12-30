"""Capture the current screen or a live application window (Windows / macOS)."""

from __future__ import annotations

import ctypes
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageEnhance, ImageGrab, ImageOps

LIVE_PANEL_CROP = (0.75, 0.37, 0.995, 0.97)


@dataclass(frozen=True)
class WindowInfo:
    hwnd: int
    title: str
    left: int
    top: int
    right: int
    bottom: int

    @property
    def width(self) -> int:
        return self.right - self.left

    @property
    def height(self) -> int:
        return self.bottom - self.top


@dataclass(frozen=True)
class CapturedWindow:
    image: Image.Image
    window: WindowInfo


def list_windows() -> list[WindowInfo]:
    if sys.platform == "darwin":
        return _list_windows_macos()
    import win32gui

    windows: list[WindowInfo] = []

    def enum(hwnd, _extra):
        if not win32gui.IsWindowVisible(hwnd):
            return
        title = (win32gui.GetWindowText(hwnd) or "").strip()
        if not title:
            return
        left, top, right, bottom = win32gui.GetWindowRect(hwnd)
        if right - left < 100 or bottom - top < 100:
            return
        windows.append(WindowInfo(hwnd, title, left, top, right, bottom))

    win32gui.EnumWindows(enum, None)
    return sorted(windows, key=lambda item: (item.title.lower(), -item.width * item.height))


def _macos_screen_capture_allowed() -> bool:
    """Return whether this process may read the screen (macOS 10.15+)."""
    try:
        core_graphics = ctypes.cdll.LoadLibrary(
            "/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics"
        )
        check = core_graphics.CGPreflightScreenCaptureAccess
        check.restype = ctypes.c_bool
        return bool(check())
    except Exception:  # noqa: BLE001 - older systems: let the capture call decide
        return True


def _require_macos_screen_capture() -> None:
    if not _macos_screen_capture_allowed():
        raise RuntimeError(
            "没有屏幕录制权限：请打开 系统设置 → 隐私与安全性 → 屏幕录制，"
            "为 DeepSeek Harness（或在终端里运行的后端）打开开关，然后重启该应用"
        )


def _list_windows_macos() -> list[WindowInfo]:
    """Enumerate normal application windows with Quartz (PyObjC)."""
    _require_macos_screen_capture()
    try:
        import Quartz
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "macOS 窗口枚举缺少 pyobjc-framework-Quartz，请重新运行 setup.sh 或 "
            "pip install pyobjc-framework-Quartz"
        ) from exc

    options = (
        Quartz.kCGWindowListOptionOnScreenOnly
        | Quartz.kCGWindowListExcludeDesktopElements
    )
    infos = Quartz.CGWindowListCopyWindowInfo(options, Quartz.kCGNullWindowID) or []
    windows: list[WindowInfo] = []
    for info in infos:
        try:
            title = str(info.get(Quartz.kCGWindowName) or "").strip()
            if not title:
                continue
            # Layer 0 is the normal application layer. Overlays, the Dock and
            # menu extras are not useful targets for title based capture.
            if int(info.get(Quartz.kCGWindowLayer) or 0) != 0:
                continue
            bounds = info.get(Quartz.kCGWindowBounds) or {}
            left = int(round(float(bounds.get("X", 0))))
            top = int(round(float(bounds.get("Y", 0))))
            width = int(round(float(bounds.get("Width", 0))))
            height = int(round(float(bounds.get("Height", 0))))
            if width < 100 or height < 100:
                continue
            window_id = int(info.get(Quartz.kCGWindowNumber) or 0)
            if window_id <= 0:
                continue
            windows.append(
                WindowInfo(window_id, title, left, top, left + width, top + height)
            )
        except Exception:  # noqa: BLE001 - skip malformed window dictionaries
            continue
    if not windows and not _macos_screen_capture_allowed():
        _require_macos_screen_capture()
    return sorted(windows, key=lambda item: (item.title.lower(), -item.width * item.height))


def find_windows(title_substring: str) -> list[WindowInfo]:
    needle = (title_substring or "").lower()
    return [window for window in list_windows() if needle in window.title.lower()]


def _capture_handle(hwnd: int) -> Image.Image | None:
    import win32gui
    import win32ui

    left, top, right, bottom = win32gui.GetWindowRect(hwnd)
    width, height = right - left, bottom - top
    if width < 100 or height < 100:
        return None
    window_dc = win32gui.GetWindowDC(hwnd)
    src = win32ui.CreateDCFromHandle(window_dc)
    dst = src.CreateCompatibleDC()
    bitmap = win32ui.CreateBitmap()
    try:
        bitmap.CreateCompatibleBitmap(src, width, height)
        dst.SelectObject(bitmap)
        ctypes.windll.user32.PrintWindow(hwnd, dst.GetSafeHdc(), 2)
        bits = bitmap.GetBitmapBits(True)
        image = Image.frombuffer(
            "RGB", (width, height), bits, "raw", "BGRX", 0, 1
        ).copy()
        if image.getbbox() is None:
            return None
        return image
    finally:
        try:
            win32gui.DeleteObject(bitmap.GetHandle())
        except Exception:  # noqa: BLE001
            pass
        dst.DeleteDC()
        src.DeleteDC()
        win32gui.ReleaseDC(hwnd, window_dc)


def _capture_window_macos(window: WindowInfo) -> Image.Image | None:
    """Capture one window by CGWindowID using the built-in screencapture tool."""
    _require_macos_screen_capture()
    handle = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    output = Path(handle.name)
    handle.close()
    try:
        result = subprocess.run(
            [
                "/usr/sbin/screencapture",
                "-x",
                "-o",
                "-l",
                str(window.hwnd),
                str(output),
            ],
            capture_output=True,
            text=True,
            timeout=20,
        )
        if result.returncode != 0 or not output.is_file() or output.stat().st_size == 0:
            raise RuntimeError(
                "窗口截图失败，请确认已授予屏幕录制权限："
                + (result.stderr or result.stdout or "screencapture 没有返回内容").strip()
            )
        with Image.open(output) as raw:
            image = raw.convert("RGB")
        if image.getbbox() is None:
            return None
        return image
    finally:
        try:
            output.unlink()
        except OSError:
            pass


def capture_window(title_substring: str) -> CapturedWindow:
    matches = find_windows(title_substring)
    if not matches:
        raise RuntimeError(f"没有找到标题包含“{title_substring}”的窗口")
    for window in matches:
        if sys.platform == "darwin":
            image = _capture_window_macos(window)
        else:
            image = _capture_handle(window.hwnd)
        if image is not None:
            return CapturedWindow(image, window)
    raise RuntimeError(f"找到窗口但没有可用的画面：{title_substring}")


def capture_screen() -> Image.Image:
    if sys.platform == "darwin":
        _require_macos_screen_capture()
    return ImageGrab.grab()


def parse_crop(spec: str | None):
    if not spec or spec.strip().lower() in {"none", "full"}:
        return None
    if spec.strip().lower() == "panel":
        return LIVE_PANEL_CROP
    parts = [part.strip() for part in spec.split(",")]
    if len(parts) != 4:
        raise ValueError("裁剪区域应为 x1,y1,x2,y2 或 panel/none")
    return tuple(float(part) for part in parts)


def apply_crop(image: Image.Image, spec) -> Image.Image:
    if spec is None:
        return image
    values = tuple(float(value) for value in spec)
    width, height = image.size
    if all(0.0 <= value <= 1.0 for value in values):
        left, top, right, bottom = values
        box = (
            round(left * width),
            round(top * height),
            round(right * width),
            round(bottom * height),
        )
    else:
        box = tuple(round(value) for value in values)
    left, top, right, bottom = box
    left = max(0, min(width - 1, left))
    top = max(0, min(height - 1, top))
    right = max(left + 1, min(width, right))
    bottom = max(top + 1, min(height, bottom))
    return image.crop((left, top, right, bottom))


def prepare_image(
    image: Image.Image,
    *,
    upscale: float = 0.0,
    contrast: float = 1.0,
    grayscale: bool = False,
) -> Image.Image:
    result = image
    if upscale and upscale != 1.0:
        size = (
            max(1, round(result.width * upscale)),
            max(1, round(result.height * upscale)),
        )
        result = result.resize(size, Image.Resampling.LANCZOS)
    if grayscale:
        result = ImageOps.grayscale(result).convert("RGB")
    if contrast and contrast != 1.0:
        result = ImageEnhance.Contrast(result).enhance(contrast)
    return result


def save_image(image: Image.Image, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)
    return path
