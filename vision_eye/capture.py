"""Capture the current screen or a live application window on Windows."""

from __future__ import annotations

import ctypes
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


def capture_window(title_substring: str) -> CapturedWindow:
    matches = find_windows(title_substring)
    if not matches:
        raise RuntimeError(f"没有找到标题包含“{title_substring}”的窗口")
    for window in matches:
        image = _capture_handle(window.hwnd)
        if image is not None:
            return CapturedWindow(image, window)
    raise RuntimeError(f"找到窗口但没有可用的画面：{title_substring}")


def capture_screen() -> Image.Image:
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
