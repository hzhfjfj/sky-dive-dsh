"""Read new-viewer prompts from the 直播伴侣 interaction panel.

The reader captures the 直播伴侣 window itself (so another foreground window
does not hide it), crops the right-hand interaction column, and runs the
built-in OCR engine (Windows WinRT OCR or macOS Vision).  Nothing is spoken
here: the welcome/TTS layer is
connected separately once its priority and interruption rules are in place.
"""

from __future__ import annotations

import asyncio
import os
import re
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Protocol


@dataclass(frozen=True)
class OcrLine:
    text: str
    y: int = 0


class LineReader(Protocol):
    def read_lines(self) -> list[OcrLine]:
        ...

    def close(self) -> None:
        ...


def _compact(text: str) -> str:
    return re.sub(r"\s+", "", str(text or ""))


def entry_lines(lines: Iterable[OcrLine]) -> list[OcrLine]:
    """Return lines that look like the app's ``昵称 来了`` entry prompt."""
    entries: list[OcrLine] = []
    for line in lines:
        text = _compact(line.text).rstrip("。.,，!！;；:：")
        if len(text) < 3 or not text.endswith("来了"):
            continue
        name = entry_name(text)
        if not name:
            continue
        entries.append(OcrLine(text=name + "来了", y=int(line.y)))
    return entries


def welcome_text(entry: str) -> str:
    name = entry_name(entry)
    if not name:
        return "欢迎来到直播间，点点关注不迷路。"
    return f"欢迎{name}来到直播间，点点关注不迷路。"


def entry_name(entry: str) -> str:
    """Extract the nickname from ``昵称来了`` and drop leading badge noise."""
    text = _compact(entry).rstrip("。.,，!！;；:：")
    if text.endswith("来了"):
        text = text[:-2]
    # OCR often glues the rank/fan badge (for example "：7") to the name.
    while text:
        cleaned = re.sub(r"^[^\w]+|^\d+", "", text, flags=re.UNICODE)
        if cleaned == text:
            break
        text = cleaned
    return text


class LiveCompanionTracker:
    """Pure state machine for baseline/new-entry/cooldown decisions."""

    def __init__(
        self,
        *,
        cooldown_seconds: float = 30.0,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.cooldown_seconds = float(cooldown_seconds)
        self._clock = clock
        self._baselined = False
        self._repeat_once_pending = False
        self._seen: set[str] = set()
        self._current_entry = ""
        self._last_detected_at = 0.0
        self._last_welcome_at = 0.0
        self.detected_count = 0
        self.welcome_count = 0
        self.skipped_count = 0

    @property
    def current_entry(self) -> str:
        return self._current_entry

    @property
    def current_name(self) -> str:
        return entry_name(self._current_entry)

    @property
    def last_detected_at(self) -> float:
        return self._last_detected_at

    @property
    def last_welcome_at(self) -> float:
        return self._last_welcome_at

    def request_repeat_once(self) -> None:
        """Test-only: allow the currently displayed nickname to count again."""
        self._repeat_once_pending = True

    def observe(self, lines: Iterable[OcrLine]) -> str | None:
        """Observe one OCR snapshot; return a welcome name when eligible."""
        entries = entry_lines(lines)
        now = float(self._clock())
        if entries:
            latest = max(entries, key=lambda item: item.y)
            self._current_entry = latest.text

        if not self._baselined:
            # Existing messages are history; do not welcome the room just
            # because the plugin started after people had already arrived.
            self._baselined = True
            self._seen.update(item.text for item in entries)
            return None

        if self._repeat_once_pending:
            # A test explicitly asked to reuse an existing nickname. Clearing
            # the name memory makes the next observed entry reachable while
            # normal production keeps its permanent seen-name behavior.
            self._seen.clear()
            self._repeat_once_pending = False

        new_latest = ""
        if entries:
            latest = max(entries, key=lambda item: item.y)
            if latest.text not in self._seen:
                new_latest = latest.text
        self._seen.update(item.text for item in entries)
        if not new_latest:
            return None

        self.detected_count += 1
        self._last_detected_at = now
        if (
            self._last_welcome_at > 0.0
            and now - self._last_welcome_at < self.cooldown_seconds
        ):
            self.skipped_count += 1
            return None
        self._last_welcome_at = now
        self.welcome_count += 1
        return new_latest


class WindowsLiveReader:
    """Capture and OCR the right-hand interaction panel of 直播伴侣."""

    _CROP = (0.75, 0.37, 0.995, 0.97)
    _WINDOW_TITLE = "直播伴侣"

    def __init__(self) -> None:
        # Imports are lazy so non-Windows environments can still import the
        # tracker and run its tests.
        try:
            from PIL import Image, ImageEnhance, ImageOps  # noqa: F401
            from winrt.windows.globalization import Language
            from winrt.windows.graphics.imaging import BitmapDecoder
            from winrt.windows.media.ocr import OcrEngine
            from winrt.windows.storage import FileAccessMode, StorageFile
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"Windows OCR 依赖不可用：{exc}") from exc

        self._PIL_Image = Image
        self._ImageOps = ImageOps
        self._ImageEnhance = ImageEnhance
        self._BitmapDecoder = BitmapDecoder
        self._StorageFile = StorageFile
        self._FileAccessMode = FileAccessMode
        self._loop = asyncio.new_event_loop()
        self._engine = OcrEngine.try_create_from_language(Language("zh-Hans-CN"))
        if self._engine is None:
            self._engine = OcrEngine.try_create_from_user_profile_languages()
        if self._engine is None:
            raise RuntimeError("Windows OCR 没有可用的语言识别器")
        self._hwnd: int | None = None
        self._image_path = (
            Path(tempfile.gettempdir()) / f"voice-ring-live-{os.getpid()}.png"
        )
        self._closed = False

    # ------------------------------------------------------------- window
    @classmethod
    def _find_window_handles(cls) -> list[int]:
        import win32gui

        handles: list[int] = []

        def enum(hwnd, _extra):  # noqa: ANN001
            if win32gui.IsWindowVisible(hwnd) and cls._WINDOW_TITLE in win32gui.GetWindowText(hwnd):
                handles.append(hwnd)

        win32gui.EnumWindows(enum, None)
        return handles

    def _capture(self, hwnd: int):  # noqa: ANN201 - PIL image
        import ctypes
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
            return self._PIL_Image.frombuffer(
                "RGB", (width, height), bits, "raw", "BGRX", 0, 1
            ).copy()
        finally:
            try:
                win32gui.DeleteObject(bitmap.GetHandle())
            except Exception:  # noqa: BLE001
                pass
            dst.DeleteDC()
            src.DeleteDC()
            win32gui.ReleaseDC(hwnd, window_dc)

    def _image(self):
        import win32gui

        if self._hwnd is not None:
            if win32gui.IsWindow(self._hwnd) and win32gui.IsWindowVisible(self._hwnd):
                image = self._capture(self._hwnd)
                if image is not None and image.getbbox():
                    return image
            self._hwnd = None

        for hwnd in self._find_window_handles():
            image = self._capture(hwnd)
            if image is not None and image.getbbox():
                self._hwnd = hwnd
                return image
        raise RuntimeError("未找到直播伴侣窗口")

    # --------------------------------------------------------------- OCR
    async def _ocr(self, path: Path) -> list[OcrLine]:
        file = await self._StorageFile.get_file_from_path_async(str(path))
        stream = await file.open_async(self._FileAccessMode.READ)
        decoder = await self._BitmapDecoder.create_async(stream)
        bitmap = await decoder.get_software_bitmap_async()
        result = await self._engine.recognize_async(bitmap)
        lines: list[OcrLine] = []
        for line in result.lines:
            words = list(line.words)
            rect = words[0].bounding_rect if words else None
            lines.append(OcrLine(text=line.text, y=int(rect.y) if rect else 0))
        return lines

    def read_lines(self) -> list[OcrLine]:
        if self._closed:
            raise RuntimeError("直播观众读取器已关闭")
        image = self._image()
        width, height = image.size
        crop = image.crop(
            (
                int(width * self._CROP[0]),
                int(height * self._CROP[1]),
                int(width * self._CROP[2]),
                int(height * self._CROP[3]),
            )
        )
        crop = self._ImageOps.grayscale(crop)
        crop = crop.resize((crop.width * 2, crop.height * 2))
        crop = self._ImageEnhance.Contrast(crop).enhance(1.5)
        crop.save(self._image_path, format="PNG")
        return self._loop.run_until_complete(self._ocr(self._image_path))

    def close(self) -> None:
        self._closed = True
        try:
            self._loop.close()
        except Exception:  # noqa: BLE001
            pass
        try:
            self._image_path.unlink(missing_ok=True)
        except Exception:  # noqa: BLE001
            pass


class MacLiveReader:
    """Capture and OCR the 直播伴侣 interaction panel with macOS Vision."""

    _CROP = (0.75, 0.37, 0.995, 0.97)
    _WINDOW_TITLE = "直播伴侣"

    def __init__(self) -> None:
        try:
            from PIL import Image, ImageEnhance, ImageOps

            from . import macos_ocr
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"macOS OCR 依赖不可用：{exc}") from exc
        self._PIL_Image = Image
        self._ImageOps = ImageOps
        self._ImageEnhance = ImageEnhance
        self._ocr = macos_ocr
        # Compile the small Vision helper up front so later polls are fast.
        self._ocr.ensure_binary()
        self._image_path = (
            Path(tempfile.gettempdir()) / f"voice-ring-live-{os.getpid()}.png"
        )
        self._closed = False

    def _image(self):  # noqa: ANN201 - PIL image
        from vision_eye.capture import capture_window

        return capture_window(self._WINDOW_TITLE).image

    def read_lines(self) -> list[OcrLine]:
        if self._closed:
            raise RuntimeError("直播观众读取器已关闭")
        image = self._image()
        width, height = image.size
        crop = image.crop(
            (
                int(width * self._CROP[0]),
                int(height * self._CROP[1]),
                int(width * self._CROP[2]),
                int(height * self._CROP[3]),
            )
        )
        crop = self._ImageOps.grayscale(crop)
        crop = crop.resize((crop.width * 2, crop.height * 2))
        crop = self._ImageEnhance.Contrast(crop).enhance(1.5)
        crop.save(self._image_path, format="PNG")
        return [
            OcrLine(text=text, y=y)
            for text, y in self._ocr.recognize_lines(self._image_path)
        ]

    def close(self) -> None:
        self._closed = True
        try:
            self._image_path.unlink(missing_ok=True)
        except Exception:  # noqa: BLE001
            pass


def create_live_reader() -> LineReader:
    """Create the platform OCR reader used when the local cerebellum is off."""
    if sys.platform == "win32":
        return WindowsLiveReader()
    if sys.platform == "darwin":
        return MacLiveReader()
    raise RuntimeError("直播观众读取器仅支持 Windows 和 macOS")


class LiveCompanionMonitor:
    """Background OCR loop and status snapshot for the DSH status panel."""

    def __init__(
        self,
        reader_factory: Callable[[], LineReader],
        *,
        on_welcome: Callable[[str], None] | None = None,
        poll_seconds: float = 1.0,
        cooldown_seconds: float = 30.0,
        repeat_flag_path: Path | str | None = None,
    ) -> None:
        self._reader_factory = reader_factory
        self._on_welcome = on_welcome
        self._poll_seconds = float(poll_seconds)
        self._cooldown_seconds = float(cooldown_seconds)
        self._repeat_flag_path = Path(repeat_flag_path) if repeat_flag_path else None
        self._repeat_flag_seen = False
        self._tracker = LiveCompanionTracker(cooldown_seconds=cooldown_seconds)
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._window_found = False
        self._error = ""
        self._last_ocr_at = 0.0
        self._last_line_count = 0
        self._closed = False

    def start(self) -> None:
        if self._closed:
            return
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop.clear()
            self._thread = threading.Thread(
                target=self._run,
                name="voice-ring-live-companion",
                daemon=True,
            )
            self._thread.start()

    def stop(self) -> None:
        self._closed = True
        self._stop.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=3.0)

    def _run(self) -> None:
        reader: LineReader | None = None
        try:
            reader = self._reader_factory()
            while not self._stop.is_set():
                try:
                    lines = reader.read_lines()
                except Exception as exc:  # noqa: BLE001
                    with self._lock:
                        self._window_found = False
                        self._error = str(exc)
                else:
                    has_panel = any(
                        "互动消息" in _compact(line.text) for line in lines
                    )
                    welcome = ""
                    with self._lock:
                        self._last_ocr_at = time.time()
                        self._last_line_count = len(lines)
                        if not has_panel:
                            self._window_found = False
                            self._error = "未找到互动消息面板"
                        else:
                            self._window_found = True
                            self._error = ""
                            if self._repeat_flag_path is not None:
                                try:
                                    repeat_flag = self._repeat_flag_path.exists()
                                except Exception:  # noqa: BLE001
                                    repeat_flag = False
                                if repeat_flag and not self._repeat_flag_seen:
                                    self._tracker.request_repeat_once()
                                    self._repeat_flag_seen = True
                                elif not repeat_flag:
                                    self._repeat_flag_seen = False
                            welcome = self._tracker.observe(lines) or ""
                    if welcome and self._on_welcome is not None:
                        try:
                            self._on_welcome(welcome)
                        except Exception:  # noqa: BLE001
                            pass
                if self._stop.wait(self._poll_seconds):
                    break
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                self._error = str(exc)
        finally:
            if reader is not None:
                try:
                    reader.close()
                except Exception:  # noqa: BLE001
                    pass

    def status(self) -> dict:
        now = time.time()
        with self._lock:
            last_welcome = self._tracker.last_welcome_at
            return {
                "running": bool(
                    self._thread is not None and self._thread.is_alive()
                ),
                "window_found": self._window_found,
                "error": self._error,
                "poll_seconds": self._poll_seconds,
                "cooldown_seconds": self._cooldown_seconds,
                "last_entry": self._tracker.current_entry,
                "last_name": self._tracker.current_name,
                "last_entry_at": int(self._tracker.last_detected_at * 1000),
                "last_welcome_at": int(last_welcome * 1000),
                "detected_count": self._tracker.detected_count,
                "welcome_count": self._tracker.welcome_count,
                "skipped_count": self._tracker.skipped_count,
                "last_ocr_at": int(self._last_ocr_at * 1000),
                "ocr_lines": self._last_line_count,
                "repeat_test_flag": bool(
                    self._repeat_flag_path is not None
                    and self._repeat_flag_path.exists()
                ),
                "cooldown_remaining_s": (
                    max(0.0, self._cooldown_seconds - (now - last_welcome))
                    if last_welcome > 0.0
                    else 0.0
                ),
            }
