"""Cerebellum vision eye used for live viewer prompts.

The local vision model reads the interaction panel and returns the same
``OcrLine`` shape as the Windows OCR reader. If the local model is not ready
or fails, the existing OCR reader remains the fallback.
"""

from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path

from .cerebellum_local import local_cerebellum_ready
from .live_companion import OcrLine, WindowsLiveReader

_WINDOW_TITLE = "直播伴侣"


class CerebellumLiveReader:
    def __init__(self) -> None:
        from vision_eye.providers import OllamaVision

        model = (os.environ.get("VOICE_RING_CEREBELLUM_MODEL") or "qwen3.5:4b").strip()
        host = (os.environ.get("VOICE_RING_CEREBELLUM_HOST") or "http://127.0.0.1:11434").strip()
        self._client = OllamaVision(
            model,
            host=host,
            timeout_s=20.0,
            think=False,
        )
        self._fallback: WindowsLiveReader | None = None
        self._fallback_failed = False
        self._temp = Path(tempfile.gettempdir()) / f"voice-ring-cerebellum-live-{os.getpid()}.png"
        self._closed = False
        self._last_error = ""

    def _fallback_reader(self) -> WindowsLiveReader | None:
        if self._fallback is None and not self._fallback_failed:
            try:
                self._fallback = WindowsLiveReader()
            except Exception:  # noqa: BLE001
                self._fallback_failed = True
                self._fallback = None
        return self._fallback

    def _vision_lines(self) -> list[OcrLine] | None:
        from vision_eye.capture import (
            apply_crop,
            capture_window,
            parse_crop,
            prepare_image,
            save_image,
        )
        from vision_eye.prompts import LIVE_ENTRIES_PROMPT, extract_json_object

        captured = capture_window(_WINDOW_TITLE)
        image = prepare_image(
            apply_crop(captured.image, parse_crop("panel")),
            upscale=2.0,
            contrast=1.0,
        )
        save_image(image, self._temp)
        result = self._client.analyze(self._temp, LIVE_ENTRIES_PROMPT)
        parsed = extract_json_object(result.text)
        if not isinstance(parsed, dict):
            self._last_error = "视觉小脑没有返回可解析 JSON"
            return None
        entries = parsed.get("entries")
        if not isinstance(entries, list):
            entries = []
        lines: list[OcrLine] = [OcrLine("互动消息", 0)]
        for index, item in enumerate(entries):
            if not isinstance(item, dict):
                continue
            name = str(item.get("name") or "").strip()
            text = str(item.get("text") or "").strip()
            if not name and not text:
                continue
            if not text:
                text = f"{name} 来了"
            elif name and text.endswith("来了") and not text.startswith(name):
                text = f"{name} 来了"
            elif not text.endswith("来了") and name:
                text = f"{name} 来了"
            lines.append(OcrLine(text=text, y=100 + index * 10))
        return lines if len(lines) > 1 else None

    def read_lines(self) -> list[OcrLine]:
        if self._closed:
            raise RuntimeError("直播观众读取器已关闭")
        if local_cerebellum_ready():
            try:
                lines = self._vision_lines()
                if lines:
                    return lines
            except Exception as exc:  # noqa: BLE001
                self._last_error = str(exc)
        fallback = self._fallback_reader()
        if fallback is None:
            if self._last_error:
                raise RuntimeError(self._last_error)
            return []
        return fallback.read_lines()

    def close(self) -> None:
        self._closed = True
        if self._fallback is not None:
            try:
                self._fallback.close()
            except Exception:  # noqa: BLE001
                pass
            self._fallback = None
        try:
            self._temp.unlink(missing_ok=True)
        except Exception:  # noqa: BLE001
            pass
