"""macOS Vision OCR via a small Swift helper compiled on first use."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
import threading
from pathlib import Path

_SOURCE = Path(__file__).resolve().parent / "macos_ocr.swift"
_LOCK = threading.Lock()


def _cache_root() -> Path:
    configured = os.environ.get("VOICE_RING_CACHE_DIR")
    candidates = (
        [Path(configured)]
        if configured
        else [
            Path.home() / "Library" / "Caches" / "VoiceRingPython",
            Path(tempfile.gettempdir()) / "VoiceRingPython",
        ]
    )
    for root in candidates:
        try:
            root.mkdir(parents=True, exist_ok=True)
            return root
        except OSError:
            continue
    raise RuntimeError(
        "没有可写的缓存目录；请设置 VOICE_RING_CACHE_DIR 指向可写路径"
    )


def _binary_path() -> Path:
    digest = hashlib.sha256(_SOURCE.read_bytes()).hexdigest()[:12]
    return _cache_root() / f"macos-ocr-{digest}"


def ensure_binary() -> Path:
    """Compile the Vision helper once and reuse it while its source is unchanged."""
    binary = _binary_path()
    if binary.is_file() and os.access(binary, os.X_OK):
        return binary
    with _LOCK:
        if binary.is_file() and os.access(binary, os.X_OK):
            return binary
        compiler = "/usr/bin/swiftc"
        if not os.path.exists(compiler):
            raise RuntimeError(
                "macOS Vision OCR 需要 Swift 编译器：请先执行 xcode-select --install"
            )
        tmp = binary.with_name(binary.name + f".{os.getpid()}.tmp")
        if tmp.exists():
            tmp.unlink()
        env = dict(os.environ)
        # Keep module caches out of restricted per-user temp locations.
        cache = _cache_root() / "swift-module-cache"
        cache.mkdir(parents=True, exist_ok=True)
        env["CLANG_MODULE_CACHE_PATH"] = str(cache)
        result = subprocess.run(
            [
                compiler,
                "-O",
                "-module-cache-path",
                str(cache),
                "-framework",
                "Vision",
                "-framework",
                "ImageIO",
                "-framework",
                "CoreGraphics",
                "-o",
                str(tmp),
                str(_SOURCE),
            ],
            capture_output=True,
            text=True,
            timeout=180,
            env=env,
        )
        if result.returncode != 0:
            try:
                tmp.unlink()
            except OSError:
                pass
            detail = (result.stderr or result.stdout or "").strip()
            raise RuntimeError(
                "编译 macOS Vision OCR 助手失败："
                + (detail[-800:] if detail else f"exit {result.returncode}")
            )
        os.chmod(tmp, 0o755)
        os.replace(tmp, binary)
    return binary


def recognize_lines(
    image_path: Path | str,
    *,
    languages: tuple[str, ...] = ("zh-Hans", "en-US"),
    timeout_s: float = 30.0,
) -> list[tuple[str, int]]:
    """Return ``(text, y)`` rows recognized in the image."""
    binary = ensure_binary()
    result = subprocess.run(
        [str(binary), str(image_path), ",".join(languages)],
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )
    if result.returncode != 0:
        raise RuntimeError(
            "macOS OCR 失败："
            + (result.stderr or result.stdout or f"exit {result.returncode}").strip()
        )
    text = (result.stdout or "").strip() or "[]"
    try:
        rows = json.loads(text)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"macOS OCR 返回了无法解析的输出：{text[:200]}") from exc
    lines: list[tuple[str, int]] = []
    for row in rows if isinstance(rows, list) else []:
        if not isinstance(row, dict):
            continue
        value = str(row.get("text") or "").strip()
        if not value:
            continue
        try:
            y = int(row.get("y") or 0)
        except (TypeError, ValueError):
            y = 0
        lines.append((value, y))
    return lines


def temp_image_path(prefix: str = "voice-ring-ocr") -> Path:
    handle = tempfile.NamedTemporaryFile(prefix=prefix, suffix=".png", delete=False)
    handle.close()
    return Path(handle.name)
