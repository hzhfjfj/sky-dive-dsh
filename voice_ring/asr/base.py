"""ASR adapter interface and long-audio split helper."""

from __future__ import annotations

from typing import Protocol

from .. import config
from ..audio.splitter import split_long_pcm


class AsrEngine(Protocol):
    def transcribe(self, pcm: bytes) -> str:
        """Recognize 16 kHz mono PCM16 bytes and return text."""


def recognize_pcm(asr: AsrEngine, pcm: bytes, max_ms: int = config.MAX_ASR_CHUNK_MS) -> str:
    """Split >8s audio at energy valleys, recognize each piece and concatenate."""
    if not pcm:
        return ""
    pieces = split_long_pcm(pcm, max_ms=max_ms)
    if not pieces:
        return ""
    if len(pieces) == 1:
        return (asr.transcribe(pieces[0]) or "").strip()
    text_parts: list[str] = []
    for piece in pieces:
        part = asr.transcribe(piece)
        if part:
            text_parts.append(part.strip())
    return "".join(text_parts)
