"""Wake-word locating/stripping for conversational input.

The wake word is kept only for detection. The text sent to the model is the
utterance with that one wake word removed; the rest of the natural speech is
preserved (no command-specific character/pinyin rewriting).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

from pypinyin import Style, lazy_pinyin

# Exact variants commonly returned by the ASR for 小D. The pinyin fallback
# below catches additional homophones.
_WAKE_VARIANTS = (
    "小d", "小弟", "小迪", "小狄", "小滴", "小第", "小地", "小德",
    "晓d", "小东", "小笛", "晓迪", "晓笛", "晓滴",
    # Observed ASR misrecognitions of the letter D in 小D.
    "小丁", "小机",
)
_PINYIN_SECOND = {"d", "di", "ding", "dong", "deng", "ji"}
_LEADING_JUNK = " \t\r\n，,。.！!？?、；;：:　"
# TTS-only sanitizer: catches variants with spaces/punctuation between the
# two characters (e.g. "小 D"), since spoken replies must never re-arm the mic.
_SPACED_WAKE_RE = re.compile(
    r"[小晓][\s，,。.、·\-_]*?(?:[Dd]|弟|迪|狄|滴|第|地|德|东|笛|丁|机)"
)


@dataclass(frozen=True)
class WakeMatch:
    start: int
    end: int
    text: str


@lru_cache(maxsize=4096)
def _syllable(c: str) -> str:
    if "\u4e00" <= c <= "\u9fff":
        try:
            values = lazy_pinyin(c, style=Style.NORMAL, errors="default")
            if values:
                return values[0].lower()
        except Exception:  # noqa: BLE001
            pass
    return c.lower()


def find_wake(text: str) -> WakeMatch | None:
    """Return the earliest wake word occurrence, or None.

    Searching is intentionally restricted to wake-like forms so natural
    content words (and command directions) are not rewritten.
    """
    if not text:
        return None
    lower = text.lower()
    best: WakeMatch | None = None
    for variant in _WAKE_VARIANTS:
        index = lower.find(variant)
        if index >= 0:
            candidate = WakeMatch(index, index + len(variant), text[index : index + len(variant)])
            if best is None or candidate.start < best.start:
                best = candidate
    # Pinyin fallback: xiao + d/di/ding/dong/deng/e.g. 小笛/晓笛, plus the
    # observed ASR "小机". This also lets the engine find the wake word when
    # the ASR occasionally inserts spaces or punctuation inside it.
    for i in range(len(text) - 1):
        if best is not None and i >= best.start:
            break
        if _syllable(text[i]) == "xiao" and _syllable(text[i + 1]) in _PINYIN_SECOND:
            best = WakeMatch(i, i + 2, text[i : i + 2])
            break
    for spaced in _SPACED_WAKE_RE.finditer(text):
        if best is None or spaced.start() < best.start:
            best = WakeMatch(spaced.start(), spaced.end(), spaced.group(0))
    return best


def has_wake(text: str) -> bool:
    return find_wake(text) is not None


def extract_content(raw: str, match: WakeMatch | None = None) -> str:
    """Remove the wake word and trim edge punctuation, preserving the rest."""
    if not raw:
        return ""
    if match is None:
        match = find_wake(raw)
    if match is None:
        return ""
    content = raw[: match.start] + raw[match.end :]
    content = re.sub(r"[ \t\u3000]+", " ", content)
    content = re.sub(r" {2,}", " ", content)
    content = content.lstrip(_LEADING_JUNK)
    return content.rstrip()


def strip_wake(raw: str) -> str:
    return extract_content(raw)


def remove_wake_words(text: str) -> str:
    """Remove every wake word occurrence (used to sanitize TTS playback)."""
    result = text or ""
    for _ in range(16):
        match = find_wake(result)
        if match is None:
            break
        result = result[: match.start] + result[match.end :]
    result = _SPACED_WAKE_RE.sub("", result)
    return re.sub(r"[ \t\u3000]+", " ", result).strip()


def compact(text: str) -> str:
    """Letters/digits/CJK only, used for semantic-completeness length."""
    return "".join(c for c in (text or "") if c.isalnum())
