"""Local offline VITS speech synthesis through sherpa-onnx.

The small ``vits-icefall-zh-aishell3`` model is used for low-latency local
playback. It is Chinese-only, so Latin text is converted to Chinese letter
names before synthesis (for example ``ASR`` -> ``诶 艾斯 阿``). Digits and
dates are handled by the model's rule FSTs.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Callable

# Chinese readings of Latin letters, so English acronyms are not silently
# dropped by the Chinese-only lexicon.
_LETTER_NAMES = {
    "A": "诶",
    "B": "比",
    "C": "西",
    "D": "迪",
    "E": "伊",
    "F": "艾夫",
    "G": "吉",
    "H": "艾尺",
    "I": "艾",
    "J": "杰",
    "K": "开",
    "L": "艾勒",
    "M": "艾姆",
    "N": "恩",
    "O": "欧",
    "P": "皮",
    "Q": "丘",
    "R": "阿",
    "S": "艾斯",
    "T": "提",
    "U": "优",
    "V": "维",
    "W": "达布留",
    "X": "艾克斯",
    "Y": "歪",
    "Z": "贼",
}


def local_speakable(text: str) -> str:
    """Make text pronounceable by the Chinese AIShell3 VITS lexicon."""

    def replace_word(match: re.Match[str]) -> str:
        return " ".join(_LETTER_NAMES.get(ch.upper(), ch) for ch in match.group(0))

    return re.sub(r"[A-Za-z]+", replace_word, text or "")


def _rate_speed(rate: str) -> float:
    match = re.fullmatch(r"([+-]?)(\d+)%", (rate or "").strip())
    if not match:
        return 1.0
    sign, value = match.groups()
    percent = int(value) * (-1 if sign == "-" else 1)
    return max(0.5, min(1.5, 1.0 + percent / 100.0))


class LocalVitsSynth:
    """One loaded offline VITS model, callable from the TTS worker thread."""

    def __init__(
        self,
        model_dir: Path,
        *,
        speaker: int = 0,
        num_threads: int = 4,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.speaker = int(speaker)
        self.num_threads = int(num_threads)
        self.ready = False
        self.last_error = ""
        self._tts = None
        self.sample_rate = 0
        self._load()

    def _load(self) -> None:
        try:
            import sherpa_onnx

            model = self.model_dir / "model.onnx"
            lexicon = self.model_dir / "lexicon.txt"
            tokens = self.model_dir / "tokens.txt"
            if not model.is_file() or not lexicon.is_file() or not tokens.is_file():
                raise RuntimeError(f"本地 VITS 模型不完整：{self.model_dir}")
            rule_fsts = ",".join(
                str(self.model_dir / name)
                for name in ("date.fst", "phone.fst", "number.fst")
                if (self.model_dir / name).is_file()
            )
            config = sherpa_onnx.OfflineTtsConfig(
                model=sherpa_onnx.OfflineTtsModelConfig(
                    vits=sherpa_onnx.OfflineTtsVitsModelConfig(
                        model=str(model),
                        lexicon=str(lexicon),
                        tokens=str(tokens),
                    ),
                    num_threads=self.num_threads,
                    provider="cpu",
                ),
                rule_fsts=rule_fsts,
            )
            self._tts = sherpa_onnx.OfflineTts(config)
            self.sample_rate = int(self._tts.sample_rate)
            self.ready = True
            self.last_error = ""
        except Exception as exc:  # noqa: BLE001 - caller falls back to SAPI
            self._tts = None
            self.ready = False
            self.last_error = f"本地 VITS 初始化失败：{exc}"

    def fetch(self, text: str, voice: str, rate: str, cancelled: Callable[[], bool]):
        if not self.ready or self._tts is None:
            raise RuntimeError(self.last_error or "本地 VITS 模型不可用")
        if cancelled():
            raise RuntimeError("本地 VITS 已取消")
        speakable = local_speakable(text)
        if not speakable.strip():
            raise RuntimeError("本地 VITS 没有可朗读文本")

        def progress(_samples, _percent: float) -> int:
            return 0 if cancelled() else 1

        import numpy as np

        audio = self._tts.generate(
            speakable,
            sid=self.speaker,
            speed=_rate_speed(rate),
            callback=progress,
        )
        if cancelled():
            raise RuntimeError("本地 VITS 已取消")
        samples = np.asarray(audio.samples, dtype=np.float32)
        if samples.size == 0:
            raise RuntimeError("本地 VITS 没有返回音频")
        return samples, int(audio.sample_rate)
