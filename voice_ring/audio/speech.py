"""Silero VAD speech detector through sherpa-onnx.

The detector answers only "is there human speech in this PCM". It is used by
both the online gate and the independent 3s background-learning windows.
Any failure is fail-open: reported as unknown + has_speech=True, so the gate
never drops speech merely because the detector is missing.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .fingerprint import SAMPLE_RATE

WINDOW = 512  # Silero VAD at 16 kHz
SPEECH_MS_MIN = 160


@dataclass(frozen=True)
class SpeechInfo:
    available: bool
    has_speech: bool
    speech_ms: int
    speech_frames: int = 0

    @staticmethod
    def unknown() -> "SpeechInfo":
        return SpeechInfo(available=False, has_speech=True, speech_ms=-1, speech_frames=0)


class SileroSpeechDetector:
    def __init__(self, model_path: Path) -> None:
        self.model_path = Path(model_path)
        self._vad = None
        self.ready = False
        self.last_error = ""
        self._lock = threading.Lock()

    def initialize(self) -> bool:
        with self._lock:
            if self.ready:
                return True
            if not self.model_path.is_file():
                self.last_error = f"Silero VAD 模型不存在：{self.model_path}"
                return False
            try:
                import sherpa_onnx

                cfg = sherpa_onnx.VadModelConfig()
                cfg.silero_vad.model = str(self.model_path)
                cfg.silero_vad.threshold = 0.5
                cfg.silero_vad.min_silence_duration = 0.25
                cfg.silero_vad.min_speech_duration = 0.25
                cfg.silero_vad.window_size = WINDOW
                cfg.silero_vad.max_speech_duration = 20.0
                cfg.sample_rate = SAMPLE_RATE
                cfg.num_threads = 1
                cfg.provider = "cpu"
                cfg.debug = False
                # sherpa-onnx 2.x exposes VoiceActivityDetector (the older 1.x
                # Python examples called it Vad). Both wrap the same Silero VAD.
                if hasattr(sherpa_onnx, "VoiceActivityDetector"):
                    self._vad = sherpa_onnx.VoiceActivityDetector(cfg, 30.0)
                else:  # pragma: no cover - compatibility with older wheels
                    self._vad = sherpa_onnx.Vad(cfg)  # type: ignore[attr-defined]
                self.ready = True
                self.last_error = ""
                return True
            except Exception as exc:  # noqa: BLE001 - fail-open by design
                self.last_error = f"Silero VAD 初始化失败：{exc}"
                self._vad = None
                self.ready = False
                return False

    def analyze(self, pcm: bytes) -> SpeechInfo:
        with self._lock:
            if not self.ready or self._vad is None:
                return SpeechInfo.unknown()
            try:
                if not pcm or len(pcm) < 2:
                    return SpeechInfo(True, False, 0, 0)
                samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
                vad = self._vad
                try:
                    vad.reset()
                except Exception:  # noqa: BLE001
                    pass
                speech_frames = 0
                pos = 0
                total = int(samples.size)
                while pos < total:
                    chunk = samples[pos : pos + WINDOW]
                    if chunk.size < WINDOW:
                        chunk = np.pad(chunk, (0, WINDOW - chunk.size))
                    vad.accept_waveform(chunk)
                    try:
                        if bool(vad.is_speech_detected()):
                            speech_frames += 1
                    except Exception:  # noqa: BLE001
                        pass
                    pos += WINDOW
                try:
                    vad.flush()
                except Exception:  # noqa: BLE001
                    pass
                speech_ms = speech_frames * WINDOW * 1000 // SAMPLE_RATE
                has_speech = speech_ms >= SPEECH_MS_MIN
                return SpeechInfo(True, has_speech, speech_ms, speech_frames)
            except Exception:  # noqa: BLE001 - fail-open on any runtime error
                return SpeechInfo.unknown()
