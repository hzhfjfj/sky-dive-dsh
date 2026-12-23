"""Offline Paraformer-small ASR through sherpa-onnx (CPU)."""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np

from .base import recognize_pcm


class SherpaParaformer:
    def __init__(
        self,
        model_path: Path,
        tokens_path: Path,
        *,
        num_threads: int = 4,
        sample_rate: int = 16_000,
        feature_dim: int = 80,
        decoding_method: str = "greedy_search",
    ) -> None:
        self.model_path = Path(model_path)
        self.tokens_path = Path(tokens_path)
        self.num_threads = int(num_threads)
        self.sample_rate = int(sample_rate)
        self.feature_dim = int(feature_dim)
        self.decoding_method = decoding_method
        self._recognizer = None
        self.ready = False
        self.last_error = ""
        self._lock = threading.Lock()

    def initialize(self) -> bool:
        with self._lock:
            if self.ready:
                return True
            if not self.model_path.is_file():
                self.last_error = f"ASR 模型不存在：{self.model_path}"
                return False
            if not self.tokens_path.is_file():
                self.last_error = f"ASR tokens 不存在：{self.tokens_path}"
                return False
            try:
                import sherpa_onnx

                self._recognizer = sherpa_onnx.OfflineRecognizer.from_paraformer(
                    paraformer=str(self.model_path),
                    tokens=str(self.tokens_path),
                    num_threads=self.num_threads,
                    sample_rate=self.sample_rate,
                    feature_dim=self.feature_dim,
                    decoding_method=self.decoding_method,
                    debug=False,
                )
                self.ready = True
                self.last_error = ""
                return True
            except Exception as exc:  # noqa: BLE001
                self.last_error = f"Paraformer 初始化失败：{exc}"
                self._recognizer = None
                self.ready = False
                return False

    def transcribe(self, pcm: bytes) -> str:
        with self._lock:
            if not self.ready or self._recognizer is None:
                return ""
            try:
                if not pcm:
                    return ""
                samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
                stream = self._recognizer.create_stream()
                stream.accept_waveform(self.sample_rate, samples)
                self._recognizer.decode_stream(stream)
                result = stream.result
                text = getattr(result, "text", "") or ""
                return text.strip()
            except Exception as exc:  # noqa: BLE001 - engine treats failures as empty text
                self.last_error = f"识别异常：{exc}"
                return ""

    def transcribe_accumulated(self, pcm: bytes) -> str:
        return recognize_pcm(self, pcm)
