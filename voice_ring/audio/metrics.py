"""Small PCM16 level helpers shared by the VAD and pre-ASR gate."""

from __future__ import annotations

import math

import numpy as np

from .. import config


def pcm16_to_float(pcm: bytes) -> np.ndarray:
    """Convert little-endian PCM16 bytes to float32 samples in [-1, 1)."""
    if not pcm:
        return np.zeros(0, dtype=np.float32)
    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
    return samples / 32768.0


def rms(pcm: bytes) -> float:
    if not pcm or len(pcm) < 2:
        return 0.0
    samples = pcm16_to_float(pcm)
    return float(np.sqrt(np.mean(np.square(samples, dtype=np.float32))))


def rms_dbfs(pcm: bytes) -> float:
    value = rms(pcm)
    if value <= 1e-9:
        return -90.0
    return 20.0 * math.log10(value)


def peak_ratio(pcm: bytes) -> float:
    if not pcm or len(pcm) < 2:
        return 0.0
    samples = np.frombuffer(pcm, dtype="<i2")
    if samples.size == 0:
        return 0.0
    return float(np.max(np.abs(samples.astype(np.int32)))) / 32768.0


def prefilter_segment(
    pcm: bytes,
    duration_ms: int,
    *,
    min_ms: int = config.MIN_UTTER_MS,
    min_rms_db: float = config.MIN_RMS_DB,
    min_peak: float = config.MIN_PEAK_RATIO,
) -> tuple[bool, str]:
    """Coarse duration/energy gate applied after VAD and before speech detection."""
    if duration_ms < min_ms:
        return False, f"语音段太短（{duration_ms}ms < {min_ms}ms），忽略"
    db = rms_dbfs(pcm)
    peak = peak_ratio(pcm)
    if db < min_rms_db or peak < min_peak:
        return False, (
            f"环境音/远场语音，忽略（{duration_ms}ms 音量{db:.1f}dB "
            f"峰值{peak:.2f}）"
        )
    return True, "通过时长/能量预筛"
