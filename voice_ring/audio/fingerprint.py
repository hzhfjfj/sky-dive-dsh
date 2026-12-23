"""Bloom/background-noise acoustic signature.

Ported from the Java reference:
  * 8-band sign pattern per frame -> 4-gram FNV-1a 32-bit hashes, top-64
    (only hashes occurring at least twice)
  * 24-dimensional log-band spectral profile, mean-removed and L2-normalized
  * 16k mono PCM16, NFFT 1024, hop 512, Hann window
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


SAMPLE_RATE = 16_000
NFFT = 1024
HOP = 512
NGRAM = 4
TOPK = 64
HALF = NFFT // 2 + 1

BAND_LO = (150, 300, 600, 1200, 2400, 3200, 4800, 6000)
BAND_HI = (300, 600, 1200, 2400, 3200, 4800, 6000, 7800)

_HANN = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(NFFT) / (NFFT - 1))
_FREQS = np.arange(HALF) * SAMPLE_RATE / NFFT


def _bins_for(lo: float, hi: float) -> tuple[int, int]:
    idx = np.flatnonzero((_FREQS >= lo) & (_FREQS < hi))
    if idx.size == 0:
        return 0, 0
    return int(idx[0]), int(idx[-1]) + 1


_BAND_BINS = tuple(_bins_for(lo, hi) for lo, hi in zip(BAND_LO, BAND_HI))

_LO = np.log10(150.0)
_HI = np.log10(7800.0)
_PROFILE_BINS = []
for _b in range(24):
    _e0 = 10.0 ** (_LO + (_HI - _LO) * _b / 24.0)
    _e1 = 10.0 ** (_LO + (_HI - _LO) * (_b + 1) / 24.0)
    _PROFILE_BINS.append(_bins_for(_e0, _e1))
_PROFILE_BINS = tuple(_PROFILE_BINS)


@dataclass(frozen=True)
class NoiseSignature:
    hashes: tuple[int, ...]
    profile: tuple[float, ...]
    cv: float
    rms: float
    peak: float
    frames: int


def pcm16_to_float(pcm: bytes) -> np.ndarray:
    if not pcm:
        return np.zeros(0, dtype=np.float64)
    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float64)
    return samples / 32768.0


def resample_linear(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    if samples.size == 0 or src_rate <= 0 or dst_rate <= 0 or src_rate == dst_rate:
        return samples
    n = int(samples.size * dst_rate / src_rate)
    if n <= 0:
        return np.zeros(0, dtype=np.float64)
    positions = np.arange(n, dtype=np.float64) * (src_rate / dst_rate)
    return np.interp(positions, np.arange(samples.size, dtype=np.float64), samples)


def extract_samples(samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> NoiseSignature:
    """Extract a signature from float samples in [-1, 1)."""
    a = np.asarray(samples, dtype=np.float64)
    if sample_rate != SAMPLE_RATE:
        a = resample_linear(a, sample_rate, SAMPLE_RATE)
    n = int(a.size)
    frames = 1 if n < NFFT else 1 + (n - NFFT) // HOP

    avg_spec = np.zeros(HALF, dtype=np.float64)
    frame_energy = np.zeros(frames, dtype=np.float64)
    syms = np.zeros(frames, dtype=np.int64)

    for f in range(frames):
        start = f * HOP
        segment = a[start : start + NFFT]
        if segment.size < NFFT:
            segment = np.pad(segment, (0, NFFT - segment.size))
        spectrum = np.fft.rfft(segment * _HANN)
        mag = np.abs(spectrum)
        avg_spec += mag
        frame_energy[f] = float(np.sum(mag))
        band_db = np.empty(8, dtype=np.float64)
        for b, (lo, hi) in enumerate(_BAND_BINS):
            energy = 1e-9 + (float(np.sum(mag[lo:hi])) if hi > lo else 0.0)
            band_db[b] = 10.0 * np.log10(energy)
        mean_db = float(np.mean(band_db))
        sym = 0
        for b in range(8):
            if band_db[b] - mean_db > 0.0:
                sym |= 1 << b
        syms[f] = sym

    avg_spec /= max(1, frames)
    profile = np.empty(24, dtype=np.float64)
    for b, (lo, hi) in enumerate(_PROFILE_BINS):
        if hi <= lo:
            profile[b] = -9.0
        else:
            profile[b] = np.log10(1e-9 + float(np.sum(avg_spec[lo:hi])))
    profile -= np.mean(profile)
    norm = float(np.sqrt(np.sum(profile * profile)))
    if norm < 1e-12:
        norm = 1.0
    profile /= norm

    em = float(np.mean(frame_energy))
    if em > 0.0:
        ev = float(np.mean((frame_energy - em) ** 2))
        cv = float(np.sqrt(ev) / em)
    else:
        cv = 0.0

    rms = float(np.sqrt(np.mean(a * a))) if n > 0 else 0.0
    peak = float(np.max(np.abs(a))) if n > 0 else 0.0

    counts: dict[int, int] = {}
    if frames >= NGRAM:
        for i in range(frames - NGRAM + 1):
            h = 2166136261
            for j in range(NGRAM):
                h ^= int(syms[i + j])
                h = (h * 16777619) & 0xFFFFFFFF
            counts[h] = counts.get(h, 0) + 1
    ranked = sorted(counts.items(), key=lambda kv: -kv[1])
    hashes = tuple(h for h, count in ranked[:TOPK] if count >= 2)

    return NoiseSignature(
        hashes=hashes,
        profile=tuple(float(v) for v in profile),
        cv=cv,
        rms=rms,
        peak=peak,
        frames=frames,
    )


def extract_pcm16(pcm: bytes, sample_rate: int = SAMPLE_RATE) -> NoiseSignature:
    return extract_samples(pcm16_to_float(pcm), sample_rate)
