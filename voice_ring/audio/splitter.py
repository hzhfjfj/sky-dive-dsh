"""Split long PCM16 audio at the lowest-energy 30ms frame.

Mirrors the reference behavior: for audio longer than max_ms, search the
60%..100% window of the current remaining piece and cut at the minimum-energy
30ms frame. Every returned piece is at most max_ms.
"""

from __future__ import annotations

import numpy as np

from .. import config


def split_long_pcm(
    pcm: bytes,
    max_ms: int = config.MAX_ASR_CHUNK_MS,
    sample_rate: int = config.SAMPLE_RATE,
) -> list[bytes]:
    if not pcm or len(pcm) < 2:
        return []
    if max_ms <= 0:
        max_ms = config.MAX_ASR_CHUNK_MS
    samples = np.frombuffer(pcm, dtype="<i2")
    n = samples.size
    max_samples = max(int(max_ms * sample_rate / 1000), int(sample_rate * 0.03))
    if n <= max_samples:
        return [pcm]

    frame = int(sample_rate * config.SPLIT_FRAME_MS / 1000)
    out: list[bytes] = []
    start = 0
    while start < n:
        if start + max_samples >= n:
            out.append(samples[start:n].astype("<i2", copy=False).tobytes())
            break
        lo = start + int(max_samples * config.SPLIT_WINDOW_START)
        hi = min(n, start + max_samples)
        best = hi
        best_energy = float("inf")
        pos = lo
        while pos + frame <= hi:
            segment = samples[pos : pos + frame].astype(np.float64) / 32768.0
            energy = float(np.sqrt(np.mean(segment * segment)))
            if energy < best_energy:
                best_energy = energy
                best = pos
            pos += frame
        if best <= start:
            best = hi
        out.append(samples[start:best].astype("<i2", copy=False).tobytes())
        start = best
    return out
