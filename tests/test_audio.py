from __future__ import annotations

import numpy as np
import pytest

from voice_ring import config
from voice_ring.audio.metrics import prefilter_segment, rms_dbfs
from voice_ring.audio.source import MicrophoneSource
from voice_ring.audio.splitter import split_long_pcm
from voice_ring.audio.vad import EnergyVad, VadConfig

SR = 16_000


def make_pcm(parts: list[tuple[float, float]], amplitude: float = 6000.0) -> bytes:
    """parts: list of (duration_s, frequency_hz); frequency 0 means silence."""
    chunks = []
    for seconds, freq in parts:
        n = int(SR * seconds)
        if freq <= 0:
            chunks.append(np.zeros(n, dtype=np.float64))
        else:
            t = np.arange(n, dtype=np.float64) / SR
            chunks.append(np.sin(2 * np.pi * freq * t) * amplitude)
    return np.concatenate(chunks).astype("<i2").tobytes()


def collect_vad(pcm: bytes, feed_size: int | None = None):
    utterances = []
    starts = []
    vad = EnergyVad(
        VadConfig(),
        on_utterance=lambda data, ms: utterances.append((data, ms)),
        on_speech_start=lambda: starts.append(True),
    )
    if feed_size is None:
        vad.feed(pcm)
    else:
        for i in range(0, len(pcm), feed_size):
            vad.feed(pcm[i : i + feed_size])
    return utterances, starts


def test_vad_reference_parameters():
    cfg = VadConfig()
    assert cfg.sample_rate == 16_000
    assert cfg.frame_ms == 20
    assert cfg.threshold_db == -38.0
    assert cfg.attack_ms == 120
    assert cfg.silence_ms == 500
    assert cfg.min_speech_ms == 500
    assert cfg.max_utter_ms == 8_000
    assert cfg.pre_roll_ms == 200


def test_vad_emits_one_utterance_with_preroll():
    pcm = make_pcm([(0.5, 0), (1.0, 1000), (0.8, 0)])
    utterances, starts = collect_vad(pcm)
    assert len(utterances) == 1
    assert len(starts) == 1
    data, duration_ms = utterances[0]
    assert duration_ms == len(data) * 1000 // (SR * 2)
    assert 900 <= duration_ms <= 1600
    assert len(data) % 640 == 0


def test_vad_handles_arbitrary_feed_boundaries():
    pcm = make_pcm([(0.4, 0), (0.8, 800), (0.7, 0)])
    whole, _ = collect_vad(pcm)
    pieces, _ = collect_vad(pcm, feed_size=333)
    assert len(whole) == 1
    assert len(pieces) == 1
    assert pieces[0] == whole[0]


def test_vad_rejects_too_short_speech():
    pcm = make_pcm([(0.4, 0), (0.16, 1000), (0.8, 0)])
    utterances, starts = collect_vad(pcm)
    # Attack fires, but the actual voiced duration (~160ms) is below the
    # 500ms minimum speech gate, so no utterance is emitted.
    assert len(starts) == 1
    assert utterances == []


def test_vad_max_utterance_is_bounded():
    pcm = make_pcm([(0.3, 0), (8.6, 1000), (0.7, 0)])
    utterances, _ = collect_vad(pcm)
    assert utterances
    data, duration_ms = utterances[0]
    assert duration_ms <= 8_000 + 200
    assert len(data) <= 640 * 410


def test_microphone_default_block_is_one_second():
    source = MicrophoneSource(on_block=lambda data: None)
    assert source.block_ms == 1000
    assert source.sample_rate * source.block_ms // 1000 == 16_000


def test_prefilter_thresholds():
    loud = make_pcm([(0.8, 1000)], amplitude=10_000)
    ok, _ = prefilter_segment(loud, 800)
    assert ok
    short = loud[:640 * 10]
    ok, reason = prefilter_segment(short, 200)
    assert not ok and "太短" in reason
    quiet = make_pcm([(0.8, 1000)], amplitude=200)
    ok, _ = prefilter_segment(quiet, 800)
    assert not ok
    assert rms_dbfs(loud) > -36


def test_split_long_pcm_preserves_audio_and_limit():
    pcm = make_pcm([(10.0, 1000)])
    chunks = split_long_pcm(pcm, 8_000)
    assert len(chunks) == 2
    assert max(len(c) for c in chunks) <= 8_000 * 32
    assert b"".join(chunks) == pcm


def test_split_short_pcm_is_unchanged():
    pcm = make_pcm([(1.0, 1000)])
    assert split_long_pcm(pcm, 8_000) == [pcm]


def test_split_prefers_low_energy_valley():
    n = int(10.0 * SR)
    t = np.arange(n) / SR
    samples = np.sin(2 * np.pi * 500 * t) * 5000
    # Create a silent gap near 7.0s inside the 60%-100% search range.
    gap_start = int(7.0 * SR)
    samples[gap_start : gap_start + int(0.08 * SR)] = 0
    pcm = samples.astype("<i2").tobytes()
    chunks = split_long_pcm(pcm, 8_000)
    assert len(chunks) == 2
    first_ms = len(chunks[0]) * 1000 // (SR * 2)
    assert 6900 <= first_ms <= 7100
    assert b"".join(chunks) == pcm


def test_config_constants_match_skill():
    assert config.RING_MAX_CHUNKS == 64
    assert config.RING_MAX_AUDIO_MS == 512_000
    assert config.DEDUPE_MS == 300
    assert config.VALIDITY_MS == 3000
    assert config.MIN_UTTER_MS == 500
    assert config.MIN_RMS_DB == -42.0
    assert config.MIN_PEAK_RATIO == 0.04
    assert config.NOISE_WINDOW_MS == 3000
    assert config.NOISE_COOLDOWN_MS == 5000
    assert config.NOISE_RMS_MIN == 0.010
    assert config.NOISE_MAX_ENTRIES == 256
