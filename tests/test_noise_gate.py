from __future__ import annotations

import numpy as np
import pytest

from voice_ring.audio.bloom import BloomFilter
from voice_ring.audio.fingerprint import extract_pcm16
from voice_ring.audio.noise_gate import (
    BLOOM_BITS_PER_ITEM,
    BLOOM_CAPACITY,
    BLOOM_K,
    BackgroundLibrary,
    NoiseEntry,
)

SR = 16_000


def tone_pcm(freqs=(200.0, 400.0, 800.0), seconds=3.0, amp=2500.0) -> bytes:
    n = int(SR * seconds)
    t = np.arange(n, dtype=np.float64) / SR
    signal = np.zeros(n, dtype=np.float64)
    for f in freqs:
        signal += np.sin(2.0 * np.pi * f * t) * (amp / len(freqs))
    return np.clip(signal, -32767, 32767).astype("<i2").tobytes()


HUM = tone_pcm((200.0, 400.0, 800.0), 3.0, 3500.0)
HISS = tone_pcm((3000.0, 4500.0, 6500.0), 3.0, 3500.0)
QUIET = tone_pcm((200.0, 400.0, 800.0), 3.0, 100.0)


def make_library(tmp_path, **kwargs):
    defaults = dict(
        bloom_capacity=50_000,
        bloom_bits_per_item=16,
        bloom_k=7,
    )
    defaults.update(kwargs)
    return BackgroundLibrary(tmp_path / "noise", **defaults)


def test_bloom_reference_parameters():
    bloom = BloomFilter()
    assert bloom.capacity == BLOOM_CAPACITY == 1_000_000
    assert bloom.bits_per_item == BLOOM_BITS_PER_ITEM == 16
    assert bloom.k == BLOOM_K == 7
    assert bloom.m_bits == 16_000_000
    assert bloom.hit_count((1, 2, 3)) == 0
    bloom.add_all((1, 2, 3))
    assert bloom.hit_count((1, 2, 3)) == 3
    assert bloom.hit_ratio((1, 2, 3, 4)) == 0.75
    assert bloom.n_inserted == 3
    fresh = BloomFilter.from_bytes(bloom.snapshot_bytes())
    assert fresh.hit_count((1, 2, 3)) == 3
    assert fresh.n_inserted == 3
    with pytest.raises(ValueError):
        BloomFilter.from_bytes(b"not a bloom")


def test_fingerprint_shape_and_determinism():
    a = extract_pcm16(HUM)
    b = extract_pcm16(HUM)
    c = extract_pcm16(HISS)
    assert len(a.profile) == 24
    assert a.hashes == b.hashes
    assert a.profile == b.profile
    assert a.rms == pytest.approx(b.rms)
    assert a.rms >= 0.010
    assert a.profile != c.profile
    assert all(-1.0 <= v <= 1.0 for v in a.profile)
    assert len(a.hashes) <= 64
    assert all(0 <= h <= 0xFFFFFFFF for h in a.hashes)
    assert a.cv > 0


def test_known_background_dropped_only_when_no_speech(tmp_path):
    lib = make_library(tmp_path)
    probe = lib.probe(HUM)
    decision = lib.learn_background(probe, False, 3000, since_speech_ms=60_000)
    assert decision.enrolled
    assert lib.entry_count == 1
    assert lib.bloom.n_inserted > 0

    # Known background + no speech -> drop current segment.
    probe = lib.probe(HUM)
    assert probe.matched
    decision = lib.evaluate_pre(probe, has_speech=False, speech_ms=0)
    assert decision.drop

    # Same background but human speech -> pass even though fingerprint matches.
    decision = lib.evaluate_pre(probe, has_speech=True, speech_ms=1200)
    assert not decision.drop
    assert decision.known

    # Detector unavailable -> fail-open.
    decision = lib.evaluate_pre(probe, has_speech=True, speech_ms=-1)
    assert not decision.drop


def test_loud_transient_is_not_enrolled_as_background(tmp_path):
    lib = make_library(tmp_path)
    loud = tone_pcm((200.0,), 3.0, 30000.0)
    probe = lib.probe(loud)
    assert probe.signature.peak > 0.6
    decision = lib.learn_background(
        probe, False, 3000, since_speech_ms=60_000
    )
    assert not decision.enrolled
    assert lib.entry_count == 0


def test_new_noise_is_not_dropped_and_learns_on_next_window(tmp_path):
    lib = make_library(tmp_path)
    hum = lib.probe(HUM)
    lib.learn_background(hum, False, 3000, since_speech_ms=60_000)

    new_probe = lib.probe(HISS)
    decision = lib.evaluate_pre(new_probe, has_speech=False, speech_ms=0)
    assert not decision.drop
    assert not new_probe.matched
    # Bloom is only a prefilter: a new environment may be unseen, but even if
    # seen without an exact match it must pass.
    assert decision.drop is False
    if not new_probe.bloom_seen:
        assert "Bloom 预筛未见" in decision.reason

    learned = lib.learn_background(
        new_probe, False, 3000, since_speech_ms=60_000
    )
    assert learned.enrolled
    assert lib.entry_count == 2
    next_probe = lib.probe(HISS)
    assert lib.evaluate_pre(next_probe, False, 0).drop


def test_learning_conditions(tmp_path):
    lib = make_library(tmp_path)
    probe = lib.probe(HISS)

    # Speech in the window -> never enroll.
    d = lib.learn_background(probe, True, 3000, since_speech_ms=60_000)
    assert not d.enrolled
    # Speech-ended cooldown (<5s) -> skip.
    d = lib.learn_background(probe, False, 3000, since_speech_ms=4_999)
    assert not d.enrolled
    # Too quiet -> skip.
    quiet = lib.probe(QUIET)
    d = lib.learn_background(quiet, False, 3000, since_speech_ms=60_000)
    assert not d.enrolled
    # Window too short -> skip.
    d = lib.learn_background(probe, False, 699, since_speech_ms=60_000)
    assert not d.enrolled
    assert lib.entry_count == 0

    # Exactly at cooldown boundary -> enroll.
    d = lib.learn_background(probe, False, 3000, since_speech_ms=5_000)
    assert d.enrolled
    # Known background must not be added again.
    again = lib.probe(HISS)
    d = lib.learn_background(again, False, 3000, since_speech_ms=60_000)
    assert d.known
    assert not d.enrolled
    assert lib.entry_count == 1


def test_learning_skips_when_max_entries_reached(tmp_path):
    lib = make_library(tmp_path, max_entries=1)
    hum = lib.probe(HUM)
    assert lib.learn_background(hum, False, 3000, since_speech_ms=60_000).enrolled
    hiss = lib.probe(HISS)
    d = lib.learn_background(hiss, False, 3000, since_speech_ms=60_000)
    assert not d.enrolled
    assert "背景库已满" in d.reason
    assert lib.entry_count == 1


def test_persistence_restore_and_clear(tmp_path):
    lib = make_library(tmp_path)
    d = lib.learn_background(
        lib.probe(HUM), False, 3000, since_speech_ms=60_000
    )
    assert d.enrolled
    assert lib.bloom_file.is_file()
    assert lib.library_file.is_file()

    reopened = make_library(tmp_path)
    assert reopened.entry_count == 1
    assert reopened.probe(HUM).matched

    reopened.reset_all()
    assert reopened.entry_count == 0
    assert reopened.bloom.n_inserted == 0
    assert not reopened.bloom_file.exists()
    assert not reopened.library_file.exists()
    assert reopened.version_file.is_file()

    reset_reopened = make_library(tmp_path)
    assert reset_reopened.entry_count == 0
    assert reset_reopened.bloom.n_inserted == 0
    assert not reset_reopened.probe(HUM).matched


def test_version_change_and_corruption_rebuild(tmp_path):
    lib = make_library(tmp_path)
    lib.learn_background(lib.probe(HUM), False, 3000, since_speech_ms=60_000)

    lib.version_file.write_text("old-version", encoding="utf-8")
    migrated = make_library(tmp_path)
    assert migrated.entry_count == 0
    assert migrated.bloom.n_inserted == 0
    assert migrated.version_file.read_text(encoding="utf-8") == "vra-py-1"
    assert not migrated.probe(HUM).matched

    # Files that look like the current version but are corrupt must rebuild.
    corrupt = make_library(tmp_path)
    corrupt.learn_background(corrupt.probe(HUM), False, 3000, since_speech_ms=60_000)
    corrupt.bloom_file.write_bytes(b"garbage bloom")
    corrupt.library_file.write_bytes(b"garbage library")
    rebuilt = make_library(tmp_path)
    assert rebuilt.entry_count == 0
    assert rebuilt.bloom.n_inserted == 0
    err = rebuilt.take_error()
    assert "Bloom" in err or "环境音库" in err
