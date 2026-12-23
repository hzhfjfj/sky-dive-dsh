from __future__ import annotations

from voice_ring.config import EngineConfig
from voice_ring.core.ring import Chunk, ChunkRing


def test_ring_overwrites_oldest_and_tracks_read_pointer(engine_factory):
    eng = engine_factory({})
    for i in range(70):
        eng.engine.on_chunk(bytes([i + 1]), end_time_ms=i * 10)
    ring = eng.engine.ring
    assert len(ring) == 64
    assert ring.oldest.seq == 6
    assert ring.newest.seq == 69
    # Recognized audio is consumed from recognition, while the physical slots
    # still only move by overwrite.
    assert eng.engine.read_seq == 70
    assert eng.engine.active_start_seq == -1
    assert eng.engine.next_seq == 70
    assert eng.delivered == []


def test_real_circular_storage_never_resets_on_recognition():
    ring = ChunkRing(max_chunks=3)
    for seq in range(5):
        ring.append(Chunk(seq, bytes([seq]), seq * 1000))
    assert len(ring) == 3
    assert [c.seq for c in ring] == [2, 3, 4]
    evicted = ring.append(Chunk(5, b"xx", 5000))
    assert [c.seq for c in evicted] == [2]
    assert [c.seq for c in ring] == [3, 4, 5]


def test_wake_split_across_chunks_then_model_submit(engine_factory):
    eng = engine_factory({b"aa": "小D", b"aabb": "小D左移三毫米"})
    eng.engine.on_chunk(b"aa", 0)
    assert eng.engine.active_start_seq == 0
    assert eng.engine.next_seq == 1
    assert eng.delivered == []
    eng.engine.on_chunk(b"bb", 400)
    assert eng.engine.pending is not None
    assert eng.engine.pending.end_seq == 2
    # The whole command is consumed as soon as it is confirmed valid; only
    # the text waits for the dedupe window.
    assert eng.engine.read_seq == 2
    assert eng.engine.active_start_seq == -1
    assert eng.delivered == []  # dedupe window
    eng.scheduler.advance(1000)
    assert eng.delivered == ["左移三毫米"]
    assert eng.engine.read_seq == 2
    assert eng.engine.active_start_seq == -1


def test_wake_alone_then_too_short_then_complete(engine_factory):
    eng = engine_factory(
        {b"aa": "小D", b"aabb": "小D好", b"aabbcc": "小D你好"}
    )
    eng.engine.on_chunk(b"aa", 0)
    eng.engine.on_chunk(b"bb", 200)
    assert eng.engine.pending is None
    assert eng.delivered == []
    assert eng.engine.active_start_seq == 0
    eng.engine.on_chunk(b"cc", 400)
    eng.scheduler.advance(1000)
    assert eng.delivered == ["你好"]


def test_min_turn_chars_is_configurable(engine_factory):
    cfg = EngineConfig(min_turn_chars=1)
    eng = engine_factory({b"aa": "小D好"}, config=cfg)
    # "小D好": wake + one content char; with min=1 this is complete.
    eng.engine.on_chunk(b"aa", 0)
    eng.scheduler.advance(1000)
    assert eng.delivered == ["好"]


def test_natural_content_is_not_command_rewritten(engine_factory):
    eng = engine_factory({b"aa": "小D"})
    raw = "小D我想去上海"
    eng2 = engine_factory({b"xx": raw})
    eng2.engine.on_chunk(b"xx", 0)
    eng2.scheduler.advance(1000)
    assert eng2.delivered == ["我想去上海"]
    assert "向" not in eng2.delivered[0]


def test_wake_in_middle_is_removed_without_losing_prefix(engine_factory):
    eng = engine_factory({b"xx": "今天小D帮我查天气"})
    eng.engine.on_chunk(b"xx", 0)
    eng.scheduler.advance(1000)
    assert eng.delivered == ["今天帮我查天气"]


def test_punctuation_and_leading_comma_preserved_trimmed(engine_factory):
    eng = engine_factory({b"xx": "小D，今天天气怎么样？"})
    eng.engine.on_chunk(b"xx", 0)
    eng.scheduler.advance(1000)
    assert eng.delivered == ["今天天气怎么样？"]


def test_two_valid_within_dedupe_window_keeps_latter_only(engine_factory):
    eng = engine_factory(
        {b"aa": "小D", b"aabb": "小D帮我", b"cc": "小D帮我查天气"}
    )
    eng.engine.on_chunk(b"aa", 0)
    eng.engine.on_chunk(b"bb", 100)
    first = eng.engine.pending
    assert first is not None and first.content == "帮我"
    assert eng.engine.read_seq == 2
    assert eng.engine.active_start_seq == -1
    eng.clock.advance(100)
    # A new complete command must carry its own 小D; the old wake is gone.
    eng.engine.on_chunk(b"cc", 300)
    second = eng.engine.pending
    assert second is not None and second is not first
    assert second.content == "帮我查天气"
    assert second.end_seq == 3
    eng.scheduler.advance(299)
    assert eng.delivered == []
    eng.scheduler.advance(1)
    assert eng.delivered == ["帮我查天气"]


def test_two_valid_at_least_dedupe_window_apart_both_submit_in_order(engine_factory):
    eng = engine_factory(
        {
            b"aa": "小D",
            b"aabb": "小D左移三毫米",
            b"cc": "小D",
            b"ccdd": "小D右移五毫米",
        }
    )
    eng.engine.on_chunk(b"aa", 0)
    eng.engine.on_chunk(b"bb", 300)
    eng.scheduler.advance(1000)
    assert eng.delivered == ["左移三毫米"]
    eng.engine.on_chunk(b"cc", 1500)
    eng.engine.on_chunk(b"dd", 1600)
    eng.scheduler.advance(1000)
    assert eng.delivered == ["左移三毫米", "右移五毫米"]


def test_validity_is_max_min_over_whole_segment_not_adjacent(engine_factory):
    eng = engine_factory(
        {b"aa": "小D", b"aabb": "小D好", b"aabbcc": "小D帮我查天气"}
    )
    eng.engine.on_chunk(b"aa", 0)
    eng.engine.on_chunk(b"bb", 6000)
    assert eng.engine.pending is None  # "好" is below min length
    eng.engine.on_chunk(b"cc", 13000)
    assert eng.engine.pending is None
    assert eng.delivered == []
    assert eng.engine.read_seq == 3
    assert eng.engine.active_start_seq == -1
    assert len(eng.engine.ring) == 3
    assert any(
        e.kind == "recognition" and e.data["stage"] == "time"
        for e in eng.events.events
    )


def test_long_command_spanning_more_than_three_seconds_is_valid(engine_factory):
    eng = engine_factory(
        {b"aa": "小D", b"aabb": "小D好", b"aabbcc": "小D帮我查天气"}
    )
    eng.engine.on_chunk(b"aa", 0)
    eng.engine.on_chunk(b"bb", 3000)
    assert eng.engine.pending is None  # "好" is below min length
    eng.engine.on_chunk(b"cc", 6000)
    eng.scheduler.advance(1000)
    assert eng.delivered == ["帮我查天气"]


def test_invalid_does_not_replace_pending_and_pending_still_submits(engine_factory):
    eng = engine_factory(
        {b"aa": "小D", b"aabb": "小D帮我", b"cc": "小D好"}
    )
    eng.engine.on_chunk(b"aa", 0)
    eng.engine.on_chunk(b"bb", 100)
    first = eng.engine.pending
    assert first is not None
    assert eng.engine.read_seq == 2
    eng.engine.on_chunk(b"cc", 4000)  # separate new wake, but too short content
    assert eng.engine.pending is first
    assert eng.engine.read_seq == 2
    assert eng.engine.active_start_seq == 2
    assert eng.delivered == []
    eng.scheduler.advance(1000)
    assert eng.delivered == ["帮我"]


def test_garbage_is_not_submitted_and_does_not_clear_ring(engine_factory):
    eng = engine_factory({b"xx": "小D小D小D小D小D"})
    eng.engine.on_chunk(b"xx", 0)
    eng.scheduler.advance(1000)
    assert eng.delivered == []
    assert eng.engine.read_seq == 1
    assert len(eng.engine.ring) == 1
    assert any(
        e.kind == "recognition" and e.data["stage"] == "garbage"
        for e in eng.events.events
    )


def test_no_wake_is_dropped_immediately_but_ring_storage_remains(engine_factory):
    eng = engine_factory({})
    for i in range(10):
        eng.engine.on_chunk(bytes([100 + i]), i * 100)
    assert eng.delivered == []
    assert len(eng.engine.ring) == 10
    assert eng.engine.active_start_seq == -1
    assert eng.engine.read_seq == 10
    assert len([e for e in eng.events.events if e.kind == "ring"]) == 10


def test_suffix_scan_chooses_newest_suffix_with_wake(engine_factory):
    texts = {
        b"aa": "没有唤醒",
        b"bb": "小D",
        b"bbcc": "小D帮我",
        b"aabb": "没有唤醒小D",
        b"aabbcc": "没有唤醒小D帮我",
    }
    eng = engine_factory(texts)
    eng.engine.on_chunk(b"aa", 0)
    assert eng.engine.active_start_seq == -1
    eng.engine.on_chunk(b"bb", 100)
    # "ab" also contains the wake, but the newest suffix "b" wins.
    assert eng.engine.active_start_seq == 1
    eng.engine.on_chunk(b"cc", 200)
    assert eng.engine.active_start_seq == -1
    assert eng.engine.read_seq == 3
    assert eng.engine.pending is not None
    eng.scheduler.advance(1000)
    assert eng.delivered == ["帮我"]


def test_newest_suffix_anchor_after_unlock_uses_latest_wake(engine_factory):
    texts = {
        b"aa": "小D",
        b"aabb": "小D帮我",
        b"cc": "小D",
        b"ccdd": "小D再见",
    }
    eng = engine_factory(texts)
    eng.engine.on_chunk(b"aa", 0)
    eng.engine.on_chunk(b"bb", 200)
    eng.scheduler.advance(1000)
    assert eng.delivered == ["帮我"]
    assert eng.engine.read_seq == 2
    eng.engine.on_chunk(b"cc", 3000)
    assert eng.engine.active_start_seq == 2
    eng.engine.on_chunk(b"dd", 3200)
    assert eng.engine.active_start_seq == -1
    assert eng.engine.read_seq == 4
    eng.scheduler.advance(1000)
    assert eng.delivered == ["帮我", "再见"]


def test_valid_command_audio_is_consumed_immediately_and_not_reused(engine_factory):
    eng = engine_factory(
        {b"aa": "小D", b"aabb": "小D帮我", b"cc": "查天气"}
    )
    eng.engine.on_chunk(b"aa", 0)
    eng.engine.on_chunk(b"bb", 100)
    first = eng.engine.pending
    assert first is not None
    assert first.raw == "小D帮我"
    assert eng.engine.read_seq == 2
    assert eng.engine.active_start_seq == -1
    # Speech after the command must not be attached to the consumed 小D.
    eng.engine.on_chunk(b"cc", 200)
    assert eng.engine.pending is first
    assert eng.engine.read_seq == 3
    assert eng.engine.active_start_seq == -1
    eng.scheduler.advance(1000)
    assert eng.delivered == ["帮我"]


def test_ring_audio_duration_cap_overwrites_oldest(engine_factory):
    cfg = EngineConfig(ring_max_chunks=64, ring_max_audio_ms=60)
    eng = engine_factory({}, config=cfg)
    block = b"\x00" * 640  # 20ms of real 16k PCM16
    for i in range(5):
        eng.engine.on_chunk(block, i * 20)
    assert len(eng.engine.ring) == 3
    assert eng.engine.ring.oldest.seq == 2


def test_no_wake_then_ring_full_does_not_reset(engine_factory):
    eng = engine_factory({})
    for i in range(70):
        eng.engine.on_chunk(bytes([i + 1]), i * 10)
    assert len(eng.engine.ring) == 64
    assert eng.delivered == []
    assert eng.engine.pending is None
