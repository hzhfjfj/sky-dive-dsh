from __future__ import annotations

from voice_ring.config import EngineConfig
from voice_ring.conversation.client import ModelSettings
from voice_ring.conversation.manager import ConversationManager
from voice_ring.core.engine import VoiceEngine
from voice_ring.events import ListEventSink

from conftest import ManualClock, ManualScheduler, MapAsr, RecordingTts, wait_until


class FixedClient:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.calls = []

    def chat(self, messages):
        self.calls.append(list(messages))
        return self.reply


def test_asr_to_model_to_context_to_tts_end_to_end():
    events = ListEventSink()
    clock = ManualClock()
    scheduler = ManualScheduler(clock)
    asr = MapAsr({b"aa": "小D", b"aabb": "小D你好"})
    tts = RecordingTts()
    client = FixedClient("你好，有什么可以帮你？")
    manager = ConversationManager(
        ModelSettings(system_prompt="SYS"),
        tts,
        events,
        client_factory=lambda _settings: client,
    )
    engine = VoiceEngine(
        asr,
        scheduler,
        clock=clock,
        events=events,
        dispatch=lambda fn: fn(),
        config=EngineConfig(),
        on_user_text=manager.submit_user,
    )
    try:
        engine.on_chunk(b"aa", 0)
        engine.on_chunk(b"bb", 400)
        assert "你好" not in "".join(e.message for e in events.of_kind("assistant_message"))
        scheduler.advance(1000)
        assert wait_until(lambda: len(events.of_kind("assistant_message")) == 1)
        assert [m.content for m in client.calls[0]] == ["SYS", "你好"]
        assert manager.context_messages()[-1].content == "你好，有什么可以帮你？"
        assert tts.spoken == ["你好，有什么可以帮你？"]
        assert engine.read_seq == 2
        assert engine.active_start_seq == -1
    finally:
        manager.close()


def test_dedupe_window_means_only_the_newest_turn_reaches_model():
    events = ListEventSink()
    clock = ManualClock()
    scheduler = ManualScheduler(clock)
    asr = MapAsr(
        {
            b"aa": "小D",
            b"aabb": "小D帮我",
            b"cc": "小D帮我查天气",
        }
    )
    tts = RecordingTts()
    client = FixedClient("好的")
    manager = ConversationManager(
        ModelSettings(system_prompt="SYS"), tts, events, client_factory=lambda _s: client
    )
    engine = VoiceEngine(
        asr,
        scheduler,
        clock=clock,
        events=events,
        dispatch=lambda fn: fn(),
        on_user_text=manager.submit_user,
    )
    try:
        engine.on_chunk(b"aa", 0)
        engine.on_chunk(b"bb", 100)
        clock.advance(200)
        engine.on_chunk(b"cc", 300)
        scheduler.advance(1000)
        assert wait_until(lambda: len(events.of_kind("assistant_message")) == 1)
        # Only the final complete phrase is submitted to the model.
        assert [m.content for m in client.calls[0]] == ["SYS", "帮我查天气"]
        assert manager.context_count == 2
    finally:
        manager.close()
