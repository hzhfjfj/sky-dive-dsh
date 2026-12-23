from __future__ import annotations

import threading
from types import SimpleNamespace

import numpy as np

from voice_ring.audio.runtime import AudioRuntime
from voice_ring.core.scheduler import MonotonicClock, ThreadTimerScheduler
from voice_ring.events import ListEventSink

from conftest import wait_until


class FakeSource:
    def __init__(self, pcm: bytes) -> None:
        self.pcm = pcm
        self.on_block = None
        self.started = False

    def start(self):
        self.started = True
        # Deliver the whole prepared signal as 20ms blocks.
        for offset in range(0, len(self.pcm), 640):
            self.on_block(self.pcm[offset : offset + 640])
        return True, "fake mic"

    def stop(self):
        self.started = False


class FakeSpeechDetector:
    def analyze(self, pcm):
        return SimpleNamespace(available=True, has_speech=True, speech_ms=1000)


class FakeAsr:
    def __init__(self) -> None:
        self.calls = 0

    def transcribe(self, pcm):
        self.calls += 1
        return "小D你好"


class FakeConversation:
    def __init__(self) -> None:
        self.submitted: list[str] = []
        self.event = threading.Event()
        self.closed = False

    def submit_user(self, content):
        self.submitted.append(content)
        self.event.set()
        return True

    def close(self):
        self.closed = True


def make_pcm() -> bytes:
    sr = 16_000
    silence1 = np.zeros(int(0.3 * sr))
    t = np.arange(int(1.2 * sr)) / sr
    tone = np.sin(2 * np.pi * 1000 * t) * 7000
    silence2 = np.zeros(int(0.8 * sr))
    return np.concatenate([silence1, tone, silence2]).astype("<i2").tobytes()


def test_dsh_reply_skips_body_tts_when_it_repeats_the_ack():
    spoken: list[str] = []

    class Announcer:
        def announce_reply(self, text):
            spoken.append(text)
            return text

    class Conversation:
        announcer = Announcer()

        def reply_repeats_ack(self, ack, reply):
            return True

    fake = SimpleNamespace(
        _last_dsh_reply="",
        _last_dsh_speech="",
        _last_dsh_ack="好的，我这就检查。",
        conversation=Conversation(),
        events=ListEventSink(),
    )
    AudioRuntime._on_dsh_reply(fake, "好的，我这就检查。")
    assert spoken == []
    assert fake._last_dsh_speech == ""
    assert fake._last_dsh_ack == ""
    assert any(event.kind == "dsh_reply" for event in fake.events.events)


def test_dsh_reply_announces_body_when_it_adds_information():
    spoken: list[str] = []

    class Announcer:
        def announce_reply(self, text):
            spoken.append(text)
            return text

    class Conversation:
        announcer = Announcer()

        def reply_repeats_ack(self, ack, reply):
            return False

    fake = SimpleNamespace(
        _last_dsh_reply="",
        _last_dsh_speech="",
        _last_dsh_ack="好的，我这就检查。",
        conversation=Conversation(),
        events=ListEventSink(),
    )
    AudioRuntime._on_dsh_reply(fake, "检查完成，没有发现问题。")
    assert spoken == ["检查完成，没有发现问题。"]
    assert fake._last_dsh_speech == "检查完成，没有发现问题。"
    assert any(event.kind == "log" for event in fake.events.events) is False


def test_dsh_reply_queues_after_current_audio_when_supported():
    calls: list[tuple[str, str]] = []

    class Announcer:
        def announce_reply(self, text):
            calls.append(("interrupt", text))
            return text

        def announce_reply_after_current(self, text):
            calls.append(("queue", text))
            return text

    class Conversation:
        announcer = Announcer()

        def reply_repeats_ack(self, ack, reply):
            return False

    fake = SimpleNamespace(
        _last_dsh_reply="",
        _last_dsh_speech="",
        _last_dsh_ack="好的，我这就检查。",
        conversation=Conversation(),
        events=ListEventSink(),
    )
    AudioRuntime._on_dsh_reply(fake, "检查完成，没有发现问题。")
    assert calls == [("queue", "检查完成，没有发现问题。")]
    assert fake._last_dsh_speech == "检查完成，没有发现问题。"


class StalledSource:
    def __init__(self) -> None:
        self.starts = 0
        self.stops = 0
        self.on_block = None

    def start(self):
        self.starts += 1
        return True, "stalled fake mic"

    def stop(self):
        self.stops += 1


def test_runtime_watchdog_restarts_a_stalled_input_stream():
    events = ListEventSink()
    source = StalledSource()
    runtime = AudioRuntime(
        asr=FakeAsr(),
        scheduler=ThreadTimerScheduler(),
        events=events,
        conversation=FakeConversation(),
        library=None,
        speech_detector=FakeSpeechDetector(),
        source=source,
        clock=MonotonicClock(),
    )
    # Allow the watchdog to run against this fake source in the test.
    runtime._custom_source = False
    runtime._watchdog_idle_s = 0.2
    try:
        ok, _ = runtime.start()
        assert ok
        assert wait_until(lambda: source.starts >= 2, timeout=5.0)
        assert source.stops >= 1
        assert runtime._input_restarts >= 1
        assert any("无数据，重启输入流" in e.message for e in events.of_kind("log"))
    finally:
        runtime.close()


def test_runtime_audio_path_submits_complete_turn_without_microphone():
    events = ListEventSink()
    conversation = FakeConversation()
    asr = FakeAsr()
    source = FakeSource(make_pcm())
    runtime = AudioRuntime(
        asr=asr,
        scheduler=ThreadTimerScheduler(),
        events=events,
        conversation=conversation,
        library=None,
        speech_detector=FakeSpeechDetector(),
        source=source,
        clock=MonotonicClock(),
    )
    runtime.source.on_block = runtime._on_block
    try:
        ok, _ = runtime.start()
        assert ok
        assert conversation.event.wait(6.0), "complete turn was not submitted"
        assert conversation.submitted == ["你好"]
        assert asr.calls >= 1
        assert any(e.data.get("stage") == "candidate" for e in events.of_kind("recognition"))
        state_events = [e.data.get("state") for e in events.of_kind("state")]
        assert "listening" in state_events
    finally:
        runtime.close()
    assert conversation.closed is True
