from __future__ import annotations

import json
import threading
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pytest

from voice_ring.audio.runtime import AudioRuntime
from voice_ring.core.scheduler import MonotonicClock, ThreadTimerScheduler
from voice_ring.dsh_bridge import DshBridge
from voice_ring.events import ListEventSink

from conftest import wait_until


def get_json(url, headers=None):
    request = Request(url, headers=headers or {})
    with urlopen(request, timeout=3) as response:
        return json.loads(response.read().decode("utf-8")), dict(response.headers)


def post_json(url, payload, headers=None):
    request = Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **(headers or {})},
        method="POST",
    )
    with urlopen(request, timeout=3) as response:
        return json.loads(response.read().decode("utf-8")), dict(response.headers)


def test_bridge_pending_queue_reply_and_cors():
    replies = []
    bridge = DshBridge(
        0,
        on_reply=replies.append,
        status_provider=lambda: {"listening": True, "dsh_mode": True},
    )
    ok, base = bridge.start()
    assert ok and bridge.active
    origin = "http://127.0.0.1:53714"
    try:
        status, headers = get_json(base + "/status", {"Origin": origin})
        assert status["ok"] is True
        assert status["listening"] is True
        assert status["dsh_mode"] is True
        assert headers.get("Access-Control-Allow-Origin") == origin

        assert bridge.publish("你好") == 1
        assert bridge.publish("帮我查天气") == 2
        data, _ = get_json(base + "/pending?since=0", {"Origin": origin})
        assert [line["text"] for line in data["lines"]] == ["你好", "帮我查天气"]
        assert data["last"] == 2

        data, _ = get_json(base + "/pending?since=1", {"Origin": origin})
        assert [line["i"] for line in data["lines"]] == [2]

        result, headers = post_json(base + "/reply", {"text": "DSH 的最终回复"}, {"Origin": origin})
        assert result["ok"] is True
        assert replies == ["DSH 的最终回复"]
        assert headers.get("Access-Control-Allow-Origin") == origin

        # Desktop DSH loads from its trusted custom scheme.
        dsh_origin = "dsh-app://dsh"
        status, headers = get_json(base + "/status", {"Origin": dsh_origin})
        assert headers.get("Access-Control-Allow-Origin") == dsh_origin

        # Websites on non-local origins must not receive CORS permission.
        _, headers = get_json(base + "/status", {"Origin": "https://example.com"})
        assert "Access-Control-Allow-Origin" not in headers

        status, _ = get_json(base + "/status", {"Origin": origin})
        assert status["pending_polls"] >= 2
        assert status["last_pending_origin"] == origin
        assert status["reply_posts"] == 1
        assert status["last_reply_text"] == "DSH 的最终回复"

        result, _ = post_json(
            base + "/client-event",
            {"kind": "session-registered", "detail": {"canInject": True}},
            {"Origin": origin},
        )
        assert result["ok"] is True
        status, _ = get_json(base + "/status", {"Origin": origin})
        assert status["client_events"] == 1
        assert status["last_client_event"]["kind"] == "session-registered"
        assert status["last_client_event"]["detail"]["canInject"] is True

        with pytest.raises(HTTPError) as info:
            post_json(base + "/reply", {"text": ""}, {"Origin": origin})
        assert info.value.code == 400
    finally:
        bridge.stop()
    assert bridge.active is False


def test_bridge_warmup_toggle_endpoint():
    calls = []

    def on_warmup(enabled):
        calls.append(enabled)
        return {"ok": True, "enabled": enabled, "warmup": {"enabled": enabled}}

    bridge = DshBridge(0, on_warmup=on_warmup)
    ok, base = bridge.start()
    assert ok
    try:
        result, _ = post_json(base + "/warmup", {"enabled": False})
        assert result["ok"] is True
        assert result["warmup"]["enabled"] is False
        assert calls == [False]
        result, _ = post_json(base + "/warmup", {"enabled": True})
        assert result["enabled"] is True
        assert calls == [False, True]
        with pytest.raises(HTTPError) as info:
            post_json(base + "/warmup", {"enabled": "no"})
        assert info.value.code == 400
    finally:
        bridge.stop()


def test_second_bridge_on_same_port_reports_failure():
    first = DshBridge(0)
    ok, _ = first.start()
    assert ok
    second = DshBridge(first.port)
    try:
        ok2, message = second.start()
        assert ok2 is False
        assert "启动失败" in message
        assert second.active is False
    finally:
        second.stop()
        first.stop()


class _FakeSource:
    def __init__(self, pcm: bytes) -> None:
        self.pcm = pcm
        self.on_block = None

    def start(self):
        for offset in range(0, len(self.pcm), 640):
            self.on_block(self.pcm[offset : offset + 640])
        return True, "fake mic"

    def stop(self):
        return None


class _FakeSpeech:
    def analyze(self, pcm):
        return SimpleNamespace(available=True, has_speech=True, speech_ms=1000)


class _FakeAsr:
    def __init__(self) -> None:
        self.calls = 0

    def transcribe(self, pcm):
        self.calls += 1
        return "小D你好"


class _FakeConversation:
    def __init__(self) -> None:
        self.submitted = []
        self.spoken = []
        self.acks = []
        self.pre_ack_inputs = []
        self.closed = False
        self.announcer = SimpleNamespace(
            announce_reply=lambda text: self.spoken.append(text),
            tts=SimpleNamespace(
                speak_and_wait=lambda text, timeout_s=6.0: (
                    self.acks.append(text) or True
                )
            ),
        )

    def generate_pre_ack(self, content, *, timeout_s=4.0):
        self.pre_ack_inputs.append((content, timeout_s))
        return "好的，我这就处理。"

    def submit_user(self, content):
        self.submitted.append(content)
        return True

    def close(self):
        self.closed = True


def _tone_pcm() -> bytes:
    sr = 16_000
    silence1 = np.zeros(int(0.3 * sr))
    t = np.arange(int(1.2 * sr)) / sr
    tone = np.sin(2 * np.pi * 1000 * t) * 7000
    silence2 = np.zeros(int(0.8 * sr))
    return np.concatenate([silence1, tone, silence2]).astype("<i2").tobytes()


def test_runtime_dsh_mode_sends_input_to_bridge_not_local_model():
    events = ListEventSink()
    conversation = _FakeConversation()
    source = _FakeSource(_tone_pcm())
    runtime = AudioRuntime(
        asr=_FakeAsr(),
        scheduler=ThreadTimerScheduler(),
        events=events,
        conversation=conversation,
        library=None,
        speech_detector=_FakeSpeech(),
        source=source,
        clock=MonotonicClock(),
    )
    source.on_block = runtime._on_block
    try:
        ok, base = runtime.start_dsh_bridge(0)
        assert ok
        status, _ = get_json(base + "/status")
        assert status["ok"] is True
        assert status["listening"] is False  # not listening yet
        ok, _ = runtime.start()
        assert ok
        assert conversation.submitted == []

        def has_pending():
            data, _ = get_json(base + "/pending?since=0")
            return data["lines"]

        assert wait_until(has_pending, timeout=6)
        lines = has_pending()
        assert lines and lines[0]["text"] == "你好"
        assert conversation.submitted == []  # local LLM is bypassed
        assert conversation.acks == ["好的，我这就处理。"]
        assert conversation.pre_ack_inputs == [("你好", 4.0)]

        status, _ = get_json(base + "/status")
        assert status["listening"] is True
        result, _ = post_json(base + "/reply", {"text": "DSH 最终回复"})
        assert result["ok"] is True
        assert conversation.spoken == ["DSH 最终回复"]
        assert any(e.kind == "dsh_forward" for e in events.events)
        assert any(e.kind == "dsh_reply" for e in events.events)
    finally:
        runtime.close()
    assert conversation.closed is True
