from __future__ import annotations

import threading
import time
from collections import deque
from types import SimpleNamespace

import numpy as np

from voice_ring.audio.runtime import AudioRuntime
from voice_ring.cerebellum_warmup import WarmupService, warmup_enabled
from vision_eye.cerebellum import (
    clean_warmup,
    generate_warmup,
    generate_warmup_reply,
)
from voice_ring.feedback.tts import EdgeNeuralTts, TtsRouter, TtsSettings

from conftest import wait_until


class FakeSapi:
    def __init__(self, on_status=None, *, enabled=True, **kwargs):
        self.enabled = bool(enabled)
        self.spoken = []
        self.last_error = ""

    def speak(self, text):
        if self.enabled and text:
            self.spoken.append(text)

    def set_enabled(self, enabled):
        self.enabled = bool(enabled)

    def purge(self):
        pass

    def close(self):
        pass


class FakeWarmupTts:
    active_provider = "edge"

    def __init__(self):
        self.spoken = []
        self.appended = []
        self.stops = 0
        self.priority = False
        self.busy = False
        self.accept = True
        self.warmup_generation = 1

    def priority_busy(self):
        return self.priority

    def warmup_busy(self):
        return self.busy

    def speak_warmup(self, text):
        if not self.accept or self.priority:
            return False
        self.spoken.append(text)
        return True

    def stop_warmup(self):
        self.stops += 1
        self.busy = False

    def warmup_pending(self):
        return ""

    def append_warmup(self, text, generation=None):
        if self.priority or generation != self.warmup_generation:
            return False
        self.appended.append(text)
        return True


class FakeLocal:
    def __init__(
        self,
        reply="你平时用AI工作，最先想自动处理的是哪一步？",
        reply_text="对，很多重复工作可以交给AI，能省下不少时间。",
    ):
        self.reply = reply
        self.reply_text = reply_text
        self.summaries = []
        self.reply_calls = []
        self.previous = None
        self.after_generate = None

    def generate_warmup(self, conversation, previous=None):
        self.summaries.append(conversation)
        self.previous = previous
        if self.after_generate is not None:
            self.after_generate()
        return self.reply

    def generate_warmup_reply(self, conversation):
        self.reply_calls.append(conversation)
        return self.reply_text


class FakeRuntime:
    def __init__(self, tts=None, silence=6.0):
        self.running = True
        self._silence = silence
        self._active = False
        self._user_command = False
        self.local_cerebellum = object()
        self.tts = tts or FakeWarmupTts()
        self.dialogue = [
            ("user", "怎么用AI工作"),
            ("assistant", "可以先用语音控制电脑，再做自动化。"),
        ]
        self.dialogue_version = 1
        self._awaiting_answer = False
        self._awaiting_dsh = False
        self._qa_active = False
        self.questions = []
        self.replies = []
        self.conversation = SimpleNamespace(
            announcer=SimpleNamespace(enabled=True, tts=self.tts)
        )

    def voice_active(self):
        return self._active

    def voice_silence_seconds(self):
        return 0.0 if self._active else self._silence

    def user_command_recent(self, seconds=1.5):
        return self._user_command

    def awaiting_dsh_reply(self):
        return self._awaiting_dsh

    def dialogue_snapshot(self, limit=6):
        return list(self.dialogue)[-limit:], self.dialogue_version

    def awaiting_warmup_answer(self):
        return self._awaiting_answer

    def warmup_qa_active(self):
        return self._qa_active

    def end_warmup_qa(self):
        self._qa_active = False
        self._awaiting_answer = False

    def note_warmup_question(self, question):
        self.questions.append(question)
        self._awaiting_answer = True
        self._qa_active = True
        self.dialogue.append(("assistant", question))
        self.dialogue_version += 1

    def note_warmup_reply(self, reply):
        self.replies.append(reply)
        self._awaiting_answer = False
        self._qa_active = True
        self.dialogue.append(("assistant", reply))
        self.dialogue_version += 1


def _service(monkeypatch, *, silence=6.0, tts=None, local=None):
    monkeypatch.setattr(
        "voice_ring.cerebellum_warmup.local_cerebellum_ready",
        lambda: True,
    )
    runtime = FakeRuntime(tts=tts, silence=silence)
    service = WarmupService(
        runtime,
        local or FakeLocal(),
        silence_seconds=5.0,
        cooldown_seconds=0.0,
    )
    return service, runtime


def test_warmup_default_disabled(monkeypatch):
    monkeypatch.delenv("VOICE_RING_WARMUP_ENABLED", raising=False)
    assert warmup_enabled() is False
    monkeypatch.setenv("VOICE_RING_WARMUP_ENABLED", "1")
    assert warmup_enabled() is True


def test_generate_warmup_uses_conversation_and_audience_value():
    class Client:
        def __init__(self):
            self.prompt = ""
            self.kwargs = {}

        def generate_text(self, prompt, **kwargs):
            self.prompt = prompt
            self.kwargs = kwargs
            return SimpleNamespace(
                text="暖场：今天聊的是怎么用AI让电脑执行语音指令，你最想先学哪一步？"
            )

    client = Client()
    result = generate_warmup(
        client,
        [
            ("user", "小D 怎么用AI工作"),
            ("assistant", "可以先用语音控制电脑，再做自动化。"),
        ],
    )
    assert "主播：" in client.prompt
    assert "助手：" in client.prompt
    assert "怎么用AI工作" in client.prompt
    assert "主播：怎么用AI工作" in client.prompt
    assert "小D 怎么用AI工作" not in client.prompt
    assert "日常" in client.kwargs["system"]
    assert "像朋友" in client.kwargs["system"]
    assert "现场直播怎么用AI工作" in client.kwargs["system"]
    assert "余额" in client.kwargs["system"]
    assert "观众留在直播间能得到什么" in client.kwargs["system"]
    assert "只输出一个问句" in client.kwargs["system"]
    assert "不要自问自答" in client.kwargs["system"]
    assert client.kwargs["temperature"] >= 0.55
    assert result.text == "今天聊的是怎么用AI让电脑执行语音指令，你最想先学哪一步？"
    assert clean_warmup("  **暖场：**  好呀  ") == "好呀"


def test_warmup_triggers_after_five_seconds_of_silence(monkeypatch):
    tts = FakeWarmupTts()
    local = FakeLocal()
    service, runtime = _service(monkeypatch, silence=6.0, tts=tts, local=local)
    service._tick()
    assert tts.spoken == ["你平时用AI工作，最先想自动处理的是哪一步？"]
    assert len(local.summaries) == 1
    assert runtime.questions == ["你平时用AI工作，最先想自动处理的是哪一步？"]


def test_warmup_does_not_trigger_before_silence_threshold(monkeypatch):
    tts = FakeWarmupTts()
    service, _ = _service(monkeypatch, silence=4.9, tts=tts)
    service._tick()
    assert tts.spoken == []


def test_warmup_waits_for_priority_audio(monkeypatch):
    tts = FakeWarmupTts()
    tts.priority = True
    service, _ = _service(monkeypatch, tts=tts)
    service._tick()
    assert tts.spoken == []


def test_user_command_stops_warmup(monkeypatch):
    tts = FakeWarmupTts()
    tts.busy = True
    service, runtime = _service(monkeypatch, tts=tts)
    runtime._user_command = True
    service._tick()
    assert tts.stops == 1
    assert tts.spoken == []


def test_ambient_voice_activity_does_not_interrupt_warmup(monkeypatch):
    tts = FakeWarmupTts()
    tts.busy = True
    service, runtime = _service(monkeypatch, tts=tts)
    runtime._active = True
    service._tick()
    assert tts.stops == 0


def test_warmup_discards_text_if_user_command_arrives_while_generating(monkeypatch):
    tts = FakeWarmupTts()
    local = FakeLocal()
    service, runtime = _service(monkeypatch, tts=tts, local=local)
    local.after_generate = lambda: setattr(runtime, "_user_command", True)
    service._tick()
    assert local.summaries
    assert tts.spoken == []


def test_warmup_asks_one_question_and_waits_for_host_answer(monkeypatch):
    tts = FakeWarmupTts()
    service, runtime = _service(monkeypatch, tts=tts)
    service._tick()
    assert len(tts.spoken) == 1
    assert runtime._awaiting_answer is True
    service._tick()
    assert len(tts.spoken) == 1


def test_warmup_does_not_trigger_without_dialogue(monkeypatch):
    tts = FakeWarmupTts()
    service, runtime = _service(monkeypatch, tts=tts)
    runtime.dialogue = []
    service._tick()
    assert tts.spoken == []


def test_warmup_does_not_ask_next_question_while_dsh_is_answering(monkeypatch):
    tts = FakeWarmupTts()
    service, runtime = _service(monkeypatch, tts=tts)
    runtime._awaiting_dsh = True
    service._tick()
    assert tts.spoken == []


def test_warmup_uses_planned_text_without_regenerating(monkeypatch):
    tts = FakeWarmupTts()
    local = FakeLocal()
    service, runtime = _service(monkeypatch, silence=1.0, tts=tts, local=local)
    service._tick()
    assert len(local.summaries) == 1
    planned = service._planned_text
    assert planned
    runtime._silence = 6.0
    service._tick()
    assert tts.spoken == [planned]
    assert len(local.summaries) == 1


def test_edge_tts_append_starts_prefetch_while_current_line_plays():
    play_started = threading.Event()
    release = threading.Event()
    second_fetch = threading.Event()

    def fetch(text, voice, rate, cancelled):
        if text == "第二段":
            second_fetch.set()
        return np.array([1.0], dtype=np.float32), 16000

    def play(audio, sample_rate, cancelled):
        if not play_started.is_set():
            play_started.set()
            release.wait(3.0)

    tts = EdgeNeuralTts(
        TtsSettings(),
        fetch_audio=fetch,
        play_audio=play,
    )
    try:
        tts.speak_sequence(["第一段"])
        assert play_started.wait(2.0)
        assert tts.append_sequence(["第二段"]) is True
        assert second_fetch.wait(2.0)
        release.set()
        assert wait_until(
            lambda: tts.spoken == ["第一段", "第二段"], timeout=4.0
        )
    finally:
        release.set()
        tts.close()


def test_edge_tts_append_rejects_stale_generation():
    tts = EdgeNeuralTts(
        TtsSettings(),
        fetch_audio=lambda text, voice, rate, cancelled: (
            np.array([1.0], dtype=np.float32),
            16000,
        ),
        play_audio=lambda audio, sample_rate, cancelled: None,
    )
    try:
        generation = tts.generation
        tts.interrupt()
        assert tts.append_sequence(["过期内容"], generation=generation) is False
    finally:
        tts.close()


def _answer_runtime(service):
    runtime = AudioRuntime.__new__(AudioRuntime)
    runtime._state_lock = threading.RLock()
    runtime._dialogue_lock = threading.RLock()
    runtime._dialogue = deque(maxlen=24)
    runtime._dialogue_version = 0
    runtime._warmup_question = ""
    runtime._awaiting_warmup_answer = False
    runtime._warmup_answer_deadline = 0.0
    runtime._awaiting_dsh_reply = False
    runtime._dsh_reply_deadline = 0.0
    runtime._warmup_qa_active = False
    runtime._warmup_qa_deadline = 0.0
    runtime._last_user_command_at = None
    runtime.asr = object()
    runtime.events = SimpleNamespace(emit=lambda *args, **kwargs: None)
    runtime.conversation = SimpleNamespace()
    runtime.warmup_service = service
    return runtime


class FakeSubmitService:
    def __init__(self):
        self.submitted = []

    def submit_host_speech(self, text):
        self.submitted.append(text)


def test_live_answer_without_wake_is_recorded_for_local_qna(monkeypatch):
    service = FakeSubmitService()
    runtime = _answer_runtime(service)
    runtime.note_warmup_question("你平时用AI工作，最先想自动化哪一步？")
    assert runtime.dialogue_snapshot()[0][-1][0] == "assistant"
    assert runtime.awaiting_warmup_answer() is True
    assert runtime.warmup_qa_active() is True
    monkeypatch.setattr(
        "voice_ring.audio.runtime.recognize_pcm",
        lambda asr, pcm: "我想先自动整理订单",
    )
    assert runtime._handle_warmup_answer(b"pcm", True) is True
    assert service.submitted == ["我想先自动整理订单"]
    assert runtime.awaiting_warmup_answer() is False
    assert runtime.awaiting_dsh_reply() is False
    assert runtime.dialogue_snapshot()[0][-1] == (
        "user",
        "我想先自动整理订单",
    )


def test_wake_word_during_qna_returns_to_normal_dsh_commands(monkeypatch):
    service = FakeSubmitService()
    runtime = _answer_runtime(service)
    runtime.note_warmup_question("你平时用AI工作，最先想自动化哪一步？")
    monkeypatch.setattr(
        "voice_ring.audio.runtime.recognize_pcm",
        lambda asr, pcm: "小D 打开UG",
    )
    assert runtime._handle_warmup_answer(b"pcm", True) is False
    assert runtime.warmup_qa_active() is False
    assert service.submitted == []


def test_local_qna_records_host_line_and_generates_reply(monkeypatch):
    tts = FakeWarmupTts()
    local = FakeLocal()
    service, runtime = _service(monkeypatch, tts=tts, local=local)
    runtime._qa_active = True
    runtime.dialogue.append(("user", "那肯定啦"))
    runtime.dialogue_version += 1
    service.submit_host_speech("那肯定啦")
    service._tick()
    assert len(local.reply_calls) == 1
    assert tts.spoken == [local.reply_text]
    assert runtime.replies == [local.reply_text]


def test_qna_speech_stops_assistant_tts_immediately():
    class StoppableTts:
        def __init__(self):
            self.stops = 0

        def stop_all(self):
            self.stops += 1

    tts = StoppableTts()
    runtime = AudioRuntime.__new__(AudioRuntime)
    runtime._state_lock = threading.RLock()
    runtime._listening = True
    runtime._warmup_qa_active = True
    runtime._warmup_qa_deadline = time.monotonic() + 60.0
    runtime._voice_active = False
    runtime._last_voice_at = None
    runtime.events = SimpleNamespace(emit=lambda *args, **kwargs: None)
    runtime.conversation = SimpleNamespace(
        announcer=SimpleNamespace(tts=tts)
    )
    runtime._on_speech_start()
    assert tts.stops == 1
    assert runtime.voice_active() is True


def test_warmup_switch_disables_and_enables(monkeypatch):
    tts = FakeWarmupTts()
    service, runtime = _service(monkeypatch, tts=tts)
    runtime._qa_active = True
    assert service.enabled is True
    service.set_enabled(False)
    assert service.enabled is False
    assert runtime._qa_active is False
    assert tts.stops == 1
    service._tick()
    assert tts.spoken == []
    service.set_enabled(True)
    assert service.enabled is True
    service._tick()
    assert len(tts.spoken) == 1


def test_runtime_warmup_switch_persists_flag(tmp_path):
    class Service:
        enabled = True

        def set_enabled(self, value):
            self.enabled = bool(value)
            return self.enabled

        def status(self):
            return {"enabled": self.enabled, "running": True}

    runtime = AudioRuntime.__new__(AudioRuntime)
    runtime.warmup_service = Service()
    runtime.warmup_flag_path = tmp_path / "warmup.state"
    runtime.events = SimpleNamespace(emit=lambda *args, **kwargs: None)
    off = runtime.set_warmup_enabled(False)
    assert off["ok"] is True and off["enabled"] is False
    assert runtime.warmup_flag_path.read_text(encoding="utf-8").strip() == "off"
    on = runtime.set_warmup_enabled(True)
    assert on["ok"] is True and on["enabled"] is True
    assert runtime.warmup_flag_path.read_text(encoding="utf-8").strip() == "on"


def test_generate_warmup_reply_answers_host_line():
    class Client:
        def __init__(self):
            self.prompt = ""
            self.kwargs = {}

        def generate_text(self, prompt, **kwargs):
            self.prompt = prompt
            self.kwargs = kwargs
            return SimpleNamespace(
                text="对，很多重复工作可以交给AI，能省下时间做更要紧的事。"
            )

    client = Client()
    result = generate_warmup_reply(
        client,
        [
            ("assistant", "你觉得这些技巧能帮上忙吗？"),
            ("user", "那肯定啦"),
        ],
    )
    assert "那肯定啦" in client.prompt
    assert "不要自问自答" in client.kwargs["system"]
    assert "不要再向主播提问" in client.kwargs["system"]
    assert "观众听懂和自己能得到什么" in client.kwargs["system"]
    assert result.text == "对，很多重复工作可以交给AI，能省下时间做更要紧的事。"


def test_tts_router_priority_busy_blocks_warmup():
    started = threading.Event()
    release = threading.Event()

    def fetch(text, voice, rate, cancelled):
        started.set()
        release.wait(2.0)
        return np.zeros(800, dtype=np.float32), 16000

    def play(audio, sample_rate, cancelled):
        return None

    router = TtsRouter(
        TtsSettings(),
        edge_fetch_audio=fetch,
        edge_play_audio=play,
        sapi_factory=FakeSapi,
    )
    try:
        assert not router.priority_busy()
        router.speak("正在播报正文")
        assert started.wait(2.0)
        assert router.priority_busy()
        assert router.speak_warmup("暖场播报") is False
        release.set()
        assert wait_until(lambda: not router.priority_busy(), timeout=3.0)
        assert router.speak_warmup("暖场播报") is True
        assert router.warmup_busy() or wait_until(router.warmup_busy, timeout=2.0)
    finally:
        release.set()
        router.close()
