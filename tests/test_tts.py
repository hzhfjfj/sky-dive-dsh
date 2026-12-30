from __future__ import annotations

import sys
import time
import types

import pytest

from voice_ring.feedback.tts import (
    MacSayTts,
    ReplyAnnouncer,
    SVSF_ASYNC,
    SVSF_PURGE_BEFORE_SPEAK,
    WindowsSapiTts,
    sanitize_for_tts,
)

from conftest import RecordingTts, wait_until


class _Events:
    def __init__(self) -> None:
        self.events = []

    def emit(self, kind, message="", **data):
        self.events.append((kind, message, data))


def test_sanitize_for_tts_removes_wake_words():
    assert sanitize_for_tts("小D，你好！") == "你好！"
    assert sanitize_for_tts("小D你好，小弟再见") == "你好，再见"
    assert sanitize_for_tts("今天天气不错") == "今天天气不错"
    assert sanitize_for_tts("  ") == ""


def test_sanitize_for_tts_strips_markdown_for_reading():
    assert sanitize_for_tts("## 结论\n- **重点** 看 [文档](https://example.com)") == "结论 重点 看 文档"
    assert sanitize_for_tts("说明 `voice_ring` 的用法") == "说明 voice_ring 的用法"
    assert sanitize_for_tts("```python\nprint(1)\n```\n代码略。") == "代码略。"
    assert sanitize_for_tts("| 列一 | 列二 |") == "列一 列二"


def test_reply_announcer_speaks_model_reply_without_wake():
    events = _Events()
    tts = RecordingTts()
    announcer = ReplyAnnouncer(tts, events)
    speech = announcer.announce_reply("小D，今天天气不错。")
    assert "小D" not in speech
    assert speech == "今天天气不错。"
    assert tts.spoken == [speech]
    assert events.events[-1][0] == "tts"
    assert events.events[-1][1] == speech


def test_reply_announcer_failure_does_not_raise():
    events = _Events()
    tts = RecordingTts(fail=True)
    announcer = ReplyAnnouncer(tts, events)
    speech = announcer.announce_reply("你好")
    assert speech == "你好"
    assert any(kind == "log" and "TTS" in message for kind, message, _ in events.events)


def test_reply_announcer_disabled():
    events = _Events()
    tts = RecordingTts()
    announcer = ReplyAnnouncer(tts, events, enabled=False)
    assert announcer.announce_reply("你好") == ""
    assert tts.spoken == []


def test_reply_announcer_can_queue_after_current_audio():
    class QueuedTts:
        def __init__(self):
            self.spoken = []
            self.queued = []

        def speak(self, text):
            self.spoken.append(text)

        def speak_after_current(self, text):
            self.queued.append(text)

    events = _Events()
    tts = QueuedTts()
    announcer = ReplyAnnouncer(tts, events)
    speech = announcer.announce_reply_after_current("检查完成。")
    assert speech == "检查完成。"
    assert tts.queued == ["检查完成。"]
    assert tts.spoken == []


def test_windows_sapi_uses_async_purge_and_latest_pending(monkeypatch):
    calls: list[tuple[str, int]] = []

    class FakeToken:
        def __init__(self, description: str, language: str) -> None:
            self.description = description
            self.language = language

        def GetDescription(self):
            return self.description

        def GetAttribute(self, name):
            return self.language if name == "Language" else ""

    class FakeCollection:
        def __init__(self, tokens):
            self.tokens = tokens
            self.Count = len(tokens)

        def Item(self, index):
            return self.tokens[index]

    class FakeVoice:
        def __init__(self) -> None:
            self.Rate = 0
            self.Voice = None
            self.token = None

        def GetVoices(self):
            return FakeCollection(
                [FakeToken("Microsoft Huihui Desktop - Chinese", "804")]
            )

        def Speak(self, text, flags):
            calls.append((text, flags))

    fake_voice = FakeVoice()
    pythoncom = types.ModuleType("pythoncom")
    pythoncom.CoInitialize = lambda: None
    pythoncom.CoUninitialize = lambda: None
    win32com_client = types.ModuleType("win32com.client")
    win32com_client.Dispatch = lambda progid: fake_voice
    win32com = types.ModuleType("win32com")
    win32com.client = win32com_client

    monkeypatch.setitem(sys.modules, "pythoncom", pythoncom)
    monkeypatch.setitem(sys.modules, "win32com", win32com)
    monkeypatch.setitem(sys.modules, "win32com.client", win32com_client)

    tts = WindowsSapiTts()
    try:
        assert wait_until(lambda: tts.ready)
        tts.speak("第一条回答")
        tts.speak("第二条回答")
        assert wait_until(lambda: any(text == "第二条回答" for text, _ in calls))
    finally:
        tts.close()
    assert SVSF_ASYNC == 1
    assert SVSF_PURGE_BEFORE_SPEAK == 2
    spoken = [pair for pair in calls if pair[0]]
    assert spoken[-1] == ("第二条回答", 3)
    assert all(flags == 3 for _, flags in spoken)
    # close purges any still-audible utterance
    assert calls[-1] == ("", 3)


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS say backend")
def test_macos_say_tts_uses_chinese_voice_and_records_speech(monkeypatch):
    launched: list[list[str]] = []

    class FakeProc:
        def __init__(self) -> None:
            self.returncode = None
            self._polls = 0
            self.stderr = None

        def poll(self):
            self._polls += 1
            if self._polls >= 3:
                self.returncode = 0
            return self.returncode

        def wait(self, timeout=None):
            if self.returncode is None:
                self.returncode = 0
            return self.returncode

        def terminate(self):
            self.returncode = -15

        def kill(self):
            self.returncode = -9

    def fake_run(args, **_kwargs):
        return types.SimpleNamespace(
            returncode=0,
            stdout="Tingting            zh_CN    # 婷婷\nMeijia              zh_TW    # 美佳\n",
            stderr="",
        )

    def fake_popen(args, **_kwargs):
        launched.append(list(args))
        return FakeProc()

    monkeypatch.setattr("voice_ring.feedback.tts.subprocess.run", fake_run)
    monkeypatch.setattr("voice_ring.feedback.tts.subprocess.Popen", fake_popen)
    tts = MacSayTts()
    try:
        assert wait_until(lambda: tts.ready)
        tts.speak("你好")
        assert wait_until(lambda: tts.spoken == ["你好"])
    finally:
        tts.close()
    assert launched
    assert "-v" in launched[0]
    assert launched[0][launched[0].index("-v") + 1] == "Tingting"
    assert launched[0][-1] == "你好"
