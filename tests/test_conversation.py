from __future__ import annotations

import threading
import time

from voice_ring.conversation.client import ChatMessage, ModelError, ModelSettings
from voice_ring.conversation.manager import ConversationManager
from voice_ring.events import ListEventSink

from conftest import RecordingTts, wait_until


class FakeClient:
    def __init__(self, replies=None, *, gate=None, error=None, fail_times=0, on_return=None):
        self.replies = list(replies or [])
        self.gate = gate
        self.error = error
        self.fail_times = fail_times
        self.on_return = on_return
        self.calls: list[list[ChatMessage]] = []

    def chat(self, messages):
        self.calls.append(list(messages))
        if self.gate is not None:
            self.gate.wait(timeout=3)
        if self.error is not None and self.fail_times > 0:
            self.fail_times -= 1
            raise self.error
        reply = self.replies.pop(0) if self.replies else "默认回复"
        if self.on_return is not None:
            self.on_return()
        return reply


def make_manager(client, *, tts=None, settings=None, tts_enabled=True):
    events = ListEventSink()
    tts = tts or RecordingTts()
    settings = settings or ModelSettings(system_prompt="SYS", max_turns=20)
    manager = ConversationManager(
        settings,
        tts,
        events,
        tts_enabled=tts_enabled,
        client_factory=lambda _settings: client,
    )
    return manager, events, tts


def test_context_grows_user_then_assistant_and_requests_are_ordered():
    client = FakeClient(["回答一", "回答二"])
    manager, events, tts = make_manager(client)
    try:
        assert manager.submit_user("问题一")
        assert wait_until(lambda: len(events.of_kind("assistant_message")) == 1)
        assert manager.context_count == 2
        assert manager.submit_user("问题二")
        assert wait_until(lambda: len(events.of_kind("assistant_message")) == 2)
        assert manager.context_count == 4

        first_request = client.calls[0]
        assert [(m.role, m.content) for m in first_request] == [
            ("system", "SYS"),
            ("user", "问题一"),
        ]
        second_request = client.calls[1]
        assert [(m.role, m.content) for m in second_request] == [
            ("system", "SYS"),
            ("user", "问题一"),
            ("assistant", "回答一"),
            ("user", "问题二"),
        ]
        assert manager.context_messages() == [
            ChatMessage("user", "问题一"),
            ChatMessage("assistant", "回答一"),
            ChatMessage("user", "问题二"),
            ChatMessage("assistant", "回答二"),
        ]
        assert tts.spoken == ["回答一", "回答二"]
        assistant_events = events.of_kind("assistant_message")
        assert assistant_events[0].message == "回答一"
        assert assistant_events[1].message == "回答二"
        user_events = events.of_kind("user_message")
        assert [e.data["content"] for e in user_events] == ["问题一", "问题二"]
    finally:
        manager.close()


def test_pre_ack_is_a_short_isolated_model_reply():
    client = FakeClient(["好的，我这就打开 UG。"])
    events = ListEventSink()
    tts = RecordingTts()
    settings = ModelSettings(system_prompt="SYS", max_turns=20)
    manager = ConversationManager(
        settings,
        tts,
        events,
        client_factory=lambda _settings: client,
    )
    try:
        ack = manager.generate_pre_ack("打开 UG", timeout_s=2.0)
        assert ack == "好的，我这就打开 UG。"
        assert manager.context_count == 0
        assert manager.context_messages() == []
        assert events.events == []
        request = client.calls[0]
        assert request[0].role == "system"
        assert "不要只说" in request[0].content
        assert request[1] == ChatMessage("user", "用户指令：打开 UG")
    finally:
        manager.close()


def test_short_final_replies_use_a_semantic_duplicate_check():
    client = FakeClient(["相同", "不同"])
    manager, _events, _tts = make_manager(client)
    try:
        assert manager.reply_repeats_ack(
            "好的，我这就打开 UG。",
            "好的，我马上打开 UG。",
        ) is True
        assert manager.reply_repeats_ack(
            "好的，我这就打开 UG。",
            "已经打开了，请检查。",
        ) is False
        assert len(client.calls) == 2
        assert "去重" in client.calls[0][0].content
        assert "提前回复：好的，我这就打开 UG。" in client.calls[0][1].content
    finally:
        manager.close()


def test_exact_pre_ack_repeat_needs_no_model_call():
    client = FakeClient([])
    manager, _events, _tts = make_manager(client)
    try:
        assert manager.reply_repeats_ack(
            "好的，我这就打开 UG。",
            "我这就打开UG",
        ) is True
        assert client.calls == []
    finally:
        manager.close()


def test_model_requests_are_async_and_serialized():
    gate = threading.Event()
    client = FakeClient(["答一", "答二"], gate=gate)
    manager, events, _tts = make_manager(client)
    try:
        manager.submit_user("问一")
        assert wait_until(lambda: len(client.calls) == 1)
        # Submission returned immediately while the HTTP/client call is blocked.
        manager.submit_user("问二")
        time.sleep(0.1)
        assert len(events.of_kind("assistant_message")) == 0
        assert len(client.calls) == 1
        gate.set()
        assert wait_until(lambda: len(events.of_kind("assistant_message")) == 2)
        assert len(client.calls) == 2
        assert client.calls[1][-1].content == "问二"
        assert client.calls[1][-2].content == "答一"
        assert manager.context_count == 4
    finally:
        manager.close()


def test_model_error_rolls_back_user_message_and_next_turn_recovers():
    client = FakeClient(
        ["恢复回答"], error=ModelError("boom"), fail_times=1
    )
    manager, events, tts = make_manager(client)
    try:
        manager.submit_user("失败的问题")
        assert wait_until(lambda: len(events.of_kind("model_error")) == 1)
        assert manager.context_count == 0
        assert tts.spoken == []
        assert "boom" in events.of_kind("model_error")[0].message
        manager.submit_user("新的问题")
        assert wait_until(lambda: len(events.of_kind("assistant_message")) == 1)
        assert manager.context_messages() == [
            ChatMessage("user", "新的问题"),
            ChatMessage("assistant", "恢复回答"),
        ]
        assert [(m.role, m.content) for m in client.calls[1]] == [
            ("system", "SYS"),
            ("user", "新的问题"),
        ]
        assert tts.spoken == ["恢复回答"]
    finally:
        manager.close()


def test_clear_context_discards_in_flight_reply_and_tts():
    gate = threading.Event()
    finished = threading.Event()
    client = FakeClient(["迟到的回答"], gate=gate, on_return=finished.set)
    manager, events, tts = make_manager(client)
    try:
        manager.submit_user("将被清空")
        assert wait_until(lambda: len(client.calls) == 1)
        manager.clear_context()
        gate.set()
        assert finished.wait(2)
        time.sleep(0.1)
        assert manager.context_count == 0
        assert events.of_kind("assistant_message") == []
        assert tts.spoken == []
    finally:
        manager.close()


def test_update_settings_invalidates_in_flight_request():
    gate = threading.Event()
    finished = threading.Event()
    client = FakeClient(["旧配置回答"], gate=gate, on_return=finished.set)
    manager, events, tts = make_manager(client)
    try:
        manager.submit_user("问题")
        assert wait_until(lambda: len(client.calls) == 1)
        manager.update_settings(ModelSettings(system_prompt="NEW", max_turns=5))
        gate.set()
        assert finished.wait(2)
        time.sleep(0.1)
        assert manager.context_count == 0
        assert events.of_kind("assistant_message") == []
        assert tts.spoken == []
    finally:
        manager.close()


def test_context_limit_keeps_complete_pairs():
    client = FakeClient(["答一", "答二", "答三"])
    manager, events, _tts = make_manager(
        client, settings=ModelSettings(system_prompt="SYS", max_turns=1)
    )
    try:
        for i in range(1, 4):
            manager.submit_user(f"问{i}")
            assert wait_until(
                lambda n=i: len(events.of_kind("assistant_message")) == n
            )
        # max_turns=1: only the latest complete pair is retained, and no old
        # history is sent to the model (the current user + system only).
        assert manager.context_messages() == [
            ChatMessage("user", "问3"),
            ChatMessage("assistant", "答三"),
        ]
        assert all(len(call) == 2 for call in client.calls)
        assert client.calls[-1][-1].content == "问3"
    finally:
        manager.close()


def test_tts_failure_does_not_break_context_or_reply_event():
    tts = RecordingTts(fail=True)
    client = FakeClient(["仍然成功的回答"])
    manager, events, _ = make_manager(client, tts=tts)
    try:
        manager.submit_user("问题")
        assert wait_until(lambda: len(events.of_kind("assistant_message")) == 1)
        assert manager.context_count == 2
        assert tts.spoken == []
        assert any("TTS" in e.message for e in events.of_kind("log"))
    finally:
        manager.close()


def test_model_reply_is_sanitized_only_for_tts_context_keeps_original():
    client = FakeClient(["小D好的，小弟明白了。"])
    manager, _events, tts = make_manager(client)
    try:
        manager.submit_user("问题")
        assert wait_until(lambda: len(tts.spoken) == 1)
        assert tts.spoken == ["好的，明白了。"]
        assert manager.context_messages()[-1].content == "小D好的，小弟明白了。"
    finally:
        manager.close()


def test_tts_toggle_disables_reply_but_context_still_updates():
    client = FakeClient(["回答"])
    manager, events, tts = make_manager(client)
    try:
        manager.set_tts_enabled(False)
        manager.submit_user("问题")
        assert wait_until(lambda: len(events.of_kind("assistant_message")) == 1)
        assert tts.spoken == []
        assert manager.context_count == 2
    finally:
        manager.close()
