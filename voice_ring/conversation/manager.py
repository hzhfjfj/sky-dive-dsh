"""Asynchronous, serialized conversation manager.

One worker processes turns in order. For each turn the user content is
appended to the context, the full context is sent to the model, the assistant
reply is appended, and the reply is handed to TTS. Requests never block the
ASR worker. Context changes are tagged with a generation so clearing context
or switching model settings discards stale in-flight replies.
"""

from __future__ import annotations

import queue
import re
import threading
import time
from dataclasses import replace
from typing import Callable

from ..events import EventBus
from ..feedback.tts import ReplyAnnouncer, TtsEngine, sanitize_for_tts
from .client import (
    ChatMessage,
    ModelClient,
    ModelSettings,
    create_model_client,
)

# Used only for the pre-action acknowledgement spoken before DSH receives the
# voice command. It is deliberately a fresh, context-free request; the task
# itself is still handled by DSH.
PRE_ACK_SYSTEM_PROMPT = (
    "你是语音助手的事前确认生成器。用户刚说出一条语音指令。"
    "请只输出一句简短、口语化的中文确认，说明你理解到的下一步动作，"
    "例如用户说“打开 UG”时输出“好的，我这就打开 UG”。"
    "不要真的执行任务，不要回答问题，不要提问，不要输出解释，"
    "不要使用 Markdown、列表、引号或表情符号，也不要包含“小D”。"
    "不要只说“好的，正在处理”这类笼统套话，要结合用户指令的具体内容。"
    "整句控制在 12 个汉字以内。"
)

SEMANTIC_DUPLICATE_SYSTEM_PROMPT = (
    "你是语音回复去重判定器。比较“提前回复”和“正文”的语义。"
    "如果正文只是在重复提前回复，没有新增有效信息，只输出“相同”。"
    "如果正文提供了新的信息、结果、步骤，或表达了不同的动作或意思，"
    "只输出“不同”。不要解释。"
)


class ConversationManager:
    def __init__(
        self,
        settings: ModelSettings,
        tts: TtsEngine,
        events: EventBus,
        *,
        tts_enabled: bool = True,
        client_factory: Callable[[ModelSettings], ModelClient] = create_model_client,
    ) -> None:
        self._settings = settings
        self._tts_enabled = bool(tts_enabled)
        self._events = events
        self._client_factory = client_factory
        self._client: ModelClient | None = None
        self._client_provider = ""
        self._messages: list[ChatMessage] = []
        self._generation = 0
        self._closed = False
        self._lock = threading.RLock()
        self.announcer = ReplyAnnouncer(tts, events, enabled=tts_enabled)
        self._queue: queue.Queue[object] = queue.Queue()
        self._thread = threading.Thread(
            target=self._run, name="voice-ring-model", daemon=True
        )
        self._thread.start()

    # ---------------------------------------------------------------- properties
    @property
    def settings(self) -> ModelSettings:
        with self._lock:
            return self._settings

    @property
    def context_count(self) -> int:
        with self._lock:
            return len(self._messages)

    def context_messages(self) -> list[ChatMessage]:
        with self._lock:
            return list(self._messages)

    def generate_pre_ack(self, content: str, *, timeout_s: float = 4.0) -> str:
        """Generate a short, command-specific acknowledgement before DSH runs.

        This is an isolated one-shot model request. It uses a snapshot of the
        configured model settings, never touches the stored conversation
        context, and is bounded by a shorter timeout than normal chat. The
        caller falls back to a short phrase if the request fails or is empty.
        """
        value = (content or "").strip()
        if not value:
            return ""
        with self._lock:
            if self._closed:
                return ""
            settings = self._settings
        ack_settings = replace(
            settings,
            timeout_s=max(0.5, float(timeout_s)),
            max_tokens=48,
            temperature=0.3,
        )
        client = self._client_factory(ack_settings)
        reply = client.chat(
            [
                ChatMessage("system", PRE_ACK_SYSTEM_PROMPT),
                ChatMessage("user", f"用户指令：{value}"),
            ]
        )
        text = sanitize_for_tts(reply or "").strip()
        text = text.strip(" \t\r\n\"“”'`")
        if not text:
            return ""
        first_sentence = re.split(r"(?<=[。！？!?])", text, maxsplit=1)[0].strip()
        if first_sentence:
            text = first_sentence
        if len(text) > 20:
            text = text[:20].rstrip("，,、：:；; ") + "。"
        return text

    def reply_repeats_ack(
        self, ack: str, reply: str, *, timeout_s: float = 2.5
    ) -> bool:
        """Return whether the final reply only repeats the pre-action ack.

        Only short replies are judged by the model: a long final answer is
        treated as new information and left for the normal TTS path. The call
        is context-free and bounded by a short timeout so it cannot hold up the
        final reply indefinitely.
        """
        ack_text = sanitize_for_tts(ack or "").strip()
        reply_text = sanitize_for_tts(reply or "").strip()
        if not ack_text or not reply_text:
            return False

        def normalized(text: str) -> str:
            cleaned = re.sub(r"[\W_]+", "", text, flags=re.UNICODE).lower()
            return re.sub(r"^(好的|收到|明白|知道了)", "", cleaned)

        if normalized(ack_text) == normalized(reply_text):
            return True
        if len(ack_text) > 60 or len(reply_text) > 120:
            return False
        with self._lock:
            if self._closed:
                return False
            settings = self._settings
        judge_settings = replace(
            settings,
            timeout_s=max(0.5, min(float(timeout_s), float(settings.timeout_s or timeout_s))),
            max_tokens=8,
            temperature=0.0,
        )
        try:
            client = self._client_factory(judge_settings)
            answer = client.chat(
                [
                    ChatMessage("system", SEMANTIC_DUPLICATE_SYSTEM_PROMPT),
                    ChatMessage(
                        "user",
                        f"提前回复：{ack_text}\n正文：{reply_text}",
                    ),
                ]
            )
        except Exception:  # noqa: BLE001 - a failed check must not lose the reply
            return False
        normalized_answer = re.sub(r"\s+", "", answer or "")
        if "不同" in normalized_answer or "不一样" in normalized_answer:
            return False
        return "相同" in normalized_answer or "一样" in normalized_answer

    # ---------------------------------------------------------------- public API
    def submit_user(self, content: str) -> bool:
        text = (content or "").strip()
        if not text:
            return False
        with self._lock:
            if self._closed:
                return False
            generation = self._generation
        self._queue.put((text, generation))
        return True

    def clear_context(self) -> None:
        with self._lock:
            self._generation += 1
            self._messages.clear()
            count = 0
        self._events.emit("context_cleared", "对话上下文已清空")
        self._events.emit("context", f"上下文 0 条", count=count)

    def update_settings(self, settings: ModelSettings) -> None:
        with self._lock:
            self._settings = settings
            self._client = None
            self._client_provider = ""
            self._generation += 1
            self._trim_locked()
            count = len(self._messages)
        self._events.emit("model_settings", "模型设置已更新", model=settings.model, provider=settings.provider)
        self._events.emit("context", f"上下文 {count} 条", count=count)

    def set_tts_enabled(self, enabled: bool) -> None:
        self._tts_enabled = bool(enabled)
        self.announcer.set_enabled(self._tts_enabled)

    def update_tts_settings(self, settings) -> None:
        """Switch neural/SAPI engine or voice on the live TTS object."""
        tts = getattr(self.announcer, "tts", None)
        updater = getattr(tts, "update_settings", None)
        if callable(updater):
            updater(settings)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._generation += 1
        self._queue.put(None)
        if self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self.announcer.close()

    # ---------------------------------------------------------------- worker
    def _run(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                return
            content, generation = item  # type: ignore[misc]
            try:
                self._process(content, generation)
            except Exception as exc:  # noqa: BLE001 - worker must survive
                self._events.emit("model_error", f"对话处理异常：{exc}")

    def _ensure_client_locked(self) -> ModelClient:
        settings = self._settings
        if self._client is None or self._client_provider != settings.provider:
            self._client = self._client_factory(settings)
            self._client_provider = settings.provider
        return self._client

    def _trim_locked(self) -> None:
        limit = max(1, int(self._settings.max_turns)) * 2
        while len(self._messages) > limit:
            self._messages.pop(0)
        # Keep history aligned to a user turn after trimming.
        while self._messages and self._messages[0].role != "user":
            self._messages.pop(0)

    def _build_messages_locked(self) -> list[ChatMessage]:
        """Build the request context without mutating stored history.

        The current user message is the final stored message. Older history is
        trimmed to complete pairs, leaving room for the current user and its
        reply within max_turns. On a failed request this lets us roll back the
        current user message while preserving all prior history.
        """
        limit = max(1, int(self._settings.max_turns)) * 2
        messages: list[ChatMessage] = []
        system_prompt = self._settings.system_prompt.strip()
        if system_prompt:
            messages.append(ChatMessage("system", system_prompt))
        if not self._messages:
            return messages
        history = list(self._messages[:-1])
        current = self._messages[-1]
        if limit - 2 < len(history):
            history = history[-(limit - 2) :] if limit - 2 > 0 else []
        while history and history[0].role != "user":
            history.pop(0)
        messages.extend(history)
        messages.append(current)
        return messages

    def _rollback_last_user_locked(self, content: str) -> None:
        if (
            self._messages
            and self._messages[-1].role == "user"
            and self._messages[-1].content == content
        ):
            self._messages.pop()

    def _process(self, content: str, generation: int) -> None:
        with self._lock:
            if generation != self._generation or self._closed:
                return
            try:
                client = self._ensure_client_locked()
            except Exception as exc:  # noqa: BLE001
                self._events.emit("model_error", f"模型客户端创建失败：{exc}", content=content)
                return
            self._messages.append(ChatMessage("user", content))
            messages = self._build_messages_locked()
            count = len(self._messages)

        self._events.emit(
            "user_message",
            content=content,
            context_count=count,
        )
        self._events.emit(
            "model_pending",
            "已发送到模型，等待回复…",
            content=content,
        )
        self._events.emit("context", f"上下文 {count} 条", count=count)

        started = time.monotonic()
        try:
            reply = client.chat(messages)
        except Exception as exc:  # noqa: BLE001 - display error, rollback turn
            with self._lock:
                if generation == self._generation:
                    self._rollback_last_user_locked(content)
                    count = len(self._messages)
                else:
                    count = len(self._messages)
            self._events.emit(
                "model_error",
                f"模型请求失败：{exc}",
                content=content,
                context_count=count,
            )
            self._events.emit("context", f"上下文 {count} 条", count=count)
            return

        reply = (reply or "").strip()
        if not reply:
            with self._lock:
                if generation == self._generation:
                    self._rollback_last_user_locked(content)
                    count = len(self._messages)
                else:
                    count = len(self._messages)
            self._events.emit(
                "model_error",
                "模型返回了空内容",
                content=content,
                context_count=count,
            )
            self._events.emit("context", f"上下文 {count} 条", count=count)
            return

        with self._lock:
            if generation != self._generation or self._closed:
                # Context was cleared or settings changed while the request was
                # in flight: discard the stale reply and do not speak it.
                self._rollback_last_user_locked(content)
                count = len(self._messages)
                stale = True
            else:
                self._messages.append(ChatMessage("assistant", reply))
                self._trim_locked()
                count = len(self._messages)
                stale = False
        if stale:
            self._events.emit("context", f"上下文 {count} 条", count=count)
            return

        duration_ms = (time.monotonic() - started) * 1000.0
        self._events.emit(
            "assistant_message",
            reply,
            content=content,
            context_count=count,
            duration_ms=duration_ms,
        )
        self._events.emit("context", f"上下文 {count} 条", count=count)
        try:
            self.announcer.announce_reply(reply)
        except Exception as exc:  # noqa: BLE001 - feedback failure must not break dialogue
            self._events.emit("log", f"TTS 播报提交异常：{exc}")
