"""Dialogue-driven live-room warm-up for cold stretches.

The runtime records the latest user/assistant conversation (with wake words
removed).  Whenever a new assistant reply completes a turn, this service
pre-plans the next warm-up line.  After five seconds without detected user
speech, it plays that line through a lowest-priority TTS channel, and keeps
preparing the following paragraphs while the current line is still playing.
Higher-priority speech or a new wake-word command cancels the warm-up.
"""

from __future__ import annotations

import os
import queue
import threading
import time
from collections import deque

from .cerebellum_local import local_cerebellum_ready

_TRUTHY = {"1", "true", "yes", "on"}


def warmup_enabled() -> bool:
    """Warm-up defaults to off; it is enabled explicitly in the UI or env."""
    raw = (os.environ.get("VOICE_RING_WARMUP_ENABLED") or "0").strip().lower()
    return raw in _TRUTHY


class WarmupService:
    """Trigger and manage the lowest-priority dialogue-based warm-up channel."""

    def __init__(
        self,
        runtime,
        local_cerebellum=None,
        *,
        events=None,
        silence_seconds: float = 5.0,
        cooldown_seconds: float = 0.0,
        poll_seconds: float = 0.15,
    ) -> None:
        self.runtime = runtime
        self._local = local_cerebellum or getattr(runtime, "local_cerebellum", None)
        self._events = events
        self._silence_s = max(0.5, float(silence_seconds))
        self._cooldown_s = max(0.0, float(cooldown_seconds))
        self._poll_s = max(0.05, float(poll_seconds))
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._closed = False
        self._enabled = True
        self._generating = False
        self._was_busy = False
        self._cooldown_until = 0.0
        self._last_text = ""
        self._last_at = 0.0
        self._last_error = ""
        self._warmup_generation: int | None = None
        self._recent_texts: deque[str] = deque(maxlen=4)
        self._planned_text = ""
        self._planned_version = -1
        self._host_queue: queue.Queue[tuple[int, str]] = queue.Queue()
        self._host_lock = threading.Lock()
        self._host_seq = 0
        self._last_host_text = ""
        self._last_reply_text = ""

    @property
    def enabled(self) -> bool:
        return self._enabled

    def set_enabled(self, enabled: bool) -> bool:
        """Turn the warm-up service on/off without restarting the plugin."""
        value = bool(enabled)
        self._enabled = value
        if not value:
            self._drop_host_queue()
            self._planned_text = ""
            self._planned_version = -1
            self._cooldown_until = 0.0
            tts = None
            try:
                tts = self._tts()
            except Exception:  # noqa: BLE001
                pass
            if tts is not None:
                stopper = getattr(tts, "stop_warmup", None)
                if callable(stopper):
                    try:
                        stopper()
                    except Exception:  # noqa: BLE001
                        pass
            end = getattr(self.runtime, "end_warmup_qa", None)
            if callable(end):
                try:
                    end()
                except Exception:  # noqa: BLE001
                    pass
            self._emit("暖场已关闭")
        else:
            self._last_error = ""
            self._planned_version = -1
            self._was_busy = False
            self._cooldown_until = 0.0
            self._emit("暖场已开启")
        return self._enabled

    def start(self) -> None:
        if self._closed:
            return
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run,
            name="voice-ring-warmup-service",
            daemon=True,
        )
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self._tick()
            except Exception as exc:  # noqa: BLE001 - warm-up must not kill the service
                self._last_error = str(exc)
            self._stop.wait(self._poll_s)

    def _tts(self):
        announcer = getattr(self.runtime.conversation, "announcer", None)
        if announcer is None or getattr(announcer, "enabled", True) is False:
            return None
        return getattr(announcer, "tts", None)

    def _emit(self, message: str, **data) -> None:
        if self._events is not None:
            self._events.emit("warmup", message, **data)

    def _awaiting_answer(self) -> bool:
        fn = getattr(self.runtime, "awaiting_warmup_answer", None)
        if not callable(fn):
            return False
        try:
            return bool(fn())
        except Exception:  # noqa: BLE001
            return False

    def _awaiting_dsh_reply(self) -> bool:
        fn = getattr(self.runtime, "awaiting_dsh_reply", None)
        if not callable(fn):
            return False
        try:
            return bool(fn())
        except Exception:  # noqa: BLE001
            return False

    def _user_command_recent(self) -> bool:
        fn = getattr(self.runtime, "user_command_recent", None)
        if not callable(fn):
            return False
        try:
            return bool(fn(1.5))
        except TypeError:
            return bool(fn())

    def submit_host_speech(self, text: str) -> None:
        """Queue the host's live line for local recording/reply planning."""
        value = (text or "").strip()
        if not value:
            return
        with self._host_lock:
            self._host_seq += 1
            seq = self._host_seq
            self._last_host_text = value[:500]
        self._host_queue.put((seq, value))

    def _drop_host_queue(self) -> None:
        while True:
            try:
                self._host_queue.get_nowait()
            except queue.Empty:
                return

    def _latest_host_speech(self) -> tuple[int, str] | None:
        latest = None
        while True:
            try:
                latest = self._host_queue.get_nowait()
            except queue.Empty:
                return latest

    def _generate_reply(self, history) -> str:
        if self._local is None or not local_cerebellum_ready() or not history:
            return ""
        self._generating = True
        try:
            return str(self._local.generate_warmup_reply(history) or "").strip()
        except Exception as exc:  # noqa: BLE001
            self._last_error = str(exc)
            return ""
        finally:
            self._generating = False

    def _handle_host_speech(self, tts) -> bool:
        if not self._enabled:
            self._drop_host_queue()
            return True
        item = self._latest_host_speech()
        if item is None:
            return False
        seq, host_text = item
        qa = getattr(self.runtime, "warmup_qa_active", None)
        if callable(qa) and not qa():
            return True
        if self._user_command_recent():
            return True
        history, _ = self._dialogue_snapshot()
        reply = self._generate_reply(history)
        if not reply:
            return True
        with self._host_lock:
            latest_seq = self._host_seq
        if latest_seq != seq:
            # The host said something newer while the local model was planning.
            return True
        if not self._enabled:
            return True
        if callable(qa) and not qa():
            return True
        if self._user_command_recent():
            return True
        if self.runtime.voice_active():
            return True
        if bool(getattr(tts, "priority_busy", lambda: False)()):
            return True
        speaker = getattr(tts, "speak_warmup", None)
        if not callable(speaker):
            return True
        try:
            accepted = bool(speaker(reply))
        except Exception as exc:  # noqa: BLE001
            self._last_error = str(exc)
            accepted = False
        if not accepted:
            self._last_error = "暖场接话未能进入播报队列"
            return True
        self._remember_warmup(reply, question=False)
        self._last_reply_text = reply
        note = getattr(self.runtime, "note_warmup_reply", None)
        if callable(note):
            try:
                note(reply)
            except Exception as exc:  # noqa: BLE001
                self._last_error = str(exc)
        self._emit(
            "暖场接话：" + reply,
            text=reply,
            host_text=host_text,
        )
        return True

    def _dialogue_snapshot(self, limit: int = 6):
        fn = getattr(self.runtime, "dialogue_snapshot", None)
        if not callable(fn):
            return [], 0
        try:
            return fn(limit)
        except TypeError:
            return fn()

    def _generate_text(self, history, previous=None) -> str:
        if self._local is None or not local_cerebellum_ready():
            return ""
        self._generating = True
        try:
            text = self._local.generate_warmup(
                history, previous=list(previous or [])
            )
            return str(text or "").strip()
        except Exception as exc:  # noqa: BLE001
            self._last_error = str(exc)
            return ""
        finally:
            self._generating = False

    def _plan_warmup(self, history, version: int) -> None:
        """Prepare the next line after a completed conversation turn."""
        if self._generating or not history:
            return
        if self._local is None or not local_cerebellum_ready():
            return
        text = self._generate_text(history, previous=self._recent_texts)
        self._planned_version = version
        self._planned_text = text
        if text:
            self._emit("暖场规划已更新", text=text)

    def _remember_warmup(self, text: str, *, question: bool = True) -> None:
        if question:
            self._recent_texts.append(text)
        self._last_text = text
        self._last_at = time.time()
        self._last_error = ""

    def _tick(self) -> None:
        if not self._enabled:
            return
        if not getattr(self.runtime, "running", False):
            return
        tts = self._tts()
        if tts is None:
            return
        if getattr(tts, "active_provider", "") == "sapi":
            return
        if self._user_command_recent():
            self._drop_host_queue()
            if hasattr(tts, "warmup_busy") and tts.warmup_busy():
                tts.stop_warmup()
            self._warmup_generation = None
            return
        if not self._host_queue.empty():
            self._handle_host_speech(tts)
            return

        history, version = self._dialogue_snapshot()
        awaiting = self._awaiting_answer()
        awaiting_dsh = self._awaiting_dsh_reply()
        # Plan the next question as soon as the local reply is available, even
        # while that reply is still being spoken.
        if (
            not awaiting
            and not awaiting_dsh
            and history
            and history[-1][0] == "assistant"
            and version != self._planned_version
            and not self._generating
        ):
            self._plan_warmup(history, version)
            history, version = self._dialogue_snapshot()

        if hasattr(tts, "priority_busy") and tts.priority_busy():
            if hasattr(tts, "warmup_busy") and tts.warmup_busy():
                tts.stop_warmup()
            self._warmup_generation = None
            return
        if awaiting or awaiting_dsh:
            return
        busy = bool(getattr(tts, "warmup_busy", lambda: False)())
        if busy:
            self._was_busy = True
            return
        self._warmup_generation = None
        if self.runtime.voice_active():
            return
        if self._was_busy:
            self._was_busy = False
            self._cooldown_until = time.monotonic() + self._cooldown_s
        now = time.monotonic()
        if now < self._cooldown_until:
            return
        if self.runtime.voice_silence_seconds() < self._silence_s:
            return
        if self._local is None or not local_cerebellum_ready():
            return
        if not history:
            return
        if self._planned_text and self._planned_version == version:
            text = self._planned_text
            self._planned_text = ""
        else:
            text = self._generate_text(history, previous=self._recent_texts)
        if not text:
            self._last_error = self._last_error or "暖场内容为空"
            self._cooldown_until = time.monotonic() + self._cooldown_s
            return
        # A new voice command or higher-priority speech may have arrived while
        # the model was writing; discard the filler in that case.
        if (
            not self._enabled
            or not getattr(self.runtime, "running", False)
            or self._user_command_recent()
            or bool(getattr(tts, "priority_busy", lambda: False)())
        ):
            return
        speaker = getattr(tts, "speak_warmup", None)
        if not callable(speaker):
            self._last_error = "当前 TTS 不支持低优先级暖场"
            self._cooldown_until = time.monotonic() + self._cooldown_s
            return
        try:
            accepted = bool(speaker(text))
        except Exception as exc:  # noqa: BLE001
            self._last_error = str(exc)
            accepted = False
        if not accepted:
            self._last_error = "暖场未能进入播报队列"
            self._cooldown_until = time.monotonic() + self._cooldown_s
            return
        token = getattr(tts, "warmup_generation", None)
        if isinstance(token, int):
            self._warmup_generation = token
        elif callable(token):
            self._warmup_generation = token()
        self._remember_warmup(text)
        note = getattr(self.runtime, "note_warmup_question", None)
        if callable(note):
            try:
                note(text)
            except Exception as exc:  # noqa: BLE001
                self._last_error = str(exc)
        self._emit("暖场提问：" + text, text=text)

    def status(self) -> dict:
        tts = None
        try:
            tts = self._tts()
        except Exception:  # noqa: BLE001
            pass
        history, version = self._dialogue_snapshot()
        dialogue_summary = "\n".join(
            ("主播：" if role == "user" else "助手：") + text[:180]
            for role, text in history[-4:]
        )
        return {
            "enabled": bool(self._enabled),
            "running": bool(self._thread is not None and self._thread.is_alive()),
            "trigger_seconds": self._silence_s,
            "silence_s": round(self.runtime.voice_silence_seconds(), 2),
            "voice_active": self.runtime.voice_active(),
            "generating": self._generating,
            "busy": bool(getattr(tts, "warmup_busy", lambda: False)()) if tts else False,
            "priority_busy": bool(getattr(tts, "priority_busy", lambda: False)())
            if tts
            else False,
            "dialogue_turns": len(history),
            "dialogue_version": version,
            "dialogue_summary": dialogue_summary,
            "awaiting_answer": self._awaiting_answer(),
            "awaiting_dsh_reply": self._awaiting_dsh_reply(),
            "planned_text": self._planned_text,
            "last_text": self._last_text,
            "last_at": int(self._last_at * 1000) if self._last_at else 0,
            "last_error": self._last_error,
            "cooldown_remaining_s": round(
                max(0.0, self._cooldown_until - time.monotonic()), 1
            ),
        }

    def close(self) -> None:
        self._closed = True
        self._stop.set()
        thread = self._thread
        self._thread = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
