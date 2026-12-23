"""Audio capture -> VAD -> gate -> ring/ASR runtime.

Threading model
  PortAudio callback : enqueue PCM only (never blocks)
  recognition worker : VAD, speech detection, Bloom gate, ring state, ASR,
                       1s timer callbacks, send/TTS trigger (serialized)
  noise worker       : independent 3s no-speech windows -> enrollment
  GUI                : drains events, never touches ring or ASR directly
"""

from __future__ import annotations

import queue
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .. import config
from ..asr.base import recognize_pcm
from ..config import EngineConfig
from ..core.engine import VoiceEngine
from ..dsh_bridge import DshBridge
from ..core.scheduler import Clock, MonotonicClock, TimerScheduler
from ..events import EventBus
from ..feedback.tts import sanitize_for_tts
from ..text.wake import has_wake
from ..cerebellum_local import (
    local_cerebellum_enabled,
    local_cerebellum_from_env,
    local_cerebellum_ready,
    local_cerebellum_warm_error,
)
from .metrics import prefilter_segment
from .noise_gate import BackgroundLibrary
from .source import MicrophoneSource
from .speech import SileroSpeechDetector
from .vad import EnergyVad, VadConfig

# Used only when the model cannot produce the short, command-specific
# pre-action acknowledgement. Spoken before a voice command is handed to DSH.
DSH_ACK_FALLBACK_TEXT = "收到。"


class _NoiseWindowCollector:
    def __init__(self, target_bytes: int = config.NOISE_WINDOW_MS * config.BYTES_PER_MS) -> None:
        self.target_bytes = int(target_bytes)
        self.buffer = bytearray()

    def reset(self) -> None:
        self.buffer.clear()

    def feed(self, data: bytes) -> list[bytes]:
        windows: list[bytes] = []
        offset = 0
        while offset < len(data):
            take = min(len(data) - offset, self.target_bytes - len(self.buffer))
            self.buffer.extend(data[offset : offset + take])
            offset += take
            if len(self.buffer) == self.target_bytes:
                windows.append(bytes(self.buffer))
                self.buffer.clear()
        return windows


@dataclass(frozen=True)
class _AudioBlock:
    data: bytes


class _SerialWorker:
    def __init__(
        self,
        name: str,
        on_audio: Callable[[bytes], None],
        on_error: Callable[[str], None],
        *,
        max_queue: int = 4096,
    ) -> None:
        self.name = name
        self.on_audio = on_audio
        self.on_error = on_error
        self._q: queue.Queue[object] = queue.Queue(maxsize=max_queue)
        self._closed = False
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self._thread.start()

    @property
    def closed(self) -> bool:
        return self._closed

    def submit(self, fn: Callable[[], None]) -> bool:
        if self._closed:
            return False
        self._q.put(fn)
        return True

    def submit_audio(self, data: bytes) -> bool:
        if self._closed:
            return False
        try:
            self._q.put_nowait(_AudioBlock(data))
            return True
        except queue.Full:
            return False

    def _run(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                return
            try:
                if isinstance(item, _AudioBlock):
                    self.on_audio(item.data)
                else:
                    item()
            except Exception as exc:  # noqa: BLE001 - worker must survive
                self.on_error(f"{self.name} 任务异常：{exc}")

    def close(self, join_timeout: float = 5.0) -> None:
        if not self._closed:
            self._closed = True
            try:
                self._q.put(None)
            except Exception:  # noqa: BLE001
                pass
        if self._thread.is_alive():
            self._thread.join(timeout=join_timeout)


class AudioRuntime:
    def __init__(
        self,
        *,
        asr,
        scheduler: TimerScheduler,
        events: EventBus,
        conversation,
        library: BackgroundLibrary | None = None,
        speech_detector: SileroSpeechDetector | None = None,
        source=None,
        device: int | None = None,
        clock: Clock | None = None,
        engine_config: EngineConfig | None = None,
        sample_rate: int = config.SAMPLE_RATE,
        enable_noise_filter: bool = True,
    ) -> None:
        self.asr = asr
        self.scheduler = scheduler
        self.events = events
        self.conversation = conversation
        self.library = library
        self.speech_detector = speech_detector
        self.clock = clock or MonotonicClock()
        self.sample_rate = int(sample_rate)
        self.enable_noise_filter = bool(enable_noise_filter)

        self._state_lock = threading.RLock()
        self._listening = False
        self._epoch = 0
        self._last_speech_ms: float | None = None
        self._voice_active = False
        self._last_voice_at: float | None = None
        self._last_user_command_at: float | None = None
        self._dialogue: deque[tuple[str, str]] = deque(maxlen=24)
        self._dialogue_version = 0
        self._dialogue_lock = threading.RLock()
        self._warmup_question = ""
        self._awaiting_warmup_answer = False
        self._warmup_answer_deadline = 0.0
        self._awaiting_dsh_reply = False
        self._dsh_reply_deadline = 0.0
        self._warmup_qa_active = False
        self._warmup_qa_deadline = 0.0
        self.running = False
        self._closed = False
        self._dropped_audio = 0
        self._last_drop_log_ms = 0.0
        self._last_known_bg_log_ms = 0.0
        self._dsh_bridge: DshBridge | None = None
        self._dsh_port = 8765
        self._last_dsh_reply = ""
        self._last_dsh_speech = ""
        self._last_dsh_ack = ""
        self._local_cerebellum = local_cerebellum_from_env()
        self._last_live_welcome = ""
        self._last_live_welcome_at = 0.0
        self.live_welcome = None
        self.warmup_service = None
        self.warmup_flag_path: Path | None = None
        self._input_blocks = 0
        self._input_restarts = 0
        self._last_input_at = 0.0
        self._watchdog_stop = threading.Event()
        self._watchdog_thread: threading.Thread | None = None
        self._watchdog_idle_s = 5.0

        self._device = device
        self._custom_source = source is not None
        self.source = source or self._make_source(device)

        self.engine = VoiceEngine(
            asr,
            scheduler,
            clock=self.clock,
            events=events,
            dispatch=self._worker_submit,
            config=engine_config or EngineConfig(),
            on_user_text=self._route_user_text,
            on_wake=self._note_speech,
        )
        self.engine.enabled = False
        self.vad = EnergyVad(
            VadConfig(sample_rate=self.sample_rate),
            on_utterance=self._on_utterance,
            on_speech_start=self._on_speech_start,
        )
        self._collector = _NoiseWindowCollector()
        self._worker = _SerialWorker(
            "voice-ring-recognition",
            self._process_audio,
            self._worker_error,
        )
        self._noise_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="voice-ring-noise"
        )

    # ---------------------------------------------------------------- lifecycle
    def _make_source(self, device: int | None):
        return MicrophoneSource(
            on_block=self._on_block,
            on_error=self._on_source_error,
            device=device,
            sample_rate=self.sample_rate,
        )

    def _worker_submit(self, fn: Callable[[], None]) -> None:
        self._worker.submit(fn)

    def set_input_device(self, device: int | None) -> None:
        if self.running:
            raise RuntimeError("请先停止监听再切换麦克风")
        self._device = device
        if not self._custom_source:
            self.source = self._make_source(device)

    def start(self) -> tuple[bool, str]:
        if self._closed:
            return False, "运行时已关闭"
        if self.running:
            return True, "已在监听"
        with self._state_lock:
            self._epoch += 1
            self._epoch_value = self._epoch
            self._last_speech_ms = None
            self._voice_active = False
            self._last_voice_at = time.monotonic()
            self._last_user_command_at = None
            self._warmup_question = ""
            self._awaiting_warmup_answer = False
            self._warmup_answer_deadline = 0.0
            self._awaiting_dsh_reply = False
            self._dsh_reply_deadline = 0.0
            self._warmup_qa_active = False
            self._warmup_qa_deadline = 0.0
            with self._dialogue_lock:
                self._dialogue.clear()
                self._dialogue_version += 1
            self._listening = False
        self.engine.enabled = False
        self.events.emit("state", "正在启动监听…", state="starting")

        def begin_session() -> None:
            self.vad.reset()
            self._collector.reset()
            self.engine.reset()
            self.engine.enabled = True
            if self.library is not None:
                self.events.emit(
                    "log",
                    "环境音库：" + self.library.describe(),
                )
                err = self.library.take_error()
                if err:
                    self.events.emit("log", "环境音库提示：" + err)

        # Reset is queued before the source can enqueue its first block.
        self._worker.submit(begin_session)
        with self._state_lock:
            self._listening = True
        ok, message = self.source.start()
        if not ok:
            with self._state_lock:
                self._listening = False
            self.engine.enabled = False
            self._worker.submit(self._end_session)
            self.events.emit("state", message, state="error")
            return False, message
        self.running = True
        self._last_input_at = time.monotonic()
        self._ensure_audio_watchdog()
        self.events.emit("state", "监听中：请说“小D + 你想说的话”", state="listening")
        return True, message

    def stop(self) -> None:
        if self._closed:
            return
        with self._state_lock:
            self._listening = False
            self._epoch += 1
            self._last_speech_ms = None
            self._voice_active = False
            self._last_voice_at = None
            self._last_user_command_at = None
            self._warmup_question = ""
            self._awaiting_warmup_answer = False
            self._warmup_answer_deadline = 0.0
            self._awaiting_dsh_reply = False
            self._dsh_reply_deadline = 0.0
            self._warmup_qa_active = False
            self._warmup_qa_deadline = 0.0
        self.engine.enabled = False
        self.source.stop()
        self.running = False
        self._worker.submit(self._end_session)
        self.events.emit("state", "已停止", state="stopped")

    def _end_session(self) -> None:
        self.vad.reset()
        self._collector.reset()
        self.engine.reset()
        self.engine.enabled = False

    def close(self) -> None:
        if self._closed:
            return
        warmup = getattr(self, "warmup_service", None)
        if warmup is not None:
            try:
                warmup.close()
            except Exception:  # noqa: BLE001
                pass
            self.warmup_service = None
        live_welcome = self.live_welcome
        if live_welcome is not None:
            try:
                live_welcome.stop()
            except Exception:  # noqa: BLE001
                pass
        self.stop()
        self._closed = True
        self._stop_audio_watchdog()
        try:
            self._noise_executor.shutdown(wait=False, cancel_futures=True)
        except Exception:  # noqa: BLE001
            pass
        self._worker.close()
        try:
            self.stop_dsh_bridge()
        except Exception:  # noqa: BLE001
            pass
        try:
            self.conversation.close()
        except Exception:  # noqa: BLE001
            pass

    # ---------------------------------------------------------------- audio path
    def _ensure_audio_watchdog(self) -> None:
        if self._custom_source or self._closed:
            return
        if self._watchdog_thread is not None and self._watchdog_thread.is_alive():
            return
        self._watchdog_stop.clear()
        self._watchdog_thread = threading.Thread(
            target=self._audio_watchdog_loop,
            name="voice-ring-input-watchdog",
            daemon=True,
        )
        self._watchdog_thread.start()

    def _stop_audio_watchdog(self) -> None:
        self._watchdog_stop.set()
        thread = self._watchdog_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        self._watchdog_thread = None

    def _audio_watchdog_loop(self) -> None:
        while not self._watchdog_stop.wait(1.0):
            if self._closed:
                return
            if not self.running or not self._listening:
                continue
            with self._state_lock:
                last = self._last_input_at
            age = time.monotonic() - last if last > 0 else 1e9
            if age < self._watchdog_idle_s:
                continue
            self.events.emit(
                "log", f"麦克风输入已 {age:.1f} 秒无数据，重启输入流"
            )
            try:
                self.source.stop()
                ok, message = self.source.start()
            except Exception as exc:  # noqa: BLE001 - watchdog must survive
                ok, message = False, str(exc)
            with self._state_lock:
                # Give the reopened stream a fresh grace period.
                self._last_input_at = time.monotonic()
            if ok:
                self._input_restarts += 1
                self._worker.submit(self._reset_audio_after_stall)
                self.events.emit("log", f"麦克风输入流已重启：{message}")
            else:
                self.events.emit("log", f"麦克风输入流重启失败：{message}")

    def _reset_audio_after_stall(self) -> None:
        if self._closed or not self._listening:
            return
        self.vad.reset()
        self._collector.reset()
        self.engine.reset()
        self.engine.enabled = True

    def _on_block(self, data: bytes) -> None:
        with self._state_lock:
            self._input_blocks += 1
            self._last_input_at = time.monotonic()
        if not self._listening:
            return
        if not self._worker.submit_audio(data):
            with self._state_lock:
                self._dropped_audio += 1
                now = self.clock.now_ms()
                should_log = now - self._last_drop_log_ms >= 3000.0
                if should_log:
                    self._last_drop_log_ms = now
                    dropped = self._dropped_audio
            if should_log:
                self.events.emit(
                    "log", f"音频队列已满，已丢弃 {dropped} 个采集块（识别较慢）"
                )

    def _process_audio(self, data: bytes) -> None:
        if not self._listening:
            return
        self.vad.feed(data)
        for window in self._collector.feed(data):
            with self._state_lock:
                epoch = self._epoch
            if self._listening:
                try:
                    self._noise_executor.submit(self._learn_window, window, epoch)
                except RuntimeError:
                    pass

    def _note_speech(self, epoch: int | None = None) -> None:
        with self._state_lock:
            if not self._listening:
                return
            if epoch is not None and epoch != self._epoch:
                return
            self._last_speech_ms = self.clock.now_ms()
            self._last_voice_at = time.monotonic()

    def _on_source_error(self, message: str) -> None:
        if self._listening:
            self.events.emit("log", f"音频设备提示：{message}")

    def _worker_error(self, message: str) -> None:
        self.events.emit("log", message)

    def _on_speech_start(self) -> None:
        if self._listening:
            if self.warmup_qa_active():
                self._stop_all_tts()
            with self._state_lock:
                self._voice_active = True
                self._last_voice_at = time.monotonic()
            self.events.emit("state", "正在听…", state="speech_start")

    def _on_utterance(self, pcm: bytes, duration_ms: int) -> None:
        if not self._listening:
            return
        with self._state_lock:
            self._voice_active = False
            self._last_voice_at = time.monotonic()
        ok, reason = prefilter_segment(pcm, duration_ms)
        if not ok:
            self.events.emit("log", reason)
            return

        speech_info = None
        if self.speech_detector is not None:
            speech_info = self.speech_detector.analyze(pcm)
            if speech_info.available and speech_info.has_speech:
                self._note_speech()
            elif not speech_info.available:
                self.events.emit("log", "人声检测不可用（按有人声放行）")
        has_speech = True if speech_info is None else speech_info.has_speech
        speech_ms = -1 if speech_info is None else speech_info.speech_ms

        if self.enable_noise_filter and self.library is not None:
            try:
                probe = self.library.probe(pcm, self.sample_rate)
                decision = self.library.evaluate_pre(probe, has_speech, speech_ms)
                self.events.emit("log", decision.reason)
                error = self.library.take_error()
                if error:
                    self.events.emit("log", "环境音库提示：" + error)
                if decision.drop:
                    self.events.emit("state", "环境音忽略", state="noise_drop")
                    return
            except Exception as exc:  # noqa: BLE001 - gate fails open to ASR
                self.events.emit("log", f"环境音预筛异常（放行进入识别）：{exc}")

        if self.warmup_qa_active() or self.awaiting_warmup_answer():
            if self._handle_warmup_answer(pcm, has_speech):
                return

        self.events.emit("log", f"检测到语音段 {duration_ms}ms，进入环形缓存")
        self.engine.on_chunk(pcm, self.clock.now_ms())

    def _handle_warmup_answer(self, pcm: bytes, has_speech: bool) -> bool:
        """Accept the host's live answer without requiring the wake word."""
        if not has_speech:
            return False
        try:
            raw = recognize_pcm(self.asr, pcm)
        except Exception as exc:  # noqa: BLE001
            self.events.emit("log", f"暖场回答识别失败：{exc}")
            return True
        answer = sanitize_for_tts(raw)
        if not answer:
            return True
        if has_wake(raw):
            # A wake-word line is a normal DSH command, not an answer to the
            # local Q&A question.
            self._clear_warmup_qa()
            return False
        with self._state_lock:
            self._awaiting_warmup_answer = False
            self._warmup_question = ""
            self._warmup_answer_deadline = 0.0
            self._warmup_qa_active = True
            self._warmup_qa_deadline = time.monotonic() + 600.0
        self._record_dialogue("user", answer)
        self.events.emit("log", f"暖场问答记录主播：{answer}")
        service = getattr(self, "warmup_service", None)
        submit = getattr(service, "submit_host_speech", None)
        if callable(submit):
            submit(answer)
            return True
        return True

    # ---------------------------------------------------------------- background learning
    def _learn_window(self, window: bytes, epoch: int) -> None:
        if self.speech_detector is None or self.library is None:
            return
        with self._state_lock:
            if epoch != self._epoch or not self._listening:
                return
        info = self.speech_detector.analyze(window)
        if not info.available:
            # Cannot prove the window has no speech: never enroll.
            return
        if info.has_speech:
            self._note_speech(epoch)
            return
        with self._state_lock:
            if epoch != self._epoch or not self._listening:
                return
            now = self.clock.now_ms()
            since = None if self._last_speech_ms is None else now - self._last_speech_ms
        try:
            probe = self.library.probe(window, self.sample_rate)
            decision = self.library.learn_background(
                probe, False, config.NOISE_WINDOW_MS, since_speech_ms=since
            )
        except Exception as exc:  # noqa: BLE001
            self.events.emit("log", f"背景音学习异常：{exc}")
            return
        error = self.library.take_error()
        if error:
            self.events.emit("log", "环境音库提示：" + error)
        if decision.enrolled:
            self.events.emit("noise", decision.reason, entry_count=self.library.entry_count)
            self.events.emit("log", decision.reason)
        elif decision.known:
            now = self.clock.now_ms()
            if now - self._last_known_bg_log_ms >= 30_000.0:
                self._last_known_bg_log_ms = now
                self.events.emit("log", "环境音学习：已知背景音，跳过（" + probe.base + "）")

    # ---------------------------------------------------------------- UI helpers
    def clear_noise_library(self) -> str:
        if self.library is None:
            return "环境音库未启用"
        self.library.reset_all()
        description = self.library.describe()
        self.events.emit("log", "已清空环境音库：" + description)
        err = self.library.take_error()
        if err:
            self.events.emit("log", "环境音库提示：" + err)
        return description

    def set_tts_enabled(self, enabled: bool) -> None:
        self.conversation.set_tts_enabled(enabled)

    def voice_active(self) -> bool:
        with self._state_lock:
            return bool(self._listening and self._voice_active)

    def voice_silence_seconds(self) -> float:
        """Seconds since the last detected speech, or 0 while speaking."""
        with self._state_lock:
            if not self._listening or self._voice_active or self._last_voice_at is None:
                return 0.0
            return max(0.0, time.monotonic() - self._last_voice_at)

    def _stop_all_tts(self) -> None:
        announcer = getattr(self.conversation, "announcer", None)
        tts = getattr(announcer, "tts", None)
        stopper = getattr(tts, "stop_all", None)
        if callable(stopper):
            try:
                stopper()
            except Exception as exc:  # noqa: BLE001
                self.events.emit("log", f"暖场问答停止播报失败：{exc}")

    def warmup_qa_active(self) -> bool:
        with self._state_lock:
            if not self._warmup_qa_active:
                return False
            if time.monotonic() > self._warmup_qa_deadline:
                self._warmup_qa_active = False
                return False
            return True

    def _clear_warmup_qa(self) -> None:
        with self._state_lock:
            self._warmup_qa_active = False
            self._warmup_qa_deadline = 0.0
            self._awaiting_warmup_answer = False
            self._warmup_question = ""
            self._warmup_answer_deadline = 0.0

    def _record_dialogue(self, role: str, text: str) -> None:
        cleaned = sanitize_for_tts(text or "")
        if not cleaned:
            return
        if len(cleaned) > 600:
            cleaned = cleaned[:600].rstrip() + "…"
        with self._dialogue_lock:
            self._dialogue.append((role, cleaned))
            self._dialogue_version += 1

    def dialogue_snapshot(self, limit: int = 6) -> tuple[list[tuple[str, str]], int]:
        with self._dialogue_lock:
            return list(self._dialogue)[-max(1, int(limit)):], self._dialogue_version

    def note_warmup_question(self, question: str, timeout_s: float = 120.0) -> None:
        """Record the assistant's live warm-up question and open an answer window."""
        value = (question or "").strip()
        if not value:
            return
        with self._state_lock:
            self._warmup_question = value[:400]
            self._awaiting_warmup_answer = True
            self._warmup_answer_deadline = time.monotonic() + max(
                5.0, float(timeout_s)
            )
            self._warmup_qa_active = True
            self._warmup_qa_deadline = time.monotonic() + 600.0
        self._record_dialogue("assistant", value)

    def end_warmup_qa(self) -> None:
        """Leave local open-mic Q&A (switch off or a DSH wake command)."""
        self._clear_warmup_qa()

    def set_warmup_enabled(self, enabled: bool) -> dict:
        """Runtime switch used by the UI control endpoint."""
        service = getattr(self, "warmup_service", None)
        if service is None:
            return {"ok": False, "error": "暖场服务未启用"}
        try:
            state = bool(service.set_enabled(bool(enabled)))
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": str(exc)}
        warning = ""
        flag = getattr(self, "warmup_flag_path", None)
        if flag is not None:
            try:
                path = Path(flag)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("on\n" if state else "off\n", encoding="utf-8")
            except Exception as exc:  # noqa: BLE001
                warning = str(exc)
                self.events.emit("log", f"暖场开关状态保存失败：{exc}")
        self.events.emit("log", f"暖场已{'开启' if state else '关闭'}")
        result = {"ok": True, "enabled": state, "warmup": service.status()}
        if warning:
            result["warning"] = warning
        return result

    def note_warmup_reply(self, reply: str) -> None:
        """Record the local Q&A co-host's reply and keep the Q&A window open."""
        value = sanitize_for_tts(reply or "")
        if not value:
            return
        with self._state_lock:
            self._warmup_qa_active = True
            self._warmup_qa_deadline = time.monotonic() + 600.0
            self._awaiting_warmup_answer = False
            self._warmup_answer_deadline = 0.0
        self._record_dialogue("assistant", value)

    def awaiting_warmup_answer(self) -> bool:
        with self._state_lock:
            if not self._awaiting_warmup_answer:
                return False
            if time.monotonic() > self._warmup_answer_deadline:
                self._awaiting_warmup_answer = False
                self._warmup_question = ""
                return False
            return True

    def _note_dsh_request(self) -> None:
        with self._state_lock:
            self._awaiting_dsh_reply = True
            self._dsh_reply_deadline = time.monotonic() + 180.0

    def awaiting_dsh_reply(self) -> bool:
        with self._state_lock:
            if not self._awaiting_dsh_reply:
                return False
            if time.monotonic() > self._dsh_reply_deadline:
                self._awaiting_dsh_reply = False
                return False
            return True

    def user_command_recent(self, seconds: float = 1.5) -> bool:
        """True only after a valid, wake-word-qualified user command."""
        with self._state_lock:
            if self._last_user_command_at is None:
                return False
            return (
                time.monotonic() - self._last_user_command_at
                <= max(0.1, float(seconds))
            )

    @property
    def local_cerebellum(self):
        return self._local_cerebellum

    def clear_context(self) -> None:
        self.conversation.clear_context()

    def update_model_settings(self, settings) -> None:
        self.conversation.update_settings(settings)

    def update_tts_settings(self, settings) -> None:
        self.conversation.update_tts_settings(settings)

    # ---------------------------------------------------------------- DSH bridge
    def _dsh_ack_text(self, content: str) -> str:
        local = getattr(self, "_local_cerebellum", None)
        if local is not None and local_cerebellum_ready():
            ack = local.acknowledge(content)
            if ack:
                self.events.emit("log", f"本地小脑提前回复：{ack}")
                return ack
            self.events.emit(
                "log",
                f"本地小脑提前回复不可用，回退配置模型：{local.last_error}",
            )
        generator = getattr(self.conversation, "generate_pre_ack", None)
        if callable(generator):
            try:
                ack = generator(content, timeout_s=4.0)
                if ack:
                    return ack
                self.events.emit(
                    "log", "DSH 语义预播报为空，使用简短确认"
                )
            except Exception as exc:  # noqa: BLE001 - keep the voice path alive
                self.events.emit(
                    "log", f"DSH 语义预播报生成失败，使用简短确认：{exc}"
                )
        return DSH_ACK_FALLBACK_TEXT

    def _speak_dsh_ack(self, content: str) -> None:
        announcer = getattr(self.conversation, "announcer", None)
        if getattr(announcer, "enabled", True) is False:
            return
        tts = getattr(announcer, "tts", None)
        wait_for_start = getattr(tts, "speak_and_wait_started", None)
        speak_and_wait = getattr(tts, "speak_and_wait", None)
        if not callable(wait_for_start) and not callable(speak_and_wait):
            return
        text = self._dsh_ack_text(content)
        self._last_dsh_ack = text
        self.events.emit(
            "dsh_ack",
            f"DSH 语音预播报：{text}",
            text=text,
        )
        try:
            timeout_s = max(6.0, min(12.0, len(text) * 0.25 + 3.0))
            if callable(wait_for_start):
                # Low latency: the acknowledgement has begun playing, so DSH
                # may start while the tail of the short announcement plays.
                wait_for_start(text, timeout_s=timeout_s)
            else:
                speak_and_wait(text, timeout_s=timeout_s)
        except Exception as exc:  # noqa: BLE001 - never block the voice path
            self.events.emit("log", f"DSH 语音预播报失败（继续发送）：{exc}")

    def _route_user_text(self, content: str) -> None:
        self._clear_warmup_qa()
        with self._state_lock:
            self._last_user_command_at = time.monotonic()
        record = getattr(self, "_record_dialogue", None)
        if callable(record):
            record("user", content)
        bridge = self._dsh_bridge
        if bridge is not None and bridge.active:
            # The semantic acknowledgement is generated and DSH receives the
            # command as soon as that acknowledgement starts playing. We no
            # longer wait for its whole playback, so latency stays low while
            # the user still hears the pre-action confirmation first.
            self._note_dsh_request()
            self._speak_dsh_ack(content)
            index = bridge.publish(content)
            self.events.emit(
                "dsh_forward",
                f"DSH 语音指令 #{index}：{content}",
                content=content,
                index=index,
            )
            return
        self.conversation.submit_user(content)

    def speak_welcome(self, text: str) -> bool:
        """Highest-priority soft-interrupt welcome queued by the live monitor."""
        announcer = getattr(self.conversation, "announcer", None)
        if getattr(announcer, "enabled", True) is False:
            return False
        tts = getattr(announcer, "tts", None)
        speaker = getattr(tts, "speak_welcome", None)
        if not callable(speaker):
            return False
        try:
            accepted = bool(speaker(text))
        except Exception as exc:  # noqa: BLE001
            self.events.emit("log", f"直播欢迎词提交失败：{exc}")
            return False
        if accepted:
            self._last_live_welcome = text
            self._last_live_welcome_at = time.time()
            self.events.emit("log", f"直播欢迎词：{text}")
        return accepted

    def _on_dsh_reply(self, text: str) -> None:
        lock = getattr(self, "_state_lock", None)
        if lock is not None:
            with lock:
                self._awaiting_dsh_reply = False
                self._dsh_reply_deadline = 0.0
        self._last_dsh_reply = text
        record = getattr(self, "_record_dialogue", None)
        if callable(record):
            record("assistant", text)
        self.events.emit("dsh_reply", f"DSH 回复：{text}", text=text)
        ack = self._last_dsh_ack
        self._last_dsh_ack = ""
        repeats_ack: bool | None = None
        local = getattr(self, "_local_cerebellum", None)
        if local is not None and local_cerebellum_ready() and ack:
            repeats_ack = local.repeats_ack(ack, text)
            if repeats_ack is not None:
                self.events.emit(
                    "log",
                    "本地小脑语义判重：" + ("相同，跳过正文播报" if repeats_ack else "不同"),
                )
        checker = getattr(self.conversation, "reply_repeats_ack", None)
        if repeats_ack is None and ack and callable(checker):
            try:
                repeats_ack = bool(checker(ack, text))
            except Exception as exc:  # noqa: BLE001
                self.events.emit("log", f"正文语义去重检查失败：{exc}")
        if repeats_ack:
            self._last_dsh_speech = ""
            self.events.emit(
                "log",
                "正文与提前回复语义相同，跳过正文播报",
            )
            return
        # TTS only; the DSH session owns conversation context in DSH mode.
        # Do not let the final reply cut the pre-action acknowledgement or an
        # earlier segment that is still playing; queue it behind current audio.
        announcer = self.conversation.announcer
        queue_announcer = getattr(announcer, "announce_reply_after_current", None)
        if callable(queue_announcer):
            self._last_dsh_speech = queue_announcer(text) or ""
        else:
            self._last_dsh_speech = announcer.announce_reply(text) or ""

    def _dsh_status(self) -> dict:
        announcer = getattr(self.conversation, "announcer", None)
        tts = getattr(announcer, "tts", None)
        tts_diagnostics = None
        if tts is not None and hasattr(tts, "diagnostics"):
            try:
                tts_diagnostics = tts.diagnostics()
            except Exception as exc:  # noqa: BLE001
                tts_diagnostics = {"error": str(exc)}
        return {
            "listening": bool(self.running),
            "dsh_mode": bool(self._dsh_bridge and self._dsh_bridge.active),
            "cerebellum": {
                "enabled": local_cerebellum_enabled(),
                "ready": local_cerebellum_ready(),
                "error": local_cerebellum_warm_error(),
                "model": getattr(getattr(self, "_local_cerebellum", None), "model", ""),
            },
            "warmup": (
                self.warmup_service.status()
                if getattr(self, "warmup_service", None) is not None
                else None
            ),
            "tts": tts_diagnostics,
            "announcer_enabled": getattr(announcer, "enabled", None),
            "last_dsh_reply": self._last_dsh_reply[-1000:],
            "last_dsh_speech": self._last_dsh_speech[-1000:],
            "last_dsh_ack": self._last_dsh_ack,
            "last_recognition": getattr(self.engine, "last_recognition", None),
            "input_device": getattr(self.source, "device_label", ""),
            "input_blocks": self._input_blocks,
            "input_block_ms": getattr(self.source, "block_ms", None),
            "input_restarts": self._input_restarts,
            "last_input_age_ms": (
                int(max(0.0, (time.monotonic() - self._last_input_at) * 1000.0))
                if self._last_input_at
                else None
            ),
            "live_welcome": (
                self.live_welcome.status()
                if self.live_welcome is not None
                else None
            ),
            "last_live_welcome": self._last_live_welcome,
            "last_live_welcome_at": int(self._last_live_welcome_at * 1000)
            if self._last_live_welcome_at
            else 0,
        }

    def start_dsh_bridge(self, port: int | None = None) -> tuple[bool, str]:
        if self._closed:
            return False, "运行时已关闭"
        if self._dsh_bridge is not None and self._dsh_bridge.active:
            return True, f"http://127.0.0.1:{self._dsh_bridge.port}"
        self._dsh_port = int(port if port is not None else self._dsh_port)
        bridge = DshBridge(
            self._dsh_port,
            on_reply=self._on_dsh_reply,
            status_provider=self._dsh_status,
            on_warmup=self.set_warmup_enabled,
        )
        ok, message = bridge.start()
        if not ok:
            self.events.emit("log", message)
            return False, message
        self._dsh_bridge = bridge
        self.events.emit(
            "dsh",
            f"DSH 语音桥已启动：{message}",
            active=True,
            port=bridge.port,
        )
        return True, message

    def stop_dsh_bridge(self) -> None:
        bridge, self._dsh_bridge = self._dsh_bridge, None
        if bridge is None:
            return
        bridge.stop()
        self.events.emit("dsh", "DSH 语音桥已停止", active=False, port=bridge.port)

    @property
    def dsh_bridge_active(self) -> bool:
        return self._dsh_bridge is not None and self._dsh_bridge.active

    @property
    def dsh_port(self) -> int:
        return self._dsh_bridge.port if self._dsh_bridge is not None else self._dsh_port

    def noise_description(self) -> str:
        return self.library.describe() if self.library is not None else "环境音库未启用"
