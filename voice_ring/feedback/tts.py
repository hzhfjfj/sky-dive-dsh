"""Voice feedback: Edge neural TTS with an offline system TTS fallback.

The default voice is Microsoft Edge's online neural TTS (natural Chinese
voices such as zh-CN-XiaoxiaoNeural). It needs network access. If synthesis or
playback fails, the same text falls back to the offline system voice
(Windows SAPI or macOS ``say``).
TTS remains fully asynchronous and keeps only the newest pending reply; a new
reply interrupts old playback. Wake words are removed before speaking.
"""

from __future__ import annotations

import asyncio
import io
import os
import queue
import re
import subprocess
import sys
import threading
import time
from collections import deque
from concurrent.futures import Future
from dataclasses import dataclass
from typing import Callable, Protocol

from ..text.wake import remove_wake_words

SVSF_ASYNC = 1
SVSF_PURGE_BEFORE_SPEAK = 2

DEFAULT_EDGE_VOICE = "zh-CN-XiaoxiaoNeural"
EDGE_VOICES: tuple[tuple[str, str], ...] = (
    ("zh-CN-XiaoxiaoNeural", "晓晓 · 女声 · 自然（推荐）"),
    ("zh-CN-XiaoyiNeural", "晓伊 · 女声 · 活泼"),
    ("zh-CN-YunxiNeural", "云希 · 男声 · 自然"),
    ("zh-CN-YunjianNeural", "云健 · 男声 · 沉稳"),
    ("zh-CN-YunyangNeural", "云扬 · 男声 · 专业"),
    ("zh-CN-YunxiaNeural", "云夏 · 男声 · 少年"),
    ("zh-CN-liaoning-XiaobeiNeural", "晓北 · 女声 · 东北口音"),
    ("zh-CN-shaanxi-XiaoniNeural", "晓妮 · 女声 · 陕西口音"),
)
TTS_PROVIDERS: tuple[tuple[str, str], ...] = (
    ("edge", "Edge 神经语音（更自然，需联网）"),
    ("local", "本地 VITS（离线，低延迟）"),
    (
        "sapi",
        "macOS 系统语音（离线）"
        if sys.platform == "darwin"
        else "Windows SAPI（离线，机械音）",
    ),
)
_VOICE_LABELS = dict(EDGE_VOICES)


@dataclass(frozen=True)
class TtsSettings:
    provider: str = "edge"
    voice: str = DEFAULT_EDGE_VOICE
    rate: str = "+0%"


class PlaybackGate:
    """Pause ordinary speech while a higher-priority interjection plays.

    The normal TTS worker keeps its synthesized audio and output stream in
    memory. It waits here between playback blocks, so a welcome phrase can take
    the speaker temporarily and the normal utterance resumes at the exact
    sample where it stopped.
    """

    def __init__(self) -> None:
        self._cv = threading.Condition()
        self._hold_count = 0
        self._closed = False

    def hold(self) -> None:
        with self._cv:
            self._hold_count += 1
            self._cv.notify_all()

    def release(self) -> None:
        with self._cv:
            self._hold_count = max(0, self._hold_count - 1)
            self._cv.notify_all()

    def is_held(self) -> bool:
        with self._cv:
            return self._hold_count > 0

    def close(self) -> None:
        with self._cv:
            self._closed = True
            self._cv.notify_all()

    def wait(self, cancelled: Callable[[], bool] | None = None) -> bool:
        """Wait until no interjection holds the speaker.

        Returns False when the caller was cancelled or the gate was closed.
        """
        while True:
            with self._cv:
                while self._hold_count > 0 and not self._closed:
                    self._cv.wait(0.05)
                if self._closed:
                    return False
            if cancelled is not None and cancelled():
                return False
            with self._cv:
                if self._hold_count <= 0:
                    return True


def normalize_tts_settings(settings: TtsSettings) -> TtsSettings:
    provider = (settings.provider or "edge").strip().lower()
    if provider == "say":
        provider = "sapi"
    if provider not in ("edge", "local", "sapi"):
        provider = "edge"
    voice = (settings.voice or "").strip() or DEFAULT_EDGE_VOICE
    rate = (settings.rate or "+0%").strip()
    if not re.fullmatch(r"[+-]\d+%", rate):
        rate = "+0%"
    return TtsSettings(provider=provider, voice=voice, rate=rate)


def tts_provider_label(provider: str) -> str:
    return dict(TTS_PROVIDERS).get(provider, provider)


def tts_voice_label(voice: str) -> str:
    return _VOICE_LABELS.get(voice, voice)


class TtsEngine(Protocol):
    def speak(self, text: str) -> None:
        ...

    def set_enabled(self, enabled: bool) -> None:
        ...

    def close(self) -> None:
        ...


class NullTts:
    def __init__(self) -> None:
        self.spoken: list[str] = []

    def speak(self, text: str) -> None:
        if text:
            self.spoken.append(text)

    def set_enabled(self, enabled: bool) -> None:
        return None

    def close(self) -> None:
        return None


class WindowsSapiTts:
    def __init__(
        self,
        on_status: Callable[[str], None] | None = None,
        *,
        rate: float = 1.0,
        enabled: bool = True,
    ) -> None:
        self.on_status = on_status
        self.rate = float(rate)
        self._enabled = bool(enabled)
        self._cv = threading.Condition()
        self._pending: str | None = None
        self._purge_requested = False
        self._closed = False
        self.ready = False
        self.last_error = ""
        self._spoken: list[str] = []
        self._thread = threading.Thread(
            target=self._worker, name="voice-ring-tts-sapi", daemon=True
        )
        self._thread.start()

    @property
    def spoken(self) -> list[str]:
        with self._cv:
            return list(self._spoken)

    def set_enabled(self, enabled: bool) -> None:
        with self._cv:
            self._enabled = bool(enabled)
            if not self._enabled:
                self._pending = None
                self._purge_requested = True
            self._cv.notify_all()

    def speak(self, text: str) -> None:
        if not text or not text.strip():
            return
        with self._cv:
            if self._closed or not self._enabled:
                return
            self._pending = text.strip()
            self._cv.notify_all()

    def purge(self) -> None:
        """Stop current/pending SAPI speech (used when switching TTS engines)."""
        with self._cv:
            self._pending = None
            self._purge_requested = True
            self._cv.notify_all()

    def _status(self, message: str) -> None:
        self.last_error = message
        if self.on_status is not None:
            try:
                self.on_status(message)
            except Exception:  # noqa: BLE001
                pass

    @staticmethod
    def _is_chinese_voice(token) -> bool:  # noqa: ANN001
        try:
            language = str(token.GetAttribute("Language") or "").strip().lower()
            lcid = int(language, 16) if language else -1
            if lcid in (0x0804, 0x0404, 0x0C04, 0x1004, 0x1404):
                return True
        except Exception:  # noqa: BLE001
            pass
        try:
            description = str(token.GetDescription() or "").lower()
        except Exception:  # noqa: BLE001
            description = ""
        keywords = (
            "chinese", "中文", "普通话", "huihui", "yaoyao", "kangkang",
            "xiaoxiao", "yunxi", "xiaoyi", "hanhan",
        )
        return any(keyword in description for keyword in keywords)

    def _initialize_voice(self):
        import pythoncom
        import win32com.client

        pythoncom.CoInitialize()
        voice = win32com.client.Dispatch("SAPI.SpVoice")
        try:
            voice.Rate = max(-10, min(10, int(round((self.rate - 1.0) * 5.0))))
        except Exception:  # noqa: BLE001
            pass
        tokens = None
        chosen = None
        try:
            tokens = voice.GetVoices()
        except Exception:  # noqa: BLE001
            tokens = None
        if tokens is not None:
            for index in range(int(tokens.Count)):
                try:
                    token = tokens.Item(index)
                except Exception:  # noqa: BLE001
                    continue
                if self._is_chinese_voice(token):
                    chosen = token
                    break
        if chosen is None:
            self.ready = False
            self._status("SAPI 中文语音不可用，对话仍可继续（不播报）")
            return voice
        try:
            voice.Voice = chosen
        except Exception as exc:  # noqa: BLE001
            self.ready = False
            self._status(f"SAPI 中文语音设置失败，对话仍可继续（不播报）：{exc}")
            return voice
        self.ready = True
        self._status("SAPI 离线语音已就绪")
        return voice

    def _worker(self) -> None:
        voice = None
        try:
            voice = self._initialize_voice()
        except Exception as exc:  # noqa: BLE001
            self.ready = False
            self._status(f"SAPI 初始化失败，不影响识别与模型对话：{exc}")
        try:
            while True:
                with self._cv:
                    while (
                        self._pending is None
                        and not self._purge_requested
                        and not self._closed
                    ):
                        self._cv.wait()
                    if self._closed:
                        break
                    if self._purge_requested:
                        self._purge_requested = False
                        purge_now = True
                        text = None
                    else:
                        purge_now = False
                        text = self._pending
                        self._pending = None
                if purge_now:
                    if voice is not None:
                        try:
                            voice.Speak(
                                "", SVSF_ASYNC | SVSF_PURGE_BEFORE_SPEAK
                            )
                        except Exception:  # noqa: BLE001
                            pass
                    continue
                if text is None:
                    continue
                if not self.ready or voice is None:
                    continue
                try:
                    voice.Speak(text, SVSF_ASYNC | SVSF_PURGE_BEFORE_SPEAK)
                    with self._cv:
                        self._spoken.append(text)
                except Exception as exc:  # noqa: BLE001
                    self._status(f"SAPI 播报异常：{exc}")
        finally:
            try:
                if voice is not None:
                    try:
                        voice.Speak("", SVSF_ASYNC | SVSF_PURGE_BEFORE_SPEAK)
                    except Exception:  # noqa: BLE001
                        pass
            finally:
                try:
                    import pythoncom

                    pythoncom.CoUninitialize()
                except Exception:  # noqa: BLE001
                    pass

    def close(self) -> None:
        with self._cv:
            self._closed = True
            self._pending = None
            self._cv.notify_all()
        if self._thread.is_alive():
            self._thread.join(timeout=1.5)


class MacSayTts:
    """Offline macOS ``say`` voice, mirroring the Windows SAPI fallback."""

    SAY = "/usr/bin/say"

    def __init__(
        self,
        on_status: Callable[[str], None] | None = None,
        *,
        rate: float = 1.0,
        enabled: bool = True,
        voice: str | None = None,
    ) -> None:
        self.on_status = on_status
        self._rate = float(rate)
        self._enabled = bool(enabled)
        self._voice = (voice or os.environ.get("VOICE_RING_SAY_VOICE") or "").strip()
        self._cv = threading.Condition()
        self._pending: str | None = None
        self._purge_requested = False
        self._closed = False
        self._proc: subprocess.Popen | None = None
        self.ready = False
        self.last_error = ""
        self._spoken: list[str] = []
        self._thread = threading.Thread(
            target=self._worker, name="voice-ring-tts-say", daemon=True
        )
        self._thread.start()

    @property
    def spoken(self) -> list[str]:
        with self._cv:
            return list(self._spoken)

    def set_enabled(self, enabled: bool) -> None:
        with self._cv:
            self._enabled = bool(enabled)
            if not self._enabled:
                self._pending = None
                self._purge_requested = True
            self._cv.notify_all()

    def speak(self, text: str) -> None:
        if not text or not text.strip():
            return
        with self._cv:
            if self._closed or not self._enabled:
                return
            self._pending = text.strip()
            self._cv.notify_all()

    def purge(self) -> None:
        """Stop current/pending system speech when another TTS engine takes over."""
        with self._cv:
            self._pending = None
            self._purge_requested = True
            self._cv.notify_all()

    def _status(self, message: str) -> None:
        self.last_error = message
        if self.on_status is not None:
            try:
                self.on_status(message)
            except Exception:  # noqa: BLE001
                pass

    def _pick_voice(self) -> str:
        if self._voice:
            return self._voice
        try:
            result = subprocess.run(
                [self.SAY, "-v", "?"],
                capture_output=True,
                text=True,
                timeout=5,
            )
        except Exception:  # noqa: BLE001
            return ""
        chinese: list[tuple[str, str]] = []
        for line in result.stdout.splitlines():
            parts = line.split()
            language_index = next(
                (
                    index
                    for index, part in enumerate(parts)
                    if part.count("_") == 1
                    and len(part.split("_")[0]) == 2
                    and part.split("_")[1].isalpha()
                ),
                None,
            )
            if language_index is None:
                continue
            language = parts[language_index].lower()
            if not language.startswith("zh"):
                continue
            name = " ".join(parts[:language_index])
            name = re.sub(r"\s*\(.*$", "", name).strip()
            if name:
                chinese.append((name, language))
        for name, language in chinese:
            if language.lower() in ("zh_cn", "zh-cn"):
                return name
        return chinese[0][0] if chinese else ""

    def _initialize_voice(self) -> None:
        if not os.path.exists(self.SAY):
            raise RuntimeError("找不到 /usr/bin/say，当前系统无法使用离线语音")
        self._voice = self._pick_voice()
        self.ready = True
        suffix = f"（{self._voice}）" if self._voice else "（系统默认音色）"
        self._status(f"macOS 系统语音已就绪{suffix}")

    def _terminate_current(self) -> None:
        with self._cv:
            proc = self._proc
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except Exception:  # noqa: BLE001
                pass

    def _speak_text(self, text: str) -> None:
        words_per_minute = max(90, min(320, int(round(180 * self._rate))))
        args = [self.SAY, "-r", str(words_per_minute)]
        if self._voice:
            args.extend(["-v", self._voice])
        args.append(text)
        proc = subprocess.Popen(
            args,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        with self._cv:
            self._proc = proc
        try:
            while proc.poll() is None:
                with self._cv:
                    if self._closed or self._purge_requested:
                        self._terminate_current()
                        break
                time.sleep(0.05)
            try:
                proc.wait(timeout=2)
            except Exception:  # noqa: BLE001
                proc.kill()
                proc.wait(timeout=1)
        finally:
            with self._cv:
                if self._proc is proc:
                    self._proc = None
        with self._cv:
            cancelled = self._closed or self._purge_requested
        if proc.returncode == 0 and not cancelled:
            with self._cv:
                self._spoken.append(text)
            return
        if proc.returncode not in (0, -15, 15) and not cancelled:
            error = ""
            try:
                error = (proc.stderr.read() or "").strip() if proc.stderr else ""
            except Exception:  # noqa: BLE001
                pass
            self._status(f"macOS 系统语音播报失败：{error or proc.returncode}")

    def _worker(self) -> None:
        try:
            self._initialize_voice()
        except Exception as exc:  # noqa: BLE001
            self.ready = False
            self._status(f"macOS 系统语音初始化失败：{exc}")
        try:
            while True:
                with self._cv:
                    while (
                        self._pending is None
                        and not self._purge_requested
                        and not self._closed
                    ):
                        self._cv.wait()
                    if self._closed:
                        break
                    if self._purge_requested:
                        self._purge_requested = False
                        purge_now = True
                        text = None
                    else:
                        purge_now = False
                        text = self._pending
                        self._pending = None
                if purge_now:
                    self._terminate_current()
                    continue
                if text is None or not self.ready:
                    continue
                try:
                    self._speak_text(text)
                except Exception as exc:  # noqa: BLE001
                    self._status(f"macOS 系统语音播报异常：{exc}")
        finally:
            self._terminate_current()

    def close(self) -> None:
        with self._cv:
            self._closed = True
            self._pending = None
            self._cv.notify_all()
        self._terminate_current()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)


def _empty_audio():
    import numpy as np

    return np.zeros(0, dtype="float32")


class EdgeNeuralTts:
    """Edge online neural TTS with interruptible, asynchronous playback.

    ``fetch_audio`` and ``play_audio`` are injectable for deterministic tests;
    production uses edge-tts + soundfile + sounddevice.
    """

    def __init__(
        self,
        settings: TtsSettings | None = None,
        on_status: Callable[[str], None] | None = None,
        *,
        enabled: bool = True,
        fallback_getter: Callable[[], TtsEngine | None] | None = None,
        fetch_audio=None,
        local_fetch_audio=None,
        play_audio=None,
        pause_gate: PlaybackGate | None = None,
        drain_after_play: bool = True,
        before_play: Callable[[], None] | None = None,
    ) -> None:
        self._settings = normalize_tts_settings(settings or TtsSettings())
        self.on_status = on_status
        self._enabled = bool(enabled)
        self._fallback_getter = fallback_getter
        self._fetch_audio = fetch_audio or self._default_fetch_audio
        self._local_fetch_audio = local_fetch_audio
        self._play_audio = play_audio or self._default_play_audio
        self._pause_gate = pause_gate
        self._drain_after_play = bool(drain_after_play)
        self._before_play = before_play
        self._cv = threading.Condition()
        self._pending: deque[str] = deque()
        self._prefetch: dict | None = None
        self._active = 0
        self._playback_log: deque[dict] = deque(maxlen=50)
        self._generation = 0
        self._finished_generation = 0
        self._closed = False
        self._spoken: list[str] = []
        self._started: list[str] = []
        self.ready = True
        self.last_error = ""
        self._thread = threading.Thread(
            target=self._worker, name="voice-ring-tts-edge", daemon=True
        )
        self._thread.start()

    @property
    def settings(self) -> TtsSettings:
        with self._cv:
            return self._settings

    @property
    def spoken(self) -> list[str]:
        with self._cv:
            return list(self._spoken)

    @property
    def started(self) -> list[str]:
        with self._cv:
            return list(self._started)

    @property
    def pending(self) -> str | None:
        with self._cv:
            return "".join(self._pending) if self._pending else None

    def _status(self, message: str) -> None:
        self.last_error = message
        if self.on_status is not None:
            try:
                self.on_status(message)
            except Exception:  # noqa: BLE001
                pass

    def update_settings(self, settings: TtsSettings) -> None:
        settings = normalize_tts_settings(settings)
        with self._cv:
            old = self._settings
            self._settings = settings
            if old.voice != settings.voice or old.rate != settings.rate:
                # Cancel current work so a voice change takes effect promptly.
                self._generation += 1
                self._pending.clear()
                self._prefetch = None
            self._cv.notify_all()

    def speak(self, text: str) -> None:
        value = (text or "").strip()
        if not value:
            return
        self.speak_sequence([value])

    def speak_sequence(self, texts) -> None:
        segments = [str(item).strip() for item in texts if str(item).strip()]
        if not segments:
            return
        with self._cv:
            if self._closed or not self._enabled:
                return
            self._pending = deque(segments)
            self._prefetch = None
            self._generation += 1
            self._cv.notify_all()

    @property
    def generation(self) -> int:
        with self._cv:
            return self._generation

    def has_work(self) -> bool:
        """True while any segment is queued, synthesizing, or playing."""
        with self._cv:
            return bool(self._active or self._pending or self._prefetch is not None)

    def append_sequence(self, texts, *, generation: int | None = None) -> bool:
        """Append more speech without interrupting the current segment.

        This is what lets a long fill keep talking across separately generated
        paragraphs: the new paragraph is synthesized by the next-segment
        prefetch while the previous one is still playing.
        """
        segments = [str(item).strip() for item in texts if str(item).strip()]
        if not segments:
            return False
        with self._cv:
            if self._closed or not self._enabled:
                return False
            if generation is not None and generation != self._generation:
                return False
            if self._active or self._pending or self._prefetch is not None:
                self._pending.extend(segments)
            else:
                self._pending = deque(segments)
                self._prefetch = None
                self._generation += 1
            current_generation = self._generation
            self._cv.notify_all()
            needs_prefetch = (
                self._active > 0
                and self._prefetch is None
                and bool(self._pending)
            )
            next_text = self._pending[0] if needs_prefetch else None
        if next_text:
            self._start_prefetch(next_text, current_generation)
        return True

    def speak_and_wait_finished(self, text: str, *, timeout_s: float = 60.0) -> bool:
        """Queue one utterance and block until its playback/failure completes.

        The dedicated welcome worker uses this so it can hold the playback gate
        for exactly the lifetime of the welcome phrase.
        """
        value = (text or "").strip()
        if not value:
            return False
        with self._cv:
            if self._closed or not self._enabled:
                return False
            self._pending = deque([value])
            self._prefetch = None
            self._generation += 1
            generation = self._generation
            self._cv.notify_all()
        deadline = time.monotonic() + max(0.05, float(timeout_s))
        with self._cv:
            while time.monotonic() < deadline:
                if self._finished_generation >= generation:
                    return True
                if self._generation != generation or self._closed:
                    return False
                self._cv.wait(0.05)
        return False

    def _is_off(self) -> bool:
        with self._cv:
            return self._closed or not self._enabled

    def prepare_audio(self, text: str):
        """Synthesize audio without starting playback or taking the gate."""
        value = (text or "").strip()
        if not value:
            return None
        with self._cv:
            if self._closed or not self._enabled:
                return None
            settings = self._settings
        if settings.provider == "local":
            if self._local_fetch_audio is None:
                raise RuntimeError("本地 VITS 模型未加载")
            fetch = self._local_fetch_audio
        else:
            fetch = self._fetch_audio
        audio, sample_rate = fetch(
            value,
            settings.voice,
            settings.rate,
            self._is_off,
        )
        if audio is None or len(audio) == 0:
            raise RuntimeError("没有返回音频")
        return audio, sample_rate

    def play_prepared_and_wait(self, text: str, audio, sample_rate: int) -> None:
        """Play audio already prepared by prepare_audio and wait for the end."""
        with self._cv:
            if self._closed or not self._enabled:
                return
        self._started.append(text)
        self._play_audio(audio, sample_rate, self._is_off)
        with self._cv:
            if not self._closed and self._enabled:
                self._spoken.append(text)

    def _wait_for_turn(self, generation: int) -> bool:
        if self._pause_gate is not None:
            if not self._pause_gate.wait(lambda: self._cancelled(generation)):
                return False
        return not self._cancelled(generation)

    def _next_prefetch_text(self, generation: int) -> str | None:
        with self._cv:
            if (
                self._closed
                or not self._enabled
                or generation != self._generation
                or not self._pending
            ):
                return None
            return self._pending[0]

    def _start_prefetch(self, text: str, generation: int) -> None:
        """Synthesize the next queued segment while the current one plays."""
        with self._cv:
            if self._closed or not self._enabled or generation != self._generation:
                return
            settings = self._settings
        future: Future = Future()

        def run() -> None:
            try:
                if settings.provider == "local":
                    if self._local_fetch_audio is None:
                        raise RuntimeError("本地 VITS 模型未加载")
                    fetch = self._local_fetch_audio
                else:
                    fetch = self._fetch_audio
                audio, sample_rate = fetch(
                    text,
                    settings.voice,
                    settings.rate,
                    lambda: self._cancelled(generation),
                )
                if self._cancelled(generation):
                    future.set_exception(RuntimeError("prefetch cancelled"))
                elif audio is None or len(audio) == 0:
                    future.set_exception(RuntimeError("没有返回音频"))
                else:
                    future.set_result((audio, sample_rate))
            except Exception as exc:  # noqa: BLE001
                future.set_exception(exc)

        with self._cv:
            if self._closed or not self._enabled or generation != self._generation:
                return
            self._prefetch = {
                "text": text,
                "generation": generation,
                "future": future,
            }
        threading.Thread(
            target=run,
            name="voice-ring-tts-prefetch",
            daemon=True,
        ).start()

    def interrupt(self) -> None:
        with self._cv:
            self._pending.clear()
            self._prefetch = None
            self._generation += 1
            self._cv.notify_all()

    def set_enabled(self, enabled: bool) -> None:
        with self._cv:
            self._enabled = bool(enabled)
            if not self._enabled:
                self._pending.clear()
                self._prefetch = None
                self._generation += 1
            self._cv.notify_all()

    def _cancelled(self, generation: int) -> bool:
        with self._cv:
            return (
                self._closed
                or not self._enabled
                or generation != self._generation
            )

    def _fallback(self, text: str) -> bool:
        if self._fallback_getter is None:
            return False
        try:
            fallback = self._fallback_getter()
        except Exception:  # noqa: BLE001
            return False
        if fallback is None:
            return False
        try:
            fallback.speak(text)
            return True
        except Exception:  # noqa: BLE001
            return False

    def _worker(self) -> None:
        while True:
            with self._cv:
                while not self._pending and not self._closed:
                    self._cv.wait()
                if self._closed:
                    return
                text = self._pending.popleft()
                generation = self._generation
                settings = self._settings
                enabled = self._enabled
            if text is None or not enabled:
                continue
            with self._cv:
                self._active += 1
            try:
                if not self._wait_for_turn(generation):
                    continue
                with self._cv:
                    prefetched = self._prefetch
                    if (
                        prefetched is not None
                        and prefetched.get("text") == text
                        and prefetched.get("generation") == generation
                    ):
                        self._prefetch = None
                    else:
                        prefetched = None
                if prefetched is not None:
                    audio, sample_rate = prefetched["future"].result()
                else:
                    if settings.provider == "local":
                        if self._local_fetch_audio is None:
                            raise RuntimeError("本地 VITS 模型未加载")
                        fetch = self._local_fetch_audio
                    else:
                        fetch = self._fetch_audio
                    audio, sample_rate = fetch(
                        text,
                        settings.voice,
                        settings.rate,
                        lambda g=generation: self._cancelled(g),
                    )
                if self._cancelled(generation):
                    continue
                if audio is None or len(audio) == 0:
                    raise RuntimeError("没有返回音频")
                if not self._wait_for_turn(generation):
                    continue
                next_text = self._next_prefetch_text(generation)
                if next_text:
                    self._start_prefetch(next_text, generation)
                if self._before_play is not None:
                    try:
                        self._before_play()
                    except Exception:  # noqa: BLE001
                        pass
                record = {
                    "text": text,
                    "started_at": time.time(),
                    "generation": generation,
                }
                with self._cv:
                    self._started.append(text)
                    self._playback_log.append(record)
                self._play_audio(
                    audio,
                    sample_rate,
                    lambda g=generation: self._cancelled(g),
                )
                completed = not self._cancelled(generation)
                with self._cv:
                    record["ended_at"] = time.time()
                    record["completed"] = completed
                    if completed and not self._closed and self._enabled:
                        self._spoken.append(text)
            except Exception as exc:  # noqa: BLE001
                if self._cancelled(generation):
                    continue
                label = "本地 VITS" if settings.provider == "local" else "Edge 神经语音"
                self._status(f"{label}失败，切换本机语音：{exc}")
                fallback_text = text
                if self._fallback_getter is not None:
                    with self._cv:
                        if generation != self._generation:
                            continue
                        remaining = list(self._pending)
                        self._pending.clear()
                        self._prefetch = None
                    if remaining:
                        # Use one provider for the rest of this utterance.  The
                        # old per-segment fallback could start SAPI while the
                        # Edge worker had already moved on to the next segment.
                        fallback_text = " ".join([text, *remaining])
                self._fallback(fallback_text)
            finally:
                with self._cv:
                    if self._active > 0:
                        self._active -= 1
                    if not self._pending and generation > self._finished_generation:
                        self._finished_generation = generation
                    self._cv.notify_all()

    def _default_fetch_audio(
        self,
        text: str,
        voice: str,
        rate: str,
        cancelled: Callable[[], bool],
    ):
        import edge_tts
        import numpy as np

        async def gather() -> bytes:
            communicate = edge_tts.Communicate(text, voice=voice, rate=rate)
            buffer = bytearray()
            async for chunk in communicate.stream():
                if cancelled():
                    break
                if chunk.get("type") == "audio":
                    buffer.extend(chunk["data"])
            return bytes(buffer)

        raw = asyncio.run(asyncio.wait_for(gather(), timeout=45.0))
        if cancelled():
            return _empty_audio(), 24000
        if not raw:
            raise RuntimeError("Edge TTS 未返回音频（请检查网络）")
        import soundfile as sf

        audio, sample_rate = sf.read(
            io.BytesIO(raw), dtype="float32", always_2d=True
        )
        if audio.ndim != 2 or audio.shape[1] == 0:
            raise RuntimeError("无法解码 Edge TTS 音频")
        audio = audio.mean(axis=1).astype(np.float32, copy=False)
        return audio, int(sample_rate)

    def _default_play_audio(
        self,
        audio,
        sample_rate: int,
        cancelled: Callable[[], bool],
    ) -> None:
        import numpy as np
        import sounddevice as sd

        if cancelled():
            return
        if self._pause_gate is not None and not self._pause_gate.wait(cancelled):
            return
        output_rate = int(sample_rate)
        try:
            default_output = sd.query_devices(kind="output")
            native_rate = int(round(float(default_output.get("default_samplerate") or 0)))
            if native_rate > 0:
                output_rate = native_rate
        except Exception:  # noqa: BLE001
            pass

        if output_rate != sample_rate and len(audio) > 1:
            n_out = max(1, int(round(len(audio) * output_rate / sample_rate)))
            positions = np.arange(n_out, dtype=np.float64) * sample_rate / output_rate
            positions = np.clip(positions, 0, len(audio) - 1)
            audio = np.interp(
                positions, np.arange(len(audio), dtype=np.float64), audio
            ).astype(np.float32)

        block = max(1, int(output_rate * 0.02))
        with sd.OutputStream(
            samplerate=output_rate, channels=1, dtype="float32"
        ) as stream:
            for start in range(0, len(audio), block):
                if self._pause_gate is not None and not self._pause_gate.wait(cancelled):
                    return
                if cancelled():
                    return
                stream.write(audio[start : start + block])
        if not self._drain_after_play:
            return
        with self._cv:
            more_segments = bool(self._pending)
        if more_segments:
            # The next queued segment (or its prefetched audio) follows
            # immediately; do not add an artificial pause between sentences.
            return
        # Let the PortAudio output buffer drain, but keep checking for a newer
        # reply so TTS interruption stays responsive.
        deadline = time.monotonic() + 0.35
        while time.monotonic() < deadline:
            if cancelled():
                return
            time.sleep(0.02)

    def close(self) -> None:
        with self._cv:
            self._closed = True
            self._pending.clear()
            self._prefetch = None
            self._generation += 1
            self._cv.notify_all()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)


class TtsRouter:
    """Stable TTS facade that can switch provider/voice at runtime."""

    def __init__(
        self,
        settings: TtsSettings | None = None,
        on_status: Callable[[str], None] | None = None,
        *,
        enabled: bool = True,
        edge_fetch_audio=None,
        local_fetch_audio=None,
        edge_play_audio=None,
        sapi_factory=None,
    ) -> None:
        if sapi_factory is None:
            sapi_factory = MacSayTts if sys.platform == "darwin" else WindowsSapiTts
        self._lock = threading.RLock()
        self._settings = normalize_tts_settings(settings or TtsSettings())
        self._enabled = bool(enabled)
        self._on_status = on_status
        self._provider = self._settings.provider
        self._sapi = sapi_factory(
            on_status=self._sapi_status, enabled=enabled
        )
        self._gate = PlaybackGate()
        self._edge = EdgeNeuralTts(
            self._settings,
            on_status=self._status,
            enabled=enabled,
            fallback_getter=self._edge_fallback,
            fetch_audio=edge_fetch_audio,
            local_fetch_audio=local_fetch_audio,
            play_audio=edge_play_audio,
            pause_gate=self._gate,
            # If SAPI fallback is still speaking from an earlier segment, stop it
            # immediately before Edge (or local VITS) takes over the output.
            before_play=self._sapi.purge,
        )
        # A long-lived welcome worker and a second interruptible worker keep
        # welcome audio separate from the ordinary latest-reply engine. The
        # normal engine is paused through _gate while this worker speaks.
        self._welcome_edge = EdgeNeuralTts(
            self._settings,
            on_status=self._status,
            enabled=enabled,
            fallback_getter=None,
            fetch_audio=edge_fetch_audio,
            local_fetch_audio=local_fetch_audio,
            play_audio=edge_play_audio,
            drain_after_play=False,
        )
        # Lowest-priority filler channel. It deliberately does not use the
        # playback gate: higher-priority speech simply cancels it instead of
        # waiting for it. All public priority paths call stop_warmup() first.
        self._warmup_edge = EdgeNeuralTts(
            self._settings,
            on_status=self._status,
            enabled=enabled,
            fallback_getter=None,
            fetch_audio=edge_fetch_audio,
            local_fetch_audio=local_fetch_audio,
            play_audio=edge_play_audio,
            drain_after_play=False,
        )
        self._welcome_queue: queue.Queue[str | None] = queue.Queue()
        self._welcome_pending = 0
        self._welcome_thread = threading.Thread(
            target=self._welcome_worker,
            name="voice-ring-tts-welcome",
            daemon=True,
        )
        self._welcome_thread.start()
        self.ready = True
        self._status(self._describe())

    @property
    def settings(self) -> TtsSettings:
        with self._lock:
            return self._settings

    @property
    def active_provider(self) -> str:
        with self._lock:
            return self._provider

    def _describe(self) -> str:
        if self._provider == "sapi":
            return tts_provider_label("sapi")
        if self._provider == "local":
            return "本地 VITS 神经语音（离线）"
        return f"Edge 神经语音 · {tts_voice_label(self._settings.voice)}（需联网）"

    def _status(self, message: str) -> None:
        if self._on_status is not None:
            try:
                self._on_status(message)
            except Exception:  # noqa: BLE001
                pass

    def _sapi_status(self, message: str) -> None:
        # SAPI is normally just a fallback; do not let its "ready" message
        # overwrite the status of the active Edge voice.
        with self._lock:
            provider = self._provider
        if provider == "sapi":
            self._status(message)

    def _edge_fallback(self) -> TtsEngine | None:
        with self._lock:
            # Edge and local both use the same interruptible worker.
            if self._provider not in ("edge", "local"):
                return None
        return self._sapi

    def speak(self, text: str) -> None:
        self._warmup_edge.interrupt()
        with self._lock:
            provider = self._provider
            enabled = self._enabled
        if not enabled:
            return
        if provider == "sapi":
            self._sapi.speak(text)
        else:
            self._edge.speak_sequence(split_tts_segments(text))

    def speak_after_current(self, text: str) -> None:
        """Queue speech after current playback instead of interrupting it.

        DSH final replies use this so they do not cut off a pre-action
        acknowledgement that is already playing. A new user voice command still
        goes through speak(), which intentionally interrupts old playback.
        """
        self._warmup_edge.interrupt()
        with self._lock:
            provider = self._provider
            enabled = self._enabled
        if not enabled:
            return
        if provider == "sapi":
            # Windows SAPI has no queue; keep interruptive behavior on fallback.
            self._sapi.speak(text)
        else:
            self._edge.append_sequence(split_tts_segments(text))

    def speak_welcome(self, text: str) -> bool:
        """Queue a highest-priority welcome interjection.

        The normal edge/local playback is held at a sample boundary while the
        dedicated welcome worker speaks, then resumes from where it stopped.
        SAPI cannot be paused sample-accurately, so welcome is currently limited
        to the interruptible Edge/local providers.
        """
        value = (text or "").strip()
        if not value:
            return False
        with self._lock:
            enabled = self._enabled
            provider = self._provider
            if not enabled or provider == "sapi":
                return False
            self._welcome_pending += 1
        self._warmup_edge.interrupt()
        self._sapi.purge()
        self._welcome_queue.put(value)
        return True

    def _welcome_worker(self) -> None:
        while True:
            text = self._welcome_queue.get()
            if text is None:
                return
            try:
                with self._lock:
                    enabled = self._enabled
                    provider = self._provider
                if not enabled or provider == "sapi":
                    continue
                # Prepare the interjection while the ordinary broadcast continues.
                # Only after the audio is ready do we hold the gate and interrupt.
                try:
                    prepared = self._welcome_edge.prepare_audio(text)
                except Exception as exc:  # noqa: BLE001
                    self._status(f"欢迎词合成失败：{exc}")
                    continue
                if prepared is None:
                    continue
                with self._lock:
                    enabled = self._enabled
                    provider = self._provider
                if not enabled or provider == "sapi":
                    continue
                audio, sample_rate = prepared
                self._gate.hold()
                try:
                    self._welcome_edge.play_prepared_and_wait(
                        text, audio, sample_rate
                    )
                except Exception as exc:  # noqa: BLE001
                    self._status(f"欢迎词播放失败：{exc}")
                finally:
                    self._gate.release()
            finally:
                with self._lock:
                    if self._welcome_pending > 0:
                        self._welcome_pending -= 1

    def speak_warmup(self, text: str) -> bool:
        """Queue a lowest-priority warm-up filler line.

        It uses the same interruptible Edge/local worker as ordinary replies
        (including segment prefetching), but refuses to start while any
        higher-priority speech is pending or playing. Higher-priority calls
        cancel it immediately.
        """
        value = (text or "").strip()
        if not value:
            return False
        with self._lock:
            enabled = self._enabled
            provider = self._provider
        if not enabled or provider == "sapi":
            return False
        if self.priority_busy():
            return False
        segments = split_tts_segments(value)
        if not segments:
            return False
        self._warmup_edge.speak_sequence(segments)
        return True

    def append_warmup(self, text: str, *, generation: int | None = None) -> bool:
        """Append the next warm-up paragraph without interrupting playback."""
        value = (text or "").strip()
        if not value:
            return False
        with self._lock:
            enabled = self._enabled
            provider = self._provider
        if not enabled or provider == "sapi":
            return False
        if self.priority_busy():
            return False
        segments = split_tts_segments(value)
        if not segments:
            return False
        return self._warmup_edge.append_sequence(segments, generation=generation)

    def stop_warmup(self) -> None:
        self._warmup_edge.interrupt()

    def stop_all(self) -> None:
        """Immediately silence assistant speech for open-mic Q&A."""
        self._edge.interrupt()
        self._warmup_edge.interrupt()
        self._welcome_edge.interrupt()
        self._sapi.purge()

    def warmup_busy(self) -> bool:
        return self._warmup_edge.has_work()

    @property
    def warmup_generation(self) -> int:
        return self._warmup_edge.generation

    def warmup_pending(self) -> str:
        return self._warmup_edge.pending or ""

    def priority_busy(self) -> bool:
        with self._lock:
            welcome_pending = self._welcome_pending
        return (
            self._edge.has_work()
            or welcome_pending > 0
            or self._gate.is_held()
        )

    def speak_and_wait_started(self, text: str, *, timeout_s: float = 6.0) -> bool:
        """Speak one utterance and wait until playback has actually started.

        DSH's voice bridge uses this for the low-latency pre-action
        acknowledgement: the user hears the acknowledgement begin, and the
        command is handed to DSH without waiting for the rest of its playback.
        """
        value = (text or "").strip()
        if not value:
            return False
        with self._lock:
            enabled = self._enabled
        if not enabled:
            return False
        edge_started_before = len(self._edge.started)
        sapi_spoken_before = len(self._sapi.spoken)
        self.speak(value)
        deadline = time.monotonic() + max(0.05, float(timeout_s))
        while time.monotonic() < deadline:
            with self._lock:
                enabled = self._enabled
            if not enabled:
                return False
            if value in self._edge.started[edge_started_before:]:
                return True
            if value in self._sapi.spoken[sapi_spoken_before:]:
                return True
            time.sleep(0.02)
        return False

    def speak_and_wait(self, text: str, *, timeout_s: float = 6.0) -> bool:
        """Speak one utterance and wait for the active engine to finish it.

        DSH's voice bridge uses this for the pre-action acknowledgement so that
        the acknowledgement is actually heard before the command is handed to
        DSH. Edge reports completion only after playback has finished. The
        Windows SAPI fallback reports the async Speak call earlier, so on that
        path the audio may still be draining. A timeout/failure returns False
        and must not block the caller forever.
        """
        value = (text or "").strip()
        if not value:
            return False
        with self._lock:
            enabled = self._enabled
        if not enabled:
            return False
        edge_before = len(self._edge.spoken)
        sapi_before = len(self._sapi.spoken)
        self.speak(value)
        deadline = time.monotonic() + max(0.05, float(timeout_s))
        while time.monotonic() < deadline:
            with self._lock:
                enabled = self._enabled
            if not enabled:
                return False
            if value in self._edge.spoken[edge_before:]:
                return True
            if value in self._sapi.spoken[sapi_before:]:
                return True
            time.sleep(0.02)
        return False

    def set_enabled(self, enabled: bool) -> None:
        with self._lock:
            self._enabled = bool(enabled)
        self._sapi.set_enabled(self._enabled)
        self._edge.set_enabled(self._enabled)
        self._welcome_edge.set_enabled(self._enabled)
        self._warmup_edge.set_enabled(self._enabled)

    def update_settings(self, settings: TtsSettings) -> None:
        settings = normalize_tts_settings(settings)
        with self._lock:
            old_provider = self._provider
            self._settings = settings
            self._provider = settings.provider
            provider_changed = old_provider != self._provider
        self._edge.update_settings(settings)
        self._welcome_edge.update_settings(settings)
        self._warmup_edge.update_settings(settings)
        if provider_changed:
            # Edge and local share the interruptible worker.
            self._edge.interrupt()
            self._warmup_edge.interrupt()
            if self._provider != "sapi":
                self._sapi.purge()
        self._status(self._describe())

    def diagnostics(self) -> dict:
        """Small read-only snapshot used by the DSH bridge for troubleshooting."""
        with self._lock:
            settings = self._settings
            provider = self._provider
            enabled = self._enabled
        edge = self._edge
        with edge._cv:
            edge_spoken = list(edge._spoken)
            edge_state = {
                "worker_alive": edge._thread.is_alive(),
                "closed": edge._closed,
                "pending": edge.pending,
                "last_error": edge.last_error,
                "spoken_count": len(edge_spoken),
                "last_spoken": edge_spoken[-1] if edge_spoken else "",
                "recent_playback": [
                    {
                        "text": str(item.get("text", ""))[:120],
                        "started_at": item.get("started_at"),
                        "ended_at": item.get("ended_at"),
                        "completed": item.get("completed"),
                    }
                    for item in list(edge._playback_log)[-12:]
                ],
            }
        sapi = self._sapi
        try:
            sapi_spoken = list(sapi.spoken)
        except Exception:  # noqa: BLE001
            sapi_spoken = []
        welcome = self._welcome_edge
        with welcome._cv:
            welcome_spoken = list(welcome._spoken)
            welcome_state = {
                "worker_alive": welcome._thread.is_alive(),
                "pending": welcome.pending,
                "last_error": welcome.last_error,
                "spoken_count": len(welcome_spoken),
                "last_spoken": welcome_spoken[-1] if welcome_spoken else "",
            }
        warmup = self._warmup_edge
        with warmup._cv:
            warmup_spoken = list(warmup._spoken)
            warmup_state = {
                "worker_alive": warmup._thread.is_alive(),
                "pending": warmup.pending,
                "busy": warmup.has_work(),
                "last_error": warmup.last_error,
                "spoken_count": len(warmup_spoken),
                "last_spoken": warmup_spoken[-1] if warmup_spoken else "",
            }
        return {
            "provider": provider,
            "enabled": enabled,
            "voice": settings.voice,
            "rate": settings.rate,
            "edge": edge_state,
            "sapi": {
                "last_error": getattr(sapi, "last_error", ""),
                "spoken_count": len(sapi_spoken),
                "last_spoken": sapi_spoken[-1] if sapi_spoken else "",
            },
            "welcome": welcome_state,
            "warmup": warmup_state,
        }

    def close(self) -> None:
        try:
            self._welcome_queue.put(None)
        except Exception:  # noqa: BLE001
            pass
        try:
            self._warmup_edge.close()
        except Exception:  # noqa: BLE001
            pass
        try:
            self._welcome_edge.close()
        except Exception:  # noqa: BLE001
            pass
        try:
            if self._welcome_thread.is_alive():
                self._welcome_thread.join(timeout=2.0)
        except Exception:  # noqa: BLE001
            pass
        try:
            self._edge.close()
        except Exception:  # noqa: BLE001
            pass
        try:
            self._sapi.close()
        except Exception:  # noqa: BLE001
            pass
        self._gate.close()


def split_tts_segments(text: str, max_chars: int = 120) -> list[str]:
    """Split a long broadcast into sentence-sized pieces for sequential TTS."""
    clean = re.sub(r"\s+", " ", (text or "").strip())
    if not clean:
        return []
    if len(clean) <= max_chars:
        return [clean]

    pieces = re.split(r"(?<=[。！？!?；;])", clean)
    segments: list[str] = []
    current = ""

    def flush() -> None:
        nonlocal current
        if current.strip():
            segments.append(current.strip())
        current = ""

    for raw_piece in pieces:
        piece = raw_piece.strip()
        while len(piece) > max_chars:
            flush()
            cut = max_chars
            for separator in ("，", ",", "、", "：", ":"):
                index = piece.rfind(separator, 0, max_chars)
                if index >= max_chars // 2:
                    cut = index + 1
                    break
            segments.append(piece[:cut].strip())
            piece = piece[cut:].strip()
        if not piece:
            continue
        if len(current) + len(piece) > max_chars:
            flush()
        current += piece
    flush()
    return [segment for segment in segments if segment]


def sanitize_for_tts(reply: str) -> str:
    text = remove_wake_words(reply or "")
    # DSH and model replies are usually Markdown. Code blocks are skipped
    # (reading source code aloud is unusable); lightweight markup is removed
    # while prose and short inline code labels remain audible.
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"`([^`\n]*)`", r"\1", text)
    text = re.sub(r"^\s{0,3}#{1,6}\s*", "", text, flags=re.M)
    text = re.sub(r"^\s*[-*+]\s+", "", text, flags=re.M)
    text = re.sub(r"^\s*>\s?", "", text, flags=re.M)
    text = re.sub(r"\*\*|__", "", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = text.replace("|", " ")
    text = text.lstrip(" \t\r\n，,。.！!？?、；;：:　")
    text = re.sub(r"\s+", " ", text).strip()
    return text


class ReplyAnnouncer:
    """Speak a model reply asynchronously; never blocks the model loop."""

    def __init__(self, tts: TtsEngine, events, enabled: bool = True) -> None:
        self.tts = tts
        self.events = events
        self.enabled = bool(enabled)
        self.last_speech = ""

    def _announce(self, reply: str, *, interrupt: bool) -> str:
        if not self.enabled:
            return ""
        speech = sanitize_for_tts(reply)
        if not speech:
            self.events.emit("log", "TTS：模型回复为空或仅含唤醒词，不播报")
            return ""
        self.last_speech = speech
        self.events.emit("tts", speech)
        try:
            if interrupt:
                self.tts.speak(speech)
            else:
                speak_after = getattr(self.tts, "speak_after_current", None)
                if callable(speak_after):
                    speak_after(speech)
                else:
                    self.tts.speak(speech)
        except Exception as exc:  # noqa: BLE001 - TTS must not block the loop
            self.events.emit("log", f"TTS 提交异常（不影响对话）：{exc}")
        return speech

    def announce_reply(self, reply: str) -> str:
        return self._announce(reply, interrupt=True)

    def announce_reply_after_current(self, reply: str) -> str:
        """Speak a DSH final reply after the current acknowledgement finishes."""
        return self._announce(reply, interrupt=False)

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = bool(enabled)
        try:
            self.tts.set_enabled(self.enabled)
        except Exception:  # noqa: BLE001
            pass

    def close(self) -> None:
        try:
            self.tts.close()
        except Exception:  # noqa: BLE001
            pass
