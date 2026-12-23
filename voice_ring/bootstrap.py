"""Build all runtime adapters for the desktop application."""

from __future__ import annotations

from typing import Callable

from .audio.noise_gate import BackgroundLibrary
from .audio.runtime import AudioRuntime
from .audio.speech import SileroSpeechDetector
from .asr.sherpa import SherpaParaformer
from .config import AppPaths
from .conversation.client import (
    ModelClient,
    ModelSettings,
    create_model_client,
)
from .conversation.manager import ConversationManager
from .core.scheduler import MonotonicClock, ThreadTimerScheduler
from .events import EventBus
from .feedback.local_tts import LocalVitsSynth
from .feedback.tts import TtsRouter, TtsSettings
from .settings import default_model_settings


def build_runtime(
    paths: AppPaths,
    events: EventBus,
    *,
    model_settings: ModelSettings | None = None,
    tts_settings: TtsSettings | None = None,
    tts_enabled: bool = True,
    enable_noise_filter: bool = True,
    num_threads: int = 4,
    client_factory: Callable[[ModelSettings], ModelClient] = create_model_client,
) -> AudioRuntime:
    """Initialize the real models and return a started-idle AudioRuntime.

    Raises RuntimeError if the offline ASR model cannot be loaded. Silero VAD
    or TTS failures are non-fatal (fail-open / dialogue continues).
    """
    paths.data_dir.mkdir(parents=True, exist_ok=True)
    model = model_settings or default_model_settings()

    events.emit("log", "正在加载离线识别模型（Paraformer-small）…")
    asr = SherpaParaformer(paths.asr_model, paths.asr_tokens, num_threads=num_threads)
    if not asr.initialize():
        raise RuntimeError(asr.last_error or "离线识别模型初始化失败")
    events.emit("log", "离线识别器已就绪")

    events.emit("log", "正在加载人声检测模型（Silero VAD）…")
    speech = SileroSpeechDetector(paths.vad_model)
    if speech.initialize():
        events.emit("log", "人声检测器已就绪")
    else:
        events.emit("log", speech.last_error + "；按 fail-open 继续")

    library = BackgroundLibrary(paths.noise_dir)
    noise_error = library.take_error()
    if noise_error:
        events.emit("log", "环境音库提示：" + noise_error)

    local_tts_dir = (
        paths.data_dir / "models" / "tts" / "vits-icefall-zh-aishell3"
    )
    local_synth = None
    if (local_tts_dir / "model.onnx").is_file():
        events.emit("log", "正在加载本地 VITS 语音模型…")
        local_synth = LocalVitsSynth(local_tts_dir, num_threads=4)
        if local_synth.ready:
            events.emit("log", "本地 VITS 语音模型已就绪")
        else:
            events.emit("log", local_synth.last_error)
    else:
        events.emit(
            "log",
            f"本地 VITS 模型不存在（{local_tts_dir}），本地 TTS 将回退 SAPI",
        )

    tts = TtsRouter(
        tts_settings or TtsSettings(),
        on_status=lambda message: events.emit("tts_status", message),
        enabled=tts_enabled,
        local_fetch_audio=(
            local_synth.fetch
            if local_synth is not None and local_synth.ready
            else None
        ),
    )
    conversation = ConversationManager(
        model,
        tts,
        events,
        tts_enabled=tts_enabled,
        client_factory=client_factory,
    )

    runtime = AudioRuntime(
        asr=asr,
        scheduler=ThreadTimerScheduler(),
        events=events,
        conversation=conversation,
        library=library,
        speech_detector=speech,
        clock=MonotonicClock(),
        enable_noise_filter=enable_noise_filter,
    )
    events.emit("log", f"模型接口：{model.provider} / {model.model} / {model.base_url}")
    events.emit("log", runtime.noise_description())
    return runtime
