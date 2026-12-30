from __future__ import annotations

import threading
import time

import numpy as np

from voice_ring.feedback.local_tts import local_speakable
from voice_ring.feedback.tts import (
    DEFAULT_EDGE_VOICE,
    EdgeNeuralTts,
    PlaybackGate,
    TtsRouter,
    TtsSettings,
    normalize_tts_settings,
    split_tts_segments,
)

from conftest import wait_until


class FakeSapi:
    def __init__(self, on_status=None, *, enabled=True, **kwargs):
        self.on_status = on_status
        self.enabled = bool(enabled)
        self.spoken = []
        self.purged = 0
        self.closed = False

    def speak(self, text):
        if self.enabled and text:
            self.spoken.append(text)

    def set_enabled(self, enabled):
        self.enabled = bool(enabled)

    def purge(self):
        self.purged += 1

    def close(self):
        self.closed = True


class FakeFallback:
    def __init__(self):
        self.spoken = []

    def speak(self, text):
        self.spoken.append(text)

    def set_enabled(self, enabled):
        return None

    def close(self):
        return None


def test_tts_settings_default_is_edge_neural():
    settings = TtsSettings()
    assert settings.provider == "edge"
    assert settings.voice == DEFAULT_EDGE_VOICE
    assert normalize_tts_settings(TtsSettings(provider="bogus", voice="", rate="bad")).provider == "edge"
    assert normalize_tts_settings(TtsSettings(provider="SAPI")).provider == "sapi"
    assert normalize_tts_settings(TtsSettings(provider="local")).provider == "local"


def test_local_tts_letter_names_are_pronounceable():
    assert local_speakable("打开 UG") == "打开 优 吉"
    assert local_speakable("ASR") == "诶 艾斯 阿"


def test_edge_neural_tts_plays_neural_audio_asynchronously():
    played: list[tuple[float, int]] = []
    statuses: list[str] = []

    def fetch(text, voice, rate, cancelled):
        return np.array([0.25, -0.25], dtype=np.float32), 24000

    def play(audio, sample_rate, cancelled):
        played.append((float(audio[0]), sample_rate))

    tts = EdgeNeuralTts(
        TtsSettings(), on_status=statuses.append, fetch_audio=fetch, play_audio=play
    )
    try:
        tts.speak("你好")
        assert wait_until(lambda: played)
        assert played == [(0.25, 24000)]
        assert tts.spoken == ["你好"]
    finally:
        tts.close()


def test_playback_gate_holds_and_resumes():
    gate = PlaybackGate()
    resumed = threading.Event()
    gate.hold()
    thread = threading.Thread(target=lambda: (gate.wait(), resumed.set()))
    thread.start()
    assert not resumed.wait(0.1)
    gate.release()
    assert resumed.wait(1.0)
    thread.join(1.0)
    assert not thread.is_alive()


def test_split_tts_segments_keeps_text_and_length_bounds():
    text = "第一句话说明真实情况。第二句话补充操作步骤！第三句话提醒注意事项？" * 4
    segments = split_tts_segments(text, max_chars=25)
    assert len(segments) > 1
    assert "".join(segments) == text
    assert all(len(segment) <= 25 for segment in segments)


def test_edge_tts_plays_queued_segments_in_order():
    played: list[float] = []
    tts = EdgeNeuralTts(
        TtsSettings(),
        fetch_audio=lambda text, voice, rate, cancelled: (np.array([float(len(text))], dtype=np.float32), 24000),
        play_audio=lambda audio, sample_rate, cancelled: played.append(float(audio[0])),
    )
    try:
        tts.speak_sequence(["第一段", "第二段", "第三段"])
        assert wait_until(lambda: len(played) == 3)
        assert played == [3.0, 3.0, 3.0]
        assert tts.spoken == ["第一段", "第二段", "第三段"]
    finally:
        tts.close()


def test_router_splits_long_reply_into_sequential_segments():
    requested: list[str] = []
    long_text = "第一句话说明真实情况。第二句话补充操作步骤！" * 8
    expected = split_tts_segments(long_text)
    assert len(expected) > 1

    def fetch(text, voice, rate, cancelled):
        requested.append(text)
        return np.array([0.1], dtype=np.float32), 24000

    router = TtsRouter(
        TtsSettings(),
        sapi_factory=FakeSapi,
        edge_fetch_audio=fetch,
        edge_play_audio=lambda audio, sample_rate, cancelled: None,
    )
    try:
        router.speak(long_text)
        assert wait_until(
            lambda: router.diagnostics()["edge"]["spoken_count"] == len(expected)
        )
        assert requested == expected
        assert router.diagnostics()["edge"]["last_spoken"] == expected[-1]
    finally:
        router.close()


def test_edge_tts_prefetches_next_segment_during_playback():
    prefetch_started = threading.Event()
    release_prefetch = threading.Event()
    play_started = threading.Event()
    release_play = threading.Event()
    fetched: list[str] = []

    def fetch(text, voice, rate, cancelled):
        fetched.append(text)
        if text == "第二段":
            prefetch_started.set()
            release_prefetch.wait(3.0)
        return np.array([1.0 if text == "第一段" else 2.0], dtype=np.float32), 24000

    def play(audio, sample_rate, cancelled):
        if float(audio[0]) == 1.0:
            play_started.set()
            release_play.wait(3.0)

    tts = EdgeNeuralTts(
        TtsSettings(),
        fetch_audio=fetch,
        play_audio=play,
    )
    try:
        tts.speak_sequence(["第一段", "第二段"])
        assert play_started.wait(2.0)
        assert prefetch_started.wait(2.0)
        release_prefetch.set()
        release_play.set()
        assert wait_until(lambda: tts.spoken == ["第一段", "第二段"])
        assert fetched == ["第一段", "第二段"]
    finally:
        release_prefetch.set()
        release_play.set()
        tts.close()


def test_edge_tts_prefetch_does_not_wait_for_first_segment_playback():
    # Regression for the pipeline: the second synthesis must begin before the
    # first playback ends, otherwise long broadcasts pause after every sentence.
    first_play_started = threading.Event()
    second_fetch_started = threading.Event()
    release_play = threading.Event()

    def fetch(text, voice, rate, cancelled):
        if text == "第二段":
            second_fetch_started.set()
        return np.array([1.0 if text == "第一段" else 2.0], dtype=np.float32), 24000

    def play(audio, sample_rate, cancelled):
        if float(audio[0]) == 1.0:
            first_play_started.set()
            release_play.wait(3.0)

    tts = EdgeNeuralTts(
        TtsSettings(),
        fetch_audio=fetch,
        play_audio=play,
    )
    try:
        tts.speak_sequence(["第一段", "第二段"])
        assert first_play_started.wait(2.0)
        assert second_fetch_started.wait(2.0)
    finally:
        release_play.set()
        tts.close()


def test_edge_tts_waits_for_playback_gate_before_speaking():
    gate = PlaybackGate()
    played: list[str] = []
    gate.hold()
    tts = EdgeNeuralTts(
        TtsSettings(),
        fetch_audio=lambda text, voice, rate, cancelled: (np.array([0.1], dtype=np.float32), 24000),
        play_audio=lambda audio, sample_rate, cancelled: played.append("played"),
        pause_gate=gate,
    )
    try:
        tts.speak("普通播报")
        time.sleep(0.1)
        assert played == []
        gate.release()
        assert wait_until(lambda: played == ["played"])
        assert tts.spoken == ["普通播报"]
    finally:
        gate.release()
        tts.close()


def test_router_prepares_welcome_audio_before_pausing_normal_speech():
    prefetch_started = threading.Event()
    allow_prefetch = threading.Event()
    welcome_played: list[str] = []
    router = TtsRouter(
        TtsSettings(),
        sapi_factory=FakeSapi,
        edge_fetch_audio=lambda text, voice, rate, cancelled: (np.array([0.2], dtype=np.float32), 24000),
        edge_play_audio=lambda audio, sample_rate, cancelled: None,
    )

    def fake_prepare(text):
        prefetch_started.set()
        assert allow_prefetch.wait(3.0)
        return np.array([0.2], dtype=np.float32), 24000

    router._welcome_edge.prepare_audio = fake_prepare
    router._welcome_edge.play_prepared_and_wait = (
        lambda text, audio, sample_rate: welcome_played.append(text)
    )
    try:
        assert router.speak_welcome("欢迎英来到直播间")
        assert prefetch_started.wait(2.0)
        assert not router._gate.is_held()
        allow_prefetch.set()
        assert wait_until(lambda: welcome_played == ["欢迎英来到直播间"])
    finally:
        allow_prefetch.set()
        router.close()


def test_router_queues_and_completes_a_welcome_phrase():
    router = TtsRouter(
        TtsSettings(),
        sapi_factory=FakeSapi,
        edge_fetch_audio=lambda text, voice, rate, cancelled: (np.array([0.2], dtype=np.float32), 24000),
        edge_play_audio=lambda audio, sample_rate, cancelled: None,
    )
    try:
        assert router.speak_welcome("欢迎英来到直播间，点点关注不迷路。")
        assert wait_until(
            lambda: router.diagnostics()["welcome"]["last_spoken"]
            == "欢迎英来到直播间，点点关注不迷路。"
        )
    finally:
        router.close()


def test_edge_neural_tts_new_reply_discards_old_synthesis():
    first_started = threading.Event()
    release = threading.Event()
    played: list[float] = []

    def fetch(text, voice, rate, cancelled):
        if text == "第一段":
            first_started.set()
            release.wait(2)
            return np.array([1.0], dtype=np.float32), 24000
        return np.array([2.0], dtype=np.float32), 24000

    def play(audio, sample_rate, cancelled):
        played.append(float(audio[0]))

    tts = EdgeNeuralTts(
        TtsSettings(), fetch_audio=fetch, play_audio=play
    )
    try:
        tts.speak("第一段")
        assert first_started.wait(2)
        tts.speak("第二段")
        release.set()
        assert wait_until(lambda: played == [2.0])
        assert tts.spoken == ["第二段"]
    finally:
        tts.close()


def test_edge_neural_tts_new_reply_interrupts_playback():
    first_playing = threading.Event()
    played: list[tuple[float, bool]] = []

    def fetch(text, voice, rate, cancelled):
        return np.array([1.0 if text == "第一段" else 2.0], dtype=np.float32), 24000

    def play(audio, sample_rate, cancelled):
        if audio[0] == 1.0:
            first_playing.set()
            deadline = time.monotonic() + 2.0
            while not cancelled() and time.monotonic() < deadline:
                time.sleep(0.005)
        played.append((float(audio[0]), cancelled()))

    tts = EdgeNeuralTts(
        TtsSettings(), fetch_audio=fetch, play_audio=play
    )
    try:
        tts.speak("第一段")
        assert first_playing.wait(2)
        tts.speak("第二段")
        assert wait_until(lambda: len(played) == 2)
        assert played[0] == (1.0, True)
        assert played[1] == (2.0, False)
    finally:
        tts.close()


def test_edge_failure_falls_back_the_remaining_segments_to_sapi():
    fallback = FakeFallback()
    requested = []

    def fetch(text, voice, rate, cancelled):
        requested.append(text)
        raise RuntimeError("network down")

    tts = EdgeNeuralTts(
        TtsSettings(),
        fallback_getter=lambda: fallback,
        fetch_audio=fetch,
        play_audio=lambda audio, sr, cancelled: None,
    )
    try:
        tts.speak_sequence(["第一段。", "第二段。"])
        assert wait_until(lambda: fallback.spoken)
        assert fallback.spoken == ["第一段。 第二段。"]
        assert requested == ["第一段。"]
    finally:
        tts.close()


def test_edge_tts_runs_before_play_hook_for_each_segment():
    hooks = []
    tts = EdgeNeuralTts(
        TtsSettings(),
        fetch_audio=lambda text, voice, rate, cancelled: (
            np.array([0.5], dtype=np.float32),
            24000,
        ),
        play_audio=lambda audio, sr, cancelled: None,
        before_play=lambda: hooks.append(True),
    )
    try:
        tts.speak_sequence(["第一段。", "第二段。"])
        assert wait_until(lambda: len(hooks) == 2)
    finally:
        tts.close()


def test_edge_neural_tts_failure_falls_back_to_sapi():
    fallback = FakeFallback()
    statuses: list[str] = []

    def fetch(text, voice, rate, cancelled):
        raise RuntimeError("network down")

    tts = EdgeNeuralTts(
        TtsSettings(),
        on_status=statuses.append,
        fallback_getter=lambda: fallback,
        fetch_audio=fetch,
        play_audio=lambda audio, sr, cancelled: None,
    )
    try:
        tts.speak("需要回退的回复")
        assert wait_until(lambda: fallback.spoken == ["需要回退的回复"])
        assert any("失败" in status and "本机语音" in status for status in statuses)
    finally:
        tts.close()


def test_router_switches_engine_voice_and_rate_live():
    statuses: list[str] = []
    seen: list[tuple[str, str, str]] = []
    played: list[float] = []

    def fetch(text, voice, rate, cancelled):
        seen.append((text, voice, rate))
        return np.array([0.5], dtype=np.float32), 24000

    def play(audio, sample_rate, cancelled):
        played.append(float(audio[0]))

    router = TtsRouter(
        TtsSettings(provider="edge"),
        on_status=statuses.append,
        edge_fetch_audio=fetch,
        edge_play_audio=play,
        sapi_factory=FakeSapi,
    )
    sapi = router._sapi
    try:
        router.update_settings(
            TtsSettings(
                provider="edge", voice="zh-CN-YunxiNeural", rate="+10%"
            )
        )
        router.speak("你好")
        assert wait_until(lambda: played)
        assert seen[-1] == ("你好", "zh-CN-YunxiNeural", "+10%")
        assert sapi.spoken == []
        # Edge playback takes over from any possible SAPI fallback.
        assert sapi.purged >= 1
        purged_before_sapi = sapi.purged

        # Switching to SAPI must route subsequent replies to SAPI and use its
        # offline voice; switching back purges it.
        router.update_settings(TtsSettings(provider="sapi"))
        router.speak("离线回复")
        assert sapi.spoken == ["离线回复"]
        assert sapi.purged == purged_before_sapi
        router.update_settings(TtsSettings(provider="edge"))
        assert sapi.purged == purged_before_sapi + 1
        assert any(
            "SAPI" in status or "系统语音" in status for status in statuses
        )
    finally:
        router.close()
    assert sapi.closed is True


def test_router_routes_local_provider_without_calling_edge():
    seen = []
    played = []

    def edge_fetch(*args, **kwargs):
        raise AssertionError("Edge fetch must not be used for local provider")

    def local_fetch(text, voice, rate, cancelled):
        seen.append((text, rate))
        return np.array([0.5], dtype=np.float32), 8000

    def play(audio, sample_rate, cancelled):
        played.append((float(audio[0]), sample_rate))

    router = TtsRouter(
        TtsSettings(provider="local"),
        edge_fetch_audio=edge_fetch,
        local_fetch_audio=local_fetch,
        edge_play_audio=play,
        sapi_factory=FakeSapi,
    )
    try:
        router.speak("你好")
        assert wait_until(lambda: played == [(0.5, 8000)])
        assert seen == [("你好", "+0%")]
        assert router.active_provider == "local"
        assert router._sapi.spoken == []
    finally:
        router.close()


def test_router_speak_after_current_appends_without_interrupting():
    class Edge:
        def __init__(self):
            self.appended: list[str] = []
            self.interrupted = 0

        def append_sequence(self, segments):
            self.appended.extend(segments)
            return True

        def speak_sequence(self, segments):
            raise AssertionError("speak_sequence must not be used for queued speech")

        def interrupt(self):
            self.interrupted += 1

    class Warmup:
        def __init__(self):
            self.interrupted = 0

        def interrupt(self):
            self.interrupted += 1

    router = object.__new__(TtsRouter)
    router._lock = threading.RLock()
    router._provider = "edge"
    router._enabled = True
    edge = Edge()
    warmup = Warmup()
    router._edge = edge
    router._warmup_edge = warmup

    router.speak_after_current("测试回复")
    assert edge.appended == ["测试回复"]
    assert warmup.interrupted == 1


def test_router_speak_and_wait_started_returns_at_playback_start():
    started = threading.Event()
    release = threading.Event()
    finished: list[bool] = []

    def fetch(text, voice, rate, cancelled):
        return np.array([0.5], dtype=np.float32), 24000

    def play(audio, sample_rate, cancelled):
        started.set()
        release.wait(2)

    router = TtsRouter(
        TtsSettings(provider="edge"),
        edge_fetch_audio=fetch,
        edge_play_audio=play,
        sapi_factory=FakeSapi,
    )
    worker = threading.Thread(
        target=lambda: finished.append(
            router.speak_and_wait_started("好的", timeout_s=3)
        ),
        daemon=True,
    )
    try:
        worker.start()
        assert started.wait(2)
        worker.join(2)
        assert finished == [True]
        assert router._edge.started == ["好的"]
    finally:
        release.set()
        router.close()


def test_router_speak_and_wait_waits_for_edge_playback():
    started = threading.Event()
    release = threading.Event()
    finished: list[bool] = []

    def fetch(text, voice, rate, cancelled):
        return np.array([0.5], dtype=np.float32), 24000

    def play(audio, sample_rate, cancelled):
        started.set()
        release.wait(2)
        cancelled()

    router = TtsRouter(
        TtsSettings(provider="edge"),
        edge_fetch_audio=fetch,
        edge_play_audio=play,
        sapi_factory=FakeSapi,
    )
    worker = threading.Thread(
        target=lambda: finished.append(router.speak_and_wait("好的", timeout_s=3)),
        daemon=True,
    )
    try:
        worker.start()
        assert started.wait(2)
        time.sleep(0.1)
        assert finished == []  # still playing: DSH must not be called yet
        release.set()
        worker.join(2)
        assert finished == [True]
    finally:
        release.set()
        router.close()
