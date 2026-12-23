from __future__ import annotations

import heapq
import os
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Pytest's built-in tmp_path creates 0700 directories that can be unusable
# under restricted Windows sandbox tokens. Tests only need isolated writable
# directories, so create them with normal inherited ACLs under the project.
_SAFE_TMP_ROOT = ROOT / ".pytest_runs" / f"run-{os.getpid()}-{int(time.time() * 1000)}"
_SAFE_TMP_COUNTER = 0


@pytest.fixture
def tmp_path(request):
    global _SAFE_TMP_COUNTER
    _SAFE_TMP_COUNTER += 1
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", request.node.name)[:48]
    path = _SAFE_TMP_ROOT / f"{_SAFE_TMP_COUNTER:03d}-{safe_name}"
    os.makedirs(path, exist_ok=True)
    return path

from voice_ring.config import EngineConfig  # noqa: E402
from voice_ring.core.engine import VoiceEngine  # noqa: E402
from voice_ring.events import ListEventSink  # noqa: E402


class ManualClock:
    def __init__(self, start_ms: float = 0.0) -> None:
        self.now = float(start_ms)

    def now_ms(self) -> float:
        return self.now

    def advance(self, ms: float) -> None:
        self.now += float(ms)


class ManualScheduler:
    def __init__(self, clock: ManualClock) -> None:
        self.clock = clock
        self._timers: list[tuple[float, int, object]] = []
        self._seq = 0

    def schedule(self, delay_ms: float, callback) -> None:
        self._seq += 1
        heapq.heappush(
            self._timers,
            (self.clock.now_ms() + float(delay_ms), self._seq, callback),
        )

    @property
    def pending_count(self) -> int:
        return len(self._timers)

    def advance(self, ms: float) -> None:
        target = self.clock.now_ms() + float(ms)
        while self._timers and self._timers[0][0] <= target:
            due, _, callback = heapq.heappop(self._timers)
            self.clock.now = max(self.clock.now, due)
            callback()
        self.clock.now = target


class MapAsr:
    def __init__(self, texts: dict[bytes, str]) -> None:
        self.texts = dict(texts)
        self.calls: list[bytes] = []

    def transcribe(self, pcm: bytes) -> str:
        self.calls.append(pcm)
        return self.texts.get(pcm, "")


class RecordingTts:
    def __init__(self, fail: bool = False) -> None:
        self.spoken: list[str] = []
        self.fail = fail
        self.enabled = True

    def speak(self, text: str) -> None:
        if self.fail:
            raise RuntimeError("tts unavailable")
        if self.enabled:
            self.spoken.append(text)

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = enabled

    def close(self) -> None:
        return None


def make_engine(
    texts: dict[bytes, str] | None = None,
    *,
    config: EngineConfig | None = None,
):
    clock = ManualClock()
    scheduler = ManualScheduler(clock)
    events = ListEventSink()
    asr = MapAsr(texts or {})
    delivered: list[str] = []
    engine = VoiceEngine(
        asr,
        scheduler,
        clock=clock,
        events=events,
        config=config,
        on_user_text=delivered.append,
    )
    return SimpleNamespace(
        engine=engine,
        clock=clock,
        scheduler=scheduler,
        events=events,
        asr=asr,
        delivered=delivered,
    )


def wait_until(predicate, timeout: float = 3.0, interval: float = 0.01) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return bool(predicate())


@pytest.fixture
def engine_factory():
    return make_engine
