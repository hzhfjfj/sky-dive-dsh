"""Monotonic clock and timer abstraction."""

from __future__ import annotations

import threading
import time
from typing import Callable, Protocol


class Clock(Protocol):
    def now_ms(self) -> float:
        ...


class MonotonicClock:
    def now_ms(self) -> float:
        return time.monotonic() * 1000.0


class TimerScheduler(Protocol):
    def schedule(self, delay_ms: float, callback: Callable[[], None]) -> None:
        ...


class ThreadTimerScheduler:
    """One-shot daemon timers. Generation checks make stale timers harmless."""

    def schedule(self, delay_ms: float, callback: Callable[[], None]) -> None:
        timer = threading.Timer(max(0.0, delay_ms) / 1000.0, callback)
        timer.daemon = True
        timer.start()


def wall_clock_ms() -> float:
    """Wall-clock time for display only, never for dedupe/validity decisions."""
    return time.time() * 1000.0
