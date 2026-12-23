"""Thread-safe UI event transport.

Worker threads never touch Qt widgets directly. They emit plain dataclass
events into a queue; the GUI drains it from a QTimer.
"""

from __future__ import annotations

import queue
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class UiEvent:
    kind: str
    message: str = ""
    data: dict[str, Any] = field(default_factory=dict)


class EventBus:
    def __init__(self) -> None:
        self._q: queue.Queue[UiEvent] = queue.Queue()

    def emit(self, kind: str, message: str = "", **data: Any) -> None:
        self._q.put(UiEvent(kind=kind, message=message, data=data))

    def drain(self) -> list[UiEvent]:
        result: list[UiEvent] = []
        while True:
            try:
                result.append(self._q.get_nowait())
            except queue.Empty:
                return result

    def clear(self) -> None:
        while True:
            try:
                self._q.get_nowait()
            except queue.Empty:
                return


class ListEventSink:
    """In-memory event sink for tests and CLI smoke runs."""

    def __init__(self) -> None:
        self.events: list[UiEvent] = []

    def emit(self, kind: str, message: str = "", **data: Any) -> None:
        self.events.append(UiEvent(kind=kind, message=message, data=data))

    def of_kind(self, kind: str) -> list[UiEvent]:
        return [e for e in self.events if e.kind == kind]
