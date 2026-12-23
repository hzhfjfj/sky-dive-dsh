"""A real circular buffer of VAD chunks.

Capacity is fixed. On overflow the oldest slot is overwritten and the head
moves forward; the buffer is never cleared by recognition decisions. Only
start/stop (engine lifecycle) calls reset().
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

from .. import config


@dataclass(frozen=True)
class Chunk:
    seq: int
    pcm: bytes
    end_time_ms: float


class ChunkRing:
    def __init__(
        self,
        max_chunks: int = config.RING_MAX_CHUNKS,
        max_audio_bytes: int = config.RING_MAX_AUDIO_MS * config.BYTES_PER_MS,
    ) -> None:
        if max_chunks <= 0:
            raise ValueError("max_chunks must be positive")
        self.max_chunks = int(max_chunks)
        self.max_audio_bytes = int(max_audio_bytes)
        self._slots: list[Chunk | None] = [None] * self.max_chunks
        self._head = 0
        self._count = 0
        self._audio_bytes = 0

    def reset(self) -> None:
        self._slots = [None] * self.max_chunks
        self._head = 0
        self._count = 0
        self._audio_bytes = 0

    def __len__(self) -> int:
        return self._count

    @property
    def audio_bytes(self) -> int:
        return self._audio_bytes

    @property
    def oldest(self) -> Chunk | None:
        return self._slots[self._head] if self._count else None

    @property
    def newest(self) -> Chunk | None:
        if not self._count:
            return None
        return self._slots[(self._head + self._count - 1) % self.max_chunks]

    def append(self, chunk: Chunk) -> list[Chunk]:
        """Insert at the tail; return evicted chunks oldest-first."""
        evicted: list[Chunk] = []
        if self._count == self.max_chunks:
            oldest = self._slots[self._head]
            if oldest is not None:
                evicted.append(oldest)
                self._audio_bytes -= len(oldest.pcm)
            self._slots[self._head] = chunk
            self._head = (self._head + 1) % self.max_chunks
            self._audio_bytes += len(chunk.pcm)
        else:
            tail = (self._head + self._count) % self.max_chunks
            self._slots[tail] = chunk
            self._count += 1
            self._audio_bytes += len(chunk.pcm)

        while self._count > 1 and self._audio_bytes > self.max_audio_bytes:
            oldest = self._slots[self._head]
            if oldest is None:
                break
            evicted.append(oldest)
            self._audio_bytes -= len(oldest.pcm)
            self._slots[self._head] = None
            self._head = (self._head + 1) % self.max_chunks
            self._count -= 1
        return evicted

    def iter_from(self, start_seq: int) -> Iterator[Chunk]:
        for i in range(self._count):
            chunk = self._slots[(self._head + i) % self.max_chunks]
            if chunk is not None and chunk.seq >= start_seq:
                yield chunk

    def iter_reverse(self, min_seq: int) -> Iterator[Chunk]:
        for i in range(self._count - 1, -1, -1):
            chunk = self._slots[(self._head + i) % self.max_chunks]
            if chunk is not None and chunk.seq >= min_seq:
                yield chunk

    def __iter__(self) -> Iterator[Chunk]:
        return self.iter_from(-1)
