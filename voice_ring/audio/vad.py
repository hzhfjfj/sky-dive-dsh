"""Energy VAD with an adaptive noise floor.

Defaults follow the vra reference:
  16 kHz PCM16, 20ms frames, -38 dBFS threshold
  adaptive threshold = max(config threshold, noise floor + 8 dB)
  120ms attack, 500ms trailing silence, 500ms minimum speech, 8s maximum
  200ms pre-roll
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Callable

import numpy as np

from .. import config


@dataclass(frozen=True)
class VadConfig:
    sample_rate: int = config.SAMPLE_RATE
    frame_ms: int = config.VAD_FRAME_MS
    threshold_db: float = config.VAD_THRESHOLD_DBFS
    noise_margin_db: float = config.VAD_NOISE_MARGIN_DB
    attack_ms: int = config.VAD_ATTACK_MS
    silence_ms: int = config.VAD_SILENCE_MS
    min_speech_ms: int = config.VAD_MIN_SPEECH_MS
    max_utter_ms: int = config.VAD_MAX_UTTER_MS
    pre_roll_ms: int = config.VAD_PRE_ROLL_MS
    noise_alpha: float = 0.05


class EnergyVad:
    def __init__(
        self,
        cfg: VadConfig | None = None,
        on_utterance: Callable[[bytes, int], None] | None = None,
        on_speech_start: Callable[[], None] | None = None,
    ) -> None:
        self.cfg = cfg or VadConfig()
        self.on_utterance = on_utterance
        self.on_speech_start = on_speech_start

        self._frame_bytes = (
            self.cfg.sample_rate // 1000 * self.cfg.frame_ms * 2
        )
        self._bytes_per_ms = self.cfg.sample_rate * 2 // 1000
        self._pre_roll_frames = max(
            1, round(self.cfg.pre_roll_ms / self.cfg.frame_ms)
        )
        self._noise_floor_db: float | None = None
        self._pre_roll: deque[bytes] = deque(maxlen=self._pre_roll_frames)
        self._attack_ms = 0
        self._in_speech = False
        self._buffer = bytearray()
        self._total_ms = 0
        self._voiced_ms = 0
        self._silence_ms = 0
        self._trailing_silence_bytes = 0
        self._pending = bytearray()

    @property
    def in_speech(self) -> bool:
        return self._in_speech

    @property
    def current_db(self) -> float:
        return self._noise_floor_db if self._noise_floor_db is not None else -90.0

    def reset(self) -> None:
        """Lifecycle reset only (new listening session)."""
        self._noise_floor_db = None
        self._pre_roll.clear()
        self._attack_ms = 0
        self._in_speech = False
        self._buffer.clear()
        self._total_ms = 0
        self._voiced_ms = 0
        self._silence_ms = 0
        self._trailing_silence_bytes = 0
        self._pending.clear()

    def feed(self, data: bytes) -> None:
        if not data:
            return
        self._pending.extend(data)
        while len(self._pending) >= self._frame_bytes:
            frame = bytes(self._pending[: self._frame_bytes])
            del self._pending[: self._frame_bytes]
            self._process_frame(frame)

    @staticmethod
    def _frame_db(frame: bytes) -> float:
        samples = np.frombuffer(frame, dtype="<i2").astype(np.float64) / 32768.0
        if samples.size == 0:
            return -90.0
        rms = float(np.sqrt(np.mean(samples * samples)))
        if rms <= 1e-9:
            return -90.0
        return 20.0 * math.log10(rms)

    def _process_frame(self, frame: bytes) -> None:
        cfg = self.cfg
        db = self._frame_db(frame)
        if self._noise_floor_db is None:
            self._noise_floor_db = db
        if not self._in_speech:
            self._noise_floor_db = (
                self._noise_floor_db * (1.0 - cfg.noise_alpha) + db * cfg.noise_alpha
            )
        threshold = max(cfg.threshold_db, self._noise_floor_db + cfg.noise_margin_db)
        voiced = db > threshold

        if not self._in_speech:
            self._pre_roll.append(frame)
            if voiced:
                self._attack_ms += cfg.frame_ms
            else:
                self._attack_ms = 0
            if self._attack_ms >= cfg.attack_ms:
                self._in_speech = True
                self._buffer = bytearray(b"".join(self._pre_roll))
                self._pre_roll.clear()
                self._total_ms = len(self._buffer) * 1000 // (cfg.sample_rate * 2)
                # The attack confirmation guarantees this much voiced audio.
                self._voiced_ms = cfg.attack_ms
                self._silence_ms = 0
                self._trailing_silence_bytes = 0
                self._attack_ms = 0
                if self.on_speech_start is not None:
                    self.on_speech_start()
            return

        self._buffer.extend(frame)
        self._total_ms += cfg.frame_ms
        if voiced:
            self._voiced_ms += cfg.frame_ms
            self._silence_ms = 0
            self._trailing_silence_bytes = 0
        else:
            self._silence_ms += cfg.frame_ms
            self._trailing_silence_bytes += len(frame)

        ended = self._silence_ms >= cfg.silence_ms
        too_long = self._total_ms >= cfg.max_utter_ms
        if not (ended or too_long):
            return

        had_enough_speech = self._voiced_ms >= cfg.min_speech_ms
        trim = 0
        if ended and not too_long:
            keep_silence = max(0, cfg.silence_ms - cfg.frame_ms)
            trim = min(self._trailing_silence_bytes, keep_silence // cfg.frame_ms * self._frame_bytes)
        if trim:
            del self._buffer[-trim:]
        out = bytes(self._buffer)
        # Keep output frame-aligned.
        usable = len(out) // self._frame_bytes * self._frame_bytes
        out = out[:usable]
        duration_ms = len(out) // self._frame_bytes * cfg.frame_ms

        self._in_speech = False
        self._buffer.clear()
        self._pre_roll.clear()
        self._silence_ms = 0
        self._trailing_silence_bytes = 0
        self._total_ms = 0
        self._voiced_ms = 0
        self._attack_ms = 0
        if had_enough_speech and out and self.on_utterance is not None:
            self.on_utterance(out, duration_ms)
