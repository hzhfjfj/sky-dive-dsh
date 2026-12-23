"""Application-wide configuration and path helpers.

All times used by the recognition state machine are monotonic milliseconds.
Only display/log timestamps use wall-clock time.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

APP_NAME = "VoiceRingPython"
SAMPLE_RATE = 16_000
BYTES_PER_MS = SAMPLE_RATE * 2 // 1000  # mono PCM16: 32 bytes per millisecond
WAKE_WORD = "小D"

# Recognition core
RING_MAX_CHUNKS = 64
RING_MAX_AUDIO_MS = 512_000
DEDUPE_MS = 300
VALIDITY_MS = 12_000

# VAD / pre-ASR gate (values from vra references)
VAD_THRESHOLD_DBFS = -38.0
VAD_FRAME_MS = 20
VAD_ATTACK_MS = 120
VAD_SILENCE_MS = 500
VAD_MIN_SPEECH_MS = 500
VAD_MAX_UTTER_MS = 8_000
VAD_PRE_ROLL_MS = 200
VAD_NOISE_MARGIN_DB = 8.0

MIN_UTTER_MS = 500
MIN_RMS_DB = -42.0
MIN_PEAK_RATIO = 0.04
# Applied before VAD/ASR because the AI Wireless Microphone input is quiet in
# practice. Keeps the documented -42 dB gate from discarding usable speech.
INPUT_GAIN = 2.0
MIC_BLOCK_MS = 1000

# Long-audio splitting
MAX_ASR_CHUNK_MS = 8_000
SPLIT_FRAME_MS = 30
SPLIT_WINDOW_START = 0.60

# Background noise model
NOISE_WINDOW_MS = 3_000
NOISE_COOLDOWN_MS = 5_000
NOISE_RMS_MIN = 0.010
NOISE_ENROLL_MIN_MS = 700
NOISE_MAX_ENTRIES = 256


def _env_path(name: str) -> Path | None:
    value = os.environ.get(name)
    return Path(value).expanduser().resolve() if value else None


def default_data_dir() -> Path:
    """Per-user writable data directory (noise library, logs)."""
    override = _env_path("VOICE_RING_DATA")
    if override is not None:
        return override
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA")
        if base:
            return Path(base) / APP_NAME
    return Path.home() / f".{APP_NAME.lower()}"


def default_models_dir() -> Path:
    """Model directory.

    Source checkout: <project>/models
    PyInstaller bundle: <_MEIPASS>/models
    Override with VOICE_RING_MODELS.
    """
    override = _env_path("VOICE_RING_MODELS")
    if override is not None:
        return override
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(getattr(sys, "_MEIPASS")) / "models"
    return Path(__file__).resolve().parents[1] / "models"


@dataclass(frozen=True)
class EngineConfig:
    wake_word: str = WAKE_WORD
    dedupe_ms: int = DEDUPE_MS
    validity_ms: int = VALIDITY_MS
    ring_max_chunks: int = RING_MAX_CHUNKS
    ring_max_audio_ms: int = RING_MAX_AUDIO_MS
    # Conversational semantic completeness: minimum non-punctuation chars
    # after the wake word. The wake word alone is never sent to the model.
    min_turn_chars: int = 2


@dataclass(frozen=True)
class AppPaths:
    data_dir: Path = field(default_factory=default_data_dir)
    models_dir: Path = field(default_factory=default_models_dir)

    @property
    def asr_model(self) -> Path:
        return self.models_dir / "asr" / "model.int8.onnx"

    @property
    def asr_tokens(self) -> Path:
        return self.models_dir / "asr" / "tokens.txt"

    @property
    def vad_model(self) -> Path:
        return self.models_dir / "vad" / "silero_vad.onnx"

    @property
    def noise_dir(self) -> Path:
        return self.data_dir / "noise"

    @property
    def log_dir(self) -> Path:
        return self.data_dir / "logs"
