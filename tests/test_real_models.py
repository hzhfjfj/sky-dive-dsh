from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from voice_ring.asr.sherpa import SherpaParaformer
from voice_ring.audio.speech import SileroSpeechDetector

ROOT = Path(__file__).resolve().parents[1]
ASR_MODEL = ROOT / "models" / "asr" / "model.int8.onnx"
ASR_TOKENS = ROOT / "models" / "asr" / "tokens.txt"
VAD_MODEL = ROOT / "models" / "vad" / "silero_vad.onnx"

pytestmark = pytest.mark.skipif(
    not (ASR_MODEL.is_file() and ASR_TOKENS.is_file() and VAD_MODEL.is_file()),
    reason="model assets not present",
)


def test_paraformer_loads_and_transcribes_pcm():
    asr = SherpaParaformer(ASR_MODEL, ASR_TOKENS, num_threads=2)
    assert asr.initialize(), asr.last_error
    pcm = np.zeros(16_000, dtype="<i2").tobytes()
    text = asr.transcribe(pcm)
    assert isinstance(text, str)


def test_silero_loads_and_reports_availability():
    detector = SileroSpeechDetector(VAD_MODEL)
    assert detector.initialize(), detector.last_error
    silence = np.zeros(16_000, dtype="<i2").tobytes()
    info = detector.analyze(silence)
    assert info.available is True
    assert info.has_speech is False
    # Unknown/failure returns fail-open (has_speech=True, speech_ms=-1).
    fresh = SileroSpeechDetector(VAD_MODEL)
    unknown = fresh.analyze(silence)
    assert unknown.available is False
    assert unknown.has_speech is True
    assert unknown.speech_ms == -1
