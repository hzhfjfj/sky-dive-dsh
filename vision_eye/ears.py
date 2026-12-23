"""Local ear: microphone recording and offline Chinese ASR."""

from __future__ import annotations

import time
import wave
from collections import deque
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16_000


def resample_linear(samples: np.ndarray, source_rate: int, target_rate: int = SAMPLE_RATE) -> np.ndarray:
    if source_rate == target_rate or samples.size == 0:
        return samples.astype(np.float32, copy=False)
    target_len = max(1, round(samples.size * target_rate / source_rate))
    source_x = np.linspace(0.0, 1.0, samples.size, endpoint=False)
    target_x = np.linspace(0.0, 1.0, target_len, endpoint=False)
    return np.interp(target_x, source_x, samples).astype(np.float32)


def read_audio(path: Path) -> tuple[np.ndarray, int]:
    """Read a mono 16 kHz float32 waveform from WAV (or other soundfile formats)."""
    audio_path = Path(path)
    try:
        import soundfile as sf

        data, source_rate = sf.read(str(audio_path), dtype="float32", always_2d=True)
        samples = data.mean(axis=1)
        return resample_linear(samples, int(source_rate)), SAMPLE_RATE
    except Exception:
        # Standard-library path for PCM WAV files. This also keeps WAV support
        # working if libsndfile/soundfile is not installed.
        with wave.open(str(audio_path), "rb") as wav:
            channels = wav.getnchannels()
            source_rate = wav.getframerate()
            width = wav.getsampwidth()
            frames = wav.readframes(wav.getnframes())
        if width != 2:
            raise RuntimeError("WAV 仅支持 16-bit PCM；其他格式请安装 soundfile")
        if channels > 1:
            raw = np.frombuffer(frames, dtype="<i2").reshape(-1, channels).astype(np.float32) / 32768.0
            samples = raw.mean(axis=1)
        else:
            samples = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
        return resample_linear(samples, source_rate), SAMPLE_RATE


class Ear:
    """Paraformer-small offline recognizer plus a simple microphone gate."""

    def __init__(
        self,
        model_path: Path,
        tokens_path: Path,
        *,
        num_threads: int = 4,
        sample_rate: int = SAMPLE_RATE,
        feature_dim: int = 80,
        decoding_method: str = "greedy_search",
    ) -> None:
        self.model_path = Path(model_path)
        self.tokens_path = Path(tokens_path)
        self.num_threads = int(num_threads)
        self.sample_rate = int(sample_rate)
        self.feature_dim = int(feature_dim)
        self.decoding_method = decoding_method
        self._recognizer = None
        self.ready = False
        self.last_error = ""

    def initialize(self) -> bool:
        if self.ready:
            return True
        if not self.model_path.is_file():
            self.last_error = f"ASR 模型不存在：{self.model_path}"
            return False
        if not self.tokens_path.is_file():
            self.last_error = f"ASR tokens 不存在：{self.tokens_path}"
            return False
        try:
            import sherpa_onnx

            self._recognizer = sherpa_onnx.OfflineRecognizer.from_paraformer(
                paraformer=str(self.model_path),
                tokens=str(self.tokens_path),
                num_threads=self.num_threads,
                sample_rate=self.sample_rate,
                feature_dim=self.feature_dim,
                decoding_method=self.decoding_method,
                debug=False,
            )
            self.ready = True
            self.last_error = ""
            return True
        except Exception as exc:  # noqa: BLE001
            self.last_error = f"Paraformer 初始化失败：{exc}"
            self._recognizer = None
            self.ready = False
            return False

    def transcribe_samples(self, samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> str:
        if not self.ready and not self.initialize():
            raise RuntimeError(self.last_error or "ASR 初始化失败")
        audio = resample_linear(np.asarray(samples, dtype=np.float32), int(sample_rate), self.sample_rate)
        if audio.size == 0:
            return ""
        stream = self._recognizer.create_stream()
        stream.accept_waveform(self.sample_rate, audio)
        self._recognizer.decode_stream(stream)
        return str(getattr(stream.result, "text", "") or "").strip()

    def transcribe_file(self, path: Path) -> tuple[str, float]:
        started = time.perf_counter()
        samples, sample_rate = read_audio(path)
        text = self.transcribe_samples(samples, sample_rate)
        return text, time.perf_counter() - started

    def listen_once(
        self,
        *,
        max_seconds: float = 10.0,
        silence_seconds: float = 0.7,
        threshold: float = 0.012,
        block_ms: int = 50,
        preroll_ms: int = 250,
    ) -> tuple[str, np.ndarray, dict]:
        """Record one utterance from the default microphone and transcribe it."""
        import sounddevice as sd

        if not self.ready and not self.initialize():
            raise RuntimeError(self.last_error or "ASR 初始化失败")
        block_size = max(1, int(self.sample_rate * block_ms / 1000))
        preroll_blocks = max(0, int(preroll_ms / max(1, block_ms)))
        recent: deque[np.ndarray] = deque(maxlen=max(1, preroll_blocks))
        collected: list[np.ndarray] = []
        speech_started = False
        silence_blocks = 0
        total_blocks = 0
        max_blocks = int(max_seconds * 1000 / block_ms)
        silence_limit = max(1, int(silence_seconds * 1000 / block_ms))

        with sd.InputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="int16",
            blocksize=block_size,
        ) as stream:
            while total_blocks < max_blocks:
                data, _overflow = stream.read(block_size)
                block = data[:, 0].astype(np.float32) / 32768.0
                total_blocks += 1
                rms = float(np.sqrt(np.mean(block * block))) if block.size else 0.0
                if rms >= threshold:
                    if not speech_started:
                        speech_started = True
                        collected.extend(list(recent))
                    silence_blocks = 0
                    collected.append(block)
                elif speech_started:
                    silence_blocks += 1
                    collected.append(block)
                    if silence_blocks >= silence_limit:
                        break
                else:
                    recent.append(block)

        if not speech_started:
            return "", np.zeros(0, dtype=np.float32), {
                "recorded_blocks": total_blocks,
                "speech_detected": False,
                "max_seconds": max_seconds,
            }
        samples = np.concatenate(collected) if collected else np.zeros(0, dtype=np.float32)
        text = self.transcribe_samples(samples, self.sample_rate)
        return text, samples, {
            "recorded_blocks": total_blocks,
            "speech_detected": True,
            "max_seconds": max_seconds,
            "recorded_seconds": round(samples.size / self.sample_rate, 2),
        }


def list_input_devices() -> list[dict]:
    import sounddevice as sd

    devices = sd.query_devices()
    result = []
    for index, device in enumerate(devices):
        if int(device.get("max_input_channels") or 0) > 0:
            result.append(
                {
                    "index": index,
                    "name": str(device.get("name") or ""),
                    "channels": int(device.get("max_input_channels") or 0),
                    "default_rate": float(device.get("default_samplerate") or 0),
                }
            )
    return result
