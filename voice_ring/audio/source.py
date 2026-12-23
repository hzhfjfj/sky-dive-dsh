"""Microphone capture adapter (sounddevice/PortAudio)."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Callable

from .. import config


@dataclass(frozen=True)
class InputDevice:
    index: int
    name: str
    channels: int
    default_samplerate: float

    def label(self) -> str:
        try:
            rate = f"{self.default_samplerate:.0f}Hz"
        except (TypeError, ValueError):
            rate = "?"
        return f"{self.index}: {self.name} ({self.channels}ch, {rate})"


def list_input_devices() -> list[InputDevice]:
    """List capture-capable devices. Returns [] when sounddevice is unavailable."""
    try:
        import sounddevice as sd
    except Exception:  # noqa: BLE001 - GUI must still open without audio deps
        return []
    result: list[InputDevice] = []
    try:
        devices = sd.query_devices()
    except Exception:  # noqa: BLE001
        return []
    for index, info in enumerate(devices):
        try:
            channels = int(info.get("max_input_channels", 0))
            if channels > 0:
                result.append(
                    InputDevice(
                        index=index,
                        name=str(info.get("name", f"device {index}")),
                        channels=channels,
                        default_samplerate=float(info.get("default_samplerate", 0.0)),
                    )
                )
        except Exception:  # noqa: BLE001
            continue
    return result


class MicrophoneSource:
    """16 kHz / mono / PCM16 capture, delivered in fixed 20ms blocks."""

    def __init__(
        self,
        on_block: Callable[[bytes], None],
        on_error: Callable[[str], None] | None = None,
        *,
        device: int | None = None,
        sample_rate: int = config.SAMPLE_RATE,
        block_ms: int = config.MIC_BLOCK_MS,
    ) -> None:
        self.on_block = on_block
        self.on_error = on_error
        self.device = device
        self.device_label = ""
        self.sample_rate = int(sample_rate)
        self.block_ms = int(block_ms)
        self._stream = None
        self._lock = threading.Lock()
        self._running = False

    @property
    def running(self) -> bool:
        return self._running

    def start(self) -> tuple[bool, str]:
        with self._lock:
            if self._stream is not None:
                return True, "麦克风已在运行"
            try:
                import sounddevice as sd
            except Exception as exc:  # noqa: BLE001
                return False, f"缺少音频依赖 sounddevice：{exc}"
            try:
                blocksize = int(self.sample_rate * self.block_ms / 1000)
                self._stream = sd.InputStream(
                    samplerate=self.sample_rate,
                    blocksize=blocksize,
                    channels=1,
                    dtype="int16",
                    device=self.device,
                    callback=self._callback,
                )
                self._stream.start()
                self._running = True
                try:
                    selected = (
                        self.device
                        if self.device is not None
                        else int(sd.default.device[0])
                    )
                    info = sd.query_devices(selected, "input")
                    self.device_label = str(info.get("name", selected))
                except Exception:  # noqa: BLE001 - diagnostics only
                    self.device_label = str(self.device if self.device is not None else "default")
                return True, f"麦克风已打开：{self.device_label}"
            except Exception as exc:  # noqa: BLE001
                self._stream = None
                self._running = False
                return False, f"麦克风打开失败：{exc}"

    def stop(self) -> None:
        with self._lock:
            stream = self._stream
            self._stream = None
            self._running = False
        if stream is not None:
            try:
                stream.stop()
            except Exception:  # noqa: BLE001
                pass
            try:
                stream.close()
            except Exception:  # noqa: BLE001
                pass

    def _callback(self, indata, frames, time_info, status) -> None:  # noqa: ANN001
        if status:
            if self.on_error is not None:
                try:
                    self.on_error(str(status))
                except Exception:  # noqa: BLE001
                    pass
        try:
            gain = float(getattr(config, "INPUT_GAIN", 1.0))
            if gain == 1.0:
                data = indata.copy().tobytes()
            else:
                import numpy as np

                samples = indata.astype(np.float32) * gain
                np.clip(samples, -32768.0, 32767.0, out=samples)
                data = samples.astype(np.int16).tobytes()
            self.on_block(data)
        except Exception as exc:  # noqa: BLE001 - never propagate into PortAudio
            if self.on_error is not None:
                try:
                    self.on_error(f"音频回调异常：{exc}")
                except Exception:  # noqa: BLE001
                    pass
