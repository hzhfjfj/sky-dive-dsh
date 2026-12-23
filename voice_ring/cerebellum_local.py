"""Voice Ring's optional bridge to the local cerebellum functions.

The local cerebellum is used for short, fault-tolerant fast paths:
- semantic pre-action acknowledgement,
- deciding whether the final reply only repeats that acknowledgement.

If the local model is unavailable, every method returns no verdict so callers
fall back to the existing configured-model implementation.
"""

from __future__ import annotations

import os
import threading
import time

from vision_eye.cerebellum import (
    generate_ack,
    generate_warmup,
    generate_warmup_reply,
    reply_repeats_ack,
)
from vision_eye.providers import OllamaVision

_TRUTHY = {"1", "true", "yes", "on"}
_READY = threading.Event()
_WARM_THREAD: threading.Thread | None = None
_WARM_ERROR = ""


def local_cerebellum_enabled() -> bool:
    enabled = (os.environ.get("VOICE_RING_CEREBELLUM_ENABLED") or "").strip().lower()
    return enabled in _TRUTHY


def local_cerebellum_ready() -> bool:
    return _READY.is_set()


def local_cerebellum_warm_error() -> str:
    return _WARM_ERROR


def local_cerebellum_from_env() -> "LocalCerebellum | None":
    if not local_cerebellum_enabled():
        return None
    model = (os.environ.get("VOICE_RING_CEREBELLUM_MODEL") or "qwen3.5:4b").strip()
    host = (os.environ.get("VOICE_RING_CEREBELLUM_HOST") or "http://127.0.0.1:11434").strip()
    return LocalCerebellum(model=model, host=host)


def warmup_in_background() -> None:
    """Load the local model without blocking voice/live startup."""
    global _WARM_THREAD, _WARM_ERROR
    if not local_cerebellum_enabled():
        return
    if _WARM_THREAD is not None and _WARM_THREAD.is_alive():
        return
    model = (os.environ.get("VOICE_RING_CEREBELLUM_MODEL") or "qwen3.5:4b").strip()
    host = (os.environ.get("VOICE_RING_CEREBELLUM_HOST") or "http://127.0.0.1:11434").strip()

    def warm() -> None:
        global _WARM_ERROR
        while not _READY.is_set():
            try:
                client = OllamaVision(
                    model,
                    host=host,
                    timeout_s=120.0,
                    think=False,
                    max_tokens=1,
                )
                client.generate_text(
                    "hi", system="只输出 OK", max_tokens=1, temperature=0.0
                )
                _WARM_ERROR = ""
                _READY.set()
                return
            except Exception as exc:  # noqa: BLE001
                _WARM_ERROR = str(exc)
                time.sleep(15.0)

    _WARM_THREAD = threading.Thread(
        target=warm,
        name="voice-ring-cerebellum-warmup",
        daemon=True,
    )
    _WARM_THREAD.start()


class LocalCerebellum:
    def __init__(
        self,
        *,
        model: str = "qwen3.5:4b",
        host: str = "http://127.0.0.1:11434",
        ack_timeout_s: float = 4.0,
        judge_timeout_s: float = 2.5,
    ) -> None:
        self.model = model
        self.host = host
        self.last_error = ""
        self._ack_client = OllamaVision(
            model,
            host=host,
            timeout_s=ack_timeout_s,
            think=False,
        )
        self._judge_client = OllamaVision(
            model,
            host=host,
            timeout_s=judge_timeout_s,
            think=False,
        )
        self._warmup_client = OllamaVision(
            model,
            host=host,
            timeout_s=8.0,
            think=False,
            max_tokens=220,
            temperature=0.85,
        )

    def acknowledge(self, command: str) -> str:
        try:
            result = generate_ack(self._ack_client, command)
            self.last_error = ""
            return result.text
        except Exception as exc:  # noqa: BLE001
            self.last_error = str(exc)
            return ""

    def generate_warmup(
        self, conversation, previous: list[str] | None = None
    ) -> str:
        try:
            result = generate_warmup(
                self._warmup_client, conversation, previous=previous
            )
            self.last_error = ""
            return result.text
        except Exception as exc:  # noqa: BLE001
            self.last_error = str(exc)
            return ""

    def generate_warmup_reply(self, conversation) -> str:
        try:
            result = generate_warmup_reply(self._warmup_client, conversation)
            self.last_error = ""
            return result.text
        except Exception as exc:  # noqa: BLE001
            self.last_error = str(exc)
            return ""

    def repeats_ack(self, ack: str, final: str) -> bool | None:
        if not ack or not final:
            return None
        try:
            result = reply_repeats_ack(self._judge_client, ack, final)
            self.last_error = ""
            return bool(result.same)
        except Exception as exc:  # noqa: BLE001
            self.last_error = str(exc)
            return None
