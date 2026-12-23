"""Model clients for the local cerebellum test project.

The same Ollama model can accept text and images; ``generate_text`` covers the
text fast-path tasks and ``analyze`` covers the vision eye.
"""

from __future__ import annotations

import base64
import json
import mimetypes
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path


class ProviderError(RuntimeError):
    pass


@dataclass
class VisionResult:
    text: str
    elapsed_s: float
    provider: str
    model: str
    metrics: dict = field(default_factory=dict)
    raw: dict = field(default_factory=dict)


def _image_b64(path: Path) -> tuple[str, str]:
    raw = path.read_bytes()
    mime = mimetypes.guess_type(str(path))[0] or "image/png"
    return base64.b64encode(raw).decode("ascii"), mime


def _read_json_response(response) -> dict:
    payload = response.read().decode("utf-8", errors="replace")
    try:
        data = json.loads(payload)
    except Exception as exc:  # noqa: BLE001
        raise ProviderError(f"模型接口返回了无法解析的 JSON：{exc}") from exc
    if not isinstance(data, dict):
        raise ProviderError("模型接口返回格式不正确")
    return data


class _HttpClient:
    def __init__(self, timeout_s: float) -> None:
        self._timeout_s = max(1.0, float(timeout_s))

    def post_json(self, url: str, payload: dict, headers: dict[str, str] | None = None) -> dict:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request_headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if headers:
            request_headers.update(headers)
        request = urllib.request.Request(
            url, data=body, headers=request_headers, method="POST"
        )
        try:
            with urllib.request.urlopen(request, timeout=self._timeout_s) as response:
                return _read_json_response(response)
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace")[:800]
            except Exception:  # noqa: BLE001
                pass
            raise ProviderError(f"模型接口 HTTP {exc.code}：{detail or exc.reason}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            reason = getattr(exc, "reason", exc)
            raise ProviderError(f"模型接口连接失败：{reason}") from exc


def _seconds(value) -> float | None:
    if value is None:
        return None
    try:
        return round(float(value) / 1_000_000_000.0, 4)
    except (TypeError, ValueError):
        return None


class OllamaVision:
    def __init__(
        self,
        model: str,
        *,
        host: str | None = None,
        timeout_s: float = 180.0,
        think: bool = False,
        max_tokens: int = 512,
        temperature: float = 0.1,
    ) -> None:
        self.model = model
        self.host = (host or os.environ.get("OLLAMA_HOST") or "http://127.0.0.1:11434").strip()
        if not self.host.startswith(("http://", "https://")):
            self.host = "http://" + self.host
        self.think = bool(think)
        self.max_tokens = int(max_tokens)
        self.temperature = float(temperature)
        self._client = _HttpClient(timeout_s)

    def _chat(self, messages: list[dict], *, max_tokens: int | None = None, temperature: float | None = None) -> VisionResult:
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "think": self.think,
            "options": {
                "temperature": self.temperature if temperature is None else float(temperature),
                "num_predict": self.max_tokens if max_tokens is None else int(max_tokens),
            },
        }
        started = time.perf_counter()
        data = self._client.post_json(self.host.rstrip("/") + "/api/chat", payload)
        elapsed = time.perf_counter() - started
        message = data.get("message") or {}
        metrics = {
            "total_s": _seconds(data.get("total_duration")),
            "load_s": _seconds(data.get("load_duration")),
            "prompt_eval_s": _seconds(data.get("prompt_eval_duration")),
            "eval_s": _seconds(data.get("eval_duration")),
            "prompt_tokens": data.get("prompt_eval_count"),
            "output_tokens": data.get("eval_count"),
            "done_reason": data.get("done_reason"),
        }
        return VisionResult(
            text=str(message.get("content") or "").strip(),
            elapsed_s=elapsed,
            provider="ollama",
            model=str(data.get("model") or self.model),
            metrics={key: value for key, value in metrics.items() if value is not None},
            raw=data,
        )

    def analyze(self, image_path: Path, prompt: str, *, system: str | None = None) -> VisionResult:
        b64, _mime = _image_b64(image_path)
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt, "images": [b64]})
        return self._chat(messages)

    def generate_text(
        self,
        prompt: str,
        *,
        system: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> VisionResult:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        return self._chat(messages, max_tokens=max_tokens, temperature=temperature)


class OpenAIVision:
    def __init__(
        self,
        model: str,
        *,
        base_url: str = "https://api.openai.com/v1",
        api_key: str = "",
        timeout_s: float = 180.0,
        max_tokens: int = 512,
        temperature: float = 0.1,
    ) -> None:
        self.model = model
        self.base_url = (base_url or "https://api.openai.com/v1").rstrip("/")
        self.api_key = api_key
        self.max_tokens = int(max_tokens)
        self.temperature = float(temperature)
        self._client = _HttpClient(timeout_s)

    def _chat(self, messages: list[dict], *, max_tokens: int | None = None, temperature: float | None = None) -> VisionResult:
        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": self.max_tokens if max_tokens is None else int(max_tokens),
            "temperature": self.temperature if temperature is None else float(temperature),
        }
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        started = time.perf_counter()
        data = self._client.post_json(
            self.base_url + "/chat/completions", payload, headers
        )
        elapsed = time.perf_counter() - started
        choices = data.get("choices") or []
        message = (choices[0].get("message") if choices else {}) or {}
        usage = data.get("usage") or {}
        return VisionResult(
            text=str(message.get("content") or "").strip(),
            elapsed_s=elapsed,
            provider="openai",
            model=str(data.get("model") or self.model),
            metrics={key: value for key, value in usage.items() if value is not None},
            raw=data,
        )

    def analyze(self, image_path: Path, prompt: str, *, system: str | None = None) -> VisionResult:
        b64, mime = _image_b64(image_path)
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{mime};base64,{b64}"},
                    },
                ],
            }
        )
        return self._chat(messages)

    def generate_text(
        self,
        prompt: str,
        *,
        system: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> VisionResult:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        return self._chat(messages, max_tokens=max_tokens, temperature=temperature)
