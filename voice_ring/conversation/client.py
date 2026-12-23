"""Pluggable chat-model clients.

Included protocols:
  * openai: OpenAI-compatible /chat/completions (DeepSeek cloud and compatible
    endpoints)
  * ollama: native Ollama /api/chat
  * echo:   local deterministic client for smoke tests / offline UI checks

Add another protocol by implementing ``ModelClient.chat`` and registering a
factory in ``CLIENT_FACTORIES``.
"""

from __future__ import annotations

import json
import socket
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from typing import Protocol

DEFAULT_SYSTEM_PROMPT = (
    "你是一个运行在 Windows 上的语音助手。请用简洁、口语化的中文回答，"
    "适合直接语音播报；不要使用 Markdown、代码块、表格或长列表，"
    "不要复述或输出“小D”这个唤醒词。"
)
DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-chat"
OLLAMA_BASE_URL = "http://127.0.0.1:11434"


class ModelError(RuntimeError):
    pass


@dataclass(frozen=True)
class ChatMessage:
    role: str
    content: str

    def to_dict(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}


@dataclass(frozen=True)
class ModelSettings:
    provider: str = "openai"
    base_url: str = DEFAULT_BASE_URL
    model: str = DEFAULT_MODEL
    api_key: str = ""
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    temperature: float = 0.6
    timeout_s: float = 60.0
    max_turns: int = 20
    max_tokens: int = 1024

    def to_public_dict(self) -> dict:
        data = asdict(self)
        data.pop("api_key", None)
        return data


class ModelClient(Protocol):
    def chat(self, messages: list[ChatMessage]) -> str:
        ...


def _post_json(url: str, payload: dict, headers: dict[str, str], timeout: float) -> dict:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request_headers = {"Content-Type": "application/json", "Accept": "application/json"}
    request_headers.update(headers)
    req = urllib.request.Request(url, data=body, headers=request_headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            raw = response.read()
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
        except Exception:  # noqa: BLE001
            pass
        raise ModelError(f"模型接口返回 HTTP {exc.code}：{detail or exc.reason}") from exc
    except (urllib.error.URLError, socket.timeout, TimeoutError, OSError) as exc:
        reason = getattr(exc, "reason", exc)
        raise ModelError(f"模型接口请求失败：{reason}") from exc
    try:
        data = json.loads(raw.decode("utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise ModelError(f"模型接口返回了无法解析的 JSON：{exc}") from exc
    if not isinstance(data, dict):
        raise ModelError("模型接口返回格式错误（不是 JSON 对象）")
    return data


def _auth_headers(api_key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {api_key}"} if api_key else {}


class OpenAICompatibleClient:
    """OpenAI-compatible chat completions (DeepSeek cloud and other vendors).

    base_url is the API root; ``/chat/completions`` is appended. For DeepSeek
    use https://api.deepseek.com (or https://api.deepseek.com/v1).
    """

    def __init__(self, settings: ModelSettings) -> None:
        self.settings = settings
        self.base_url = settings.base_url.rstrip("/")
        self.url = self.base_url + "/chat/completions"
        self.headers = _auth_headers(settings.api_key)

    def chat(self, messages: list[ChatMessage]) -> str:
        if not self.settings.model.strip():
            raise ModelError("未配置模型名称")
        if not self.base_url:
            raise ModelError("未配置模型接口地址")
        payload: dict = {
            "model": self.settings.model,
            "messages": [message.to_dict() for message in messages],
            "stream": False,
            "temperature": float(self.settings.temperature),
        }
        if self.settings.max_tokens > 0:
            payload["max_tokens"] = int(self.settings.max_tokens)
        data = _post_json(self.url, payload, self.headers, self.settings.timeout_s)
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ModelError("模型接口响应缺少 choices[0].message.content") from exc
        if not isinstance(content, str) or not content.strip():
            raise ModelError("模型返回了空内容")
        return content.strip()


class OllamaNativeClient:
    """Ollama native POST /api/chat, no OpenAI compatibility layer required."""

    def __init__(self, settings: ModelSettings) -> None:
        self.settings = settings
        base = settings.base_url.rstrip("/")
        if base.endswith("/v1"):
            base = base[:-3]
        self.url = base + "/api/chat"
        self.headers = _auth_headers(settings.api_key)

    def chat(self, messages: list[ChatMessage]) -> str:
        if not self.settings.model.strip():
            raise ModelError("未配置模型名称")
        options: dict = {"temperature": float(self.settings.temperature)}
        if self.settings.max_tokens > 0:
            options["num_predict"] = int(self.settings.max_tokens)
        payload = {
            "model": self.settings.model,
            "messages": [message.to_dict() for message in messages],
            "stream": False,
            "options": options,
        }
        data = _post_json(self.url, payload, self.headers, self.settings.timeout_s)
        try:
            content = data["message"]["content"]
        except (KeyError, TypeError) as exc:
            raise ModelError("Ollama 响应缺少 message.content") from exc
        if not isinstance(content, str) or not content.strip():
            raise ModelError("Ollama 返回了空内容")
        return content.strip()


class EchoModelClient:
    """Offline client used for smoke tests and settings verification."""

    def __init__(self, settings: ModelSettings | None = None) -> None:
        self.settings = settings

    def chat(self, messages: list[ChatMessage]) -> str:
        user_text = ""
        for message in reversed(messages):
            if message.role == "user":
                user_text = message.content
                break
        return f"收到：{user_text}"


CLIENT_FACTORIES: dict[str, type] = {
    "openai": OpenAICompatibleClient,
    "openai_compatible": OpenAICompatibleClient,
    "compatible": OpenAICompatibleClient,
    "deepseek": OpenAICompatibleClient,
    "ollama": OllamaNativeClient,
    "echo": EchoModelClient,
}


def normalize_provider(provider: str) -> str:
    return (provider or "").strip().lower().replace("-", "_")


def create_model_client(settings: ModelSettings) -> ModelClient:
    provider = normalize_provider(settings.provider)
    factory = CLIENT_FACTORIES.get(provider)
    if factory is None:
        raise ModelError(f"不支持的模型协议：{settings.provider!r}")
    return factory(settings)
