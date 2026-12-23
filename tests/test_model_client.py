from __future__ import annotations

import json
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from voice_ring.conversation.client import (
    ChatMessage,
    EchoModelClient,
    ModelError,
    ModelSettings,
    OpenAICompatibleClient,
    OllamaNativeClient,
    create_model_client,
    normalize_provider,
)


@contextmanager
def http_json_server(response_body: dict, status: int = 200):
    records: list[tuple[str, dict, dict]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            try:
                payload = json.loads(raw.decode("utf-8"))
            except Exception:  # noqa: BLE001
                payload = {}
            records.append((self.path, dict(self.headers), payload))
            body = json.dumps(response_body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):  # noqa: A002
            return None

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}", records
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_openai_compatible_request_and_response():
    response = {"choices": [{"message": {"role": "assistant", "content": "模型回答"}}]}
    with http_json_server(response) as (base, records):
        settings = ModelSettings(
            provider="openai",
            base_url=base + "/v1",
            model="deepseek-chat",
            api_key="sk-test",
            system_prompt="SYS",
            temperature=0.3,
            max_tokens=256,
        )
        client = OpenAICompatibleClient(settings)
        messages = [ChatMessage("system", "SYS"), ChatMessage("user", "你好")]
        assert client.chat(messages) == "模型回答"
        path, headers, payload = records[0]
        assert path == "/v1/chat/completions"
        assert headers.get("Authorization") == "Bearer sk-test"
        assert payload["model"] == "deepseek-chat"
        assert payload["messages"] == [
            {"role": "system", "content": "SYS"},
            {"role": "user", "content": "你好"},
        ]
        assert payload["stream"] is False
        assert payload["temperature"] == pytest.approx(0.3)
        assert payload["max_tokens"] == 256


def test_openai_compatible_no_key_omits_authorization():
    response = {"choices": [{"message": {"content": "ok"}}]}
    with http_json_server(response) as (base, records):
        client = OpenAICompatibleClient(
            ModelSettings(base_url=base, model="m", api_key="")
        )
        assert client.chat([ChatMessage("user", "hi")]) == "ok"
        assert "Authorization" not in records[0][1]


def test_ollama_native_request_and_response():
    response = {"message": {"role": "assistant", "content": "本地回答"}}
    with http_json_server(response) as (base, records):
        settings = ModelSettings(
            provider="ollama",
            base_url=base + "/v1",  # native client normalizes the /v1 suffix
            model="qwen2.5:7b",
            api_key="",
            temperature=0.4,
            max_tokens=128,
        )
        client = OllamaNativeClient(settings)
        assert client.chat([ChatMessage("user", "你好")]) == "本地回答"
        path, _headers, payload = records[0]
        assert path == "/api/chat"
        assert payload["model"] == "qwen2.5:7b"
        assert payload["stream"] is False
        assert payload["messages"] == [{"role": "user", "content": "你好"}]
        assert payload["options"]["num_predict"] == 128
        assert payload["options"]["temperature"] == pytest.approx(0.4)


def test_http_error_is_wrapped_as_model_error():
    response = {"error": {"message": "invalid api key"}}
    with http_json_server(response, status=401) as (base, _records):
        client = OpenAICompatibleClient(
            ModelSettings(base_url=base, model="m", api_key="sk-bad")
        )
        with pytest.raises(ModelError) as info:
            client.chat([ChatMessage("user", "hi")])
        text = str(info.value)
        assert "HTTP 401" in text
        assert "invalid api key" in text


def test_empty_or_malformed_response_is_model_error():
    with http_json_server({"choices": []}) as (base, _records):
        client = OpenAICompatibleClient(ModelSettings(base_url=base, model="m"))
        with pytest.raises(ModelError):
            client.chat([ChatMessage("user", "hi")])
    with http_json_server({"choices": [{"message": {"content": "   "}}]}) as (base, _records):
        client = OpenAICompatibleClient(ModelSettings(base_url=base, model="m"))
        with pytest.raises(ModelError):
            client.chat([ChatMessage("user", "hi")])


def test_connection_error_is_model_error():
    # Port 1 on localhost is normally closed; use a short timeout.
    client = OpenAICompatibleClient(
        ModelSettings(base_url="http://127.0.0.1:1", model="m", timeout_s=5.0)
    )
    with pytest.raises(ModelError):
        client.chat([ChatMessage("user", "hi")])


def test_client_factory_and_aliases():
    base = ModelSettings(provider="deepseek", base_url="https://api.deepseek.com", model="deepseek-chat")
    assert isinstance(create_model_client(base), OpenAICompatibleClient)
    assert isinstance(
        create_model_client(ModelSettings(provider="ollama", base_url="http://127.0.0.1:11434")),
        OllamaNativeClient,
    )
    assert isinstance(create_model_client(ModelSettings(provider="echo")), EchoModelClient)
    assert normalize_provider("OpenAI-Compatible") == "openai_compatible"
    with pytest.raises(ModelError):
        create_model_client(ModelSettings(provider="unsupported"))


def test_echo_client_uses_last_user_message():
    client = EchoModelClient()
    reply = client.chat(
        [ChatMessage("system", "SYS"), ChatMessage("user", "旧"), ChatMessage("assistant", "答"), ChatMessage("user", "新")]
    )
    assert reply == "收到：新"
