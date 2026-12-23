import json

from PIL import Image

from vision_eye.providers import OllamaVision


class FakeResponse:
    def __init__(self, data: dict) -> None:
        self._data = json.dumps(data).encode("utf-8")

    def read(self) -> bytes:
        return self._data

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


def test_ollama_generate_text_omits_images(monkeypatch):
    captured = {}

    def fake_urlopen(request, timeout):
        captured["payload"] = json.loads(request.data.decode("utf-8"))
        return FakeResponse(
            {
                "model": "qwen3.5:4b",
                "message": {"role": "assistant", "content": "好的，我这就打开 UG。"},
                "eval_count": 12,
            }
        )

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    client = OllamaVision("qwen3.5:4b", host="http://127.0.0.1:11434")
    result = client.generate_text(
        "用户指令：打开 UG", system="系统提示", max_tokens=32, temperature=0.2
    )
    message = captured["payload"]["messages"][1]
    assert "images" not in message
    assert captured["payload"]["options"]["num_predict"] == 32
    assert result.text == "好的，我这就打开 UG。"


def test_ollama_vision_sends_image_and_parses_metrics(monkeypatch, tmp_path):
    image_path = tmp_path / "probe.png"
    Image.new("RGB", (8, 8), "white").save(image_path)
    captured = {}

    def fake_urlopen(request, timeout):
        captured["url"] = request.full_url
        captured["payload"] = json.loads(request.data.decode("utf-8"))
        return FakeResponse(
            {
                "model": "qwen3.5:4b",
                "message": {"role": "assistant", "content": '{"entries":[],"latest":null}'},
                "total_duration": 1_500_000_000,
                "load_duration": 100_000_000,
                "prompt_eval_count": 12,
                "eval_count": 7,
                "done_reason": "stop",
            }
        )

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    client = OllamaVision("qwen3.5:4b", host="http://127.0.0.1:11434")
    result = client.analyze(image_path, "测试提示", system="系统提示")

    assert captured["url"] == "http://127.0.0.1:11434/api/chat"
    assert captured["payload"]["model"] == "qwen3.5:4b"
    messages = captured["payload"]["messages"]
    assert messages[0] == {"role": "system", "content": "系统提示"}
    assert messages[1]["images"]
    assert result.text == '{"entries":[],"latest":null}'
    assert result.metrics["total_s"] == 1.5
    assert result.metrics["output_tokens"] == 7
