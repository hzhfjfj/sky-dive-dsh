from vision_eye.brain import CerebellumRuntime
from vision_eye.cerebellum import (
    classify_intent,
    generate_ack,
    reply_repeats_ack,
)
from vision_eye.providers import VisionResult


class FakeTextClient:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def generate_text(self, prompt, *, system=None, max_tokens=None, temperature=None):
        self.calls.append(
            {
                "prompt": prompt,
                "system": system,
                "max_tokens": max_tokens,
                "temperature": temperature,
            }
        )
        text = self.replies.pop(0) if self.replies else ""
        return VisionResult(text, 0.1, "fake", "fake-model")


def test_generate_ack_cleans_markdown_and_keeps_first_sentence():
    client = FakeTextClient(['“**好的，我这就打开 UG。**\n现在开始。”'])
    result = generate_ack(client, "打开 UG")
    assert result.text == "好的，我这就打开 UG。"
    assert client.calls[0]["max_tokens"] == 64
    assert "用户指令：打开 UG" in client.calls[0]["prompt"]


def test_semantic_check_exact_repeat_avoids_model_call():
    client = FakeTextClient([])
    result = reply_repeats_ack(client, "好的，我这就打开 UG。", "我这就打开UG")
    assert result.same is True
    assert result.used_model is False
    assert client.calls == []


def test_semantic_check_uses_model_for_paraphrase_and_new_info():
    client = FakeTextClient(["相同", "不同"])
    same = reply_repeats_ack(client, "好的，我这就打开 UG。", "好的，我马上打开 UG。")
    different = reply_repeats_ack(client, "好的，我这就打开 UG。", "已经打开了，请检查。")
    assert same.same is True and same.used_model is True
    assert different.same is False and different.used_model is True


def test_intent_router_parses_labels():
    client = FakeTextClient(
        [
            '{"label":"dsh","needs_dsh":true,"reason":"需要打开软件"}',
            '{"label":"chat","needs_dsh":false,"reason":"普通问答"}',
        ]
    )
    dsh = classify_intent(client, "打开 UG")
    chat = classify_intent(client, "你好")
    assert dsh.label == "dsh" and dsh.needs_dsh is True and dsh.parse_ok
    assert chat.label == "chat" and chat.needs_dsh is False


def test_integrated_runtime_routes_acks_and_checks_semantics():
    client = FakeTextClient(
        [
            '{"label":"dsh","needs_dsh":true,"reason":"需要打开软件"}',
            "好的，我这就打开 UG。",
            "相同",
        ]
    )
    runtime = CerebellumRuntime(client)
    result = runtime.process_command(
        "打开 UG", final_text="好的，我马上打开 UG。"
    )
    assert result["route"]["label"] == "dsh"
    assert result["route"]["needs_dsh"] is True
    assert result["ack"] == "好的，我这就打开 UG。"
    assert result["same"] is True
    assert result["vision"] is None


def test_intent_router_falls_back_to_unknown_when_invalid():
    client = FakeTextClient(["我觉得应该打开软件"])
    result = classify_intent(client, "打开 UG")
    assert result.label == "unknown"
    assert result.needs_dsh is True
    assert result.parse_ok is False
