from __future__ import annotations

from voice_ring.text import post
from voice_ring.text.pipeline import ChatTextPipeline
from voice_ring.text.wake import (
    compact,
    extract_content,
    find_wake,
    has_wake,
    remove_wake_words,
)


def test_find_wake_variants_and_pinyin_fallback():
    match = find_wake("小D，你好")
    assert match is not None and match.start == 0 and match.end == 2
    assert extract_content("小D，你好") == "你好"
    assert has_wake("小弟左移")  # ASR variant
    assert has_wake("小笛帮我")  # pinyin fallback variant
    assert has_wake("晓笛帮我")
    assert not has_wake("晓得")
    assert not has_wake("今天天气怎么样")


def test_wake_accepts_observed_asr_variants_and_spacing():
    assert has_wake("小丁你的前置播报")
    assert has_wake("小机现在的延时太久")
    assert has_wake("小 D 打开 UG")
    assert find_wake("小机现在的延时太久").text == "小机"
    assert extract_content("小 丁，帮我看看") == "帮我看看"


def test_wake_removed_from_middle_preserving_other_words():
    assert extract_content("今天小D帮我查天气") == "今天帮我查天气"
    assert extract_content("小D我想去上海") == "我想去上海"
    assert extract_content("小D，今天天气怎么样？") == "今天天气怎么样？"


def test_remove_all_wake_words_for_tts():
    assert remove_wake_words("小D你好，小弟再见") == "你好，再见"
    assert remove_wake_words("小D") == ""
    assert remove_wake_words("小 D，你好") == "，你好"
    assert compact("你好，世界！") == "你好世界"


def test_textpost_garbage_and_core():
    assert post.is_garbage("")
    assert post.is_garbage("小D小D小D小D小D")
    assert not post.is_garbage("小D帮我查天气")
    assert not post.is_garbage("我想去上海")
    assert post.core("你好，世界！") == "你好世界"


def test_chat_pipeline_semantic_completeness():
    pipeline = ChatTextPipeline(min_turn_chars=2)
    result = pipeline.evaluate("小D")
    assert result.wake_found and not result.complete
    assert result.content == ""
    assert result.garbage is False

    result = pipeline.evaluate("小D好")
    assert result.wake_found and not result.complete
    assert result.content == "好"

    result = pipeline.evaluate("小D你好")
    assert result.complete
    assert result.content == "你好"

    result = pipeline.evaluate("小D，今天天气怎么样？")
    assert result.complete
    assert result.content == "今天天气怎么样？"

    result = pipeline.evaluate("今天小D帮我查天气")
    assert result.complete
    assert result.content == "今天帮我查天气"


def test_no_wake_and_garbage_cases():
    pipeline = ChatTextPipeline(min_turn_chars=2)
    result = pipeline.evaluate("今天天气怎么样")
    assert not result.wake_found
    assert result.complete is False
    result = pipeline.evaluate("小D小D小D小D小D")
    assert result.garbage is True
    assert pipeline.has_wake_preprocessed("没有小D") is True
    assert pipeline.has_wake_preprocessed("没有唤醒") is False


def test_natural_language_not_rewritten_by_command_rules():
    pipeline = ChatTextPipeline(min_turn_chars=2)
    result = pipeline.evaluate("小D我想去上海看看")
    assert result.content == "我想去上海看看"
    assert "向" not in result.content
    # Repetition in natural speech beyond the prefix-loop garbage heuristic is
    # preserved rather than collapsed character-by-character.
    result = pipeline.evaluate("小D谢谢你的帮助")
    assert result.content == "谢谢你的帮助"
