from __future__ import annotations

from voice_ring.live_companion import (
    LiveCompanionTracker,
    OcrLine,
    entry_lines,
    entry_name,
    welcome_text,
)


class FakeClock:
    def __init__(self, value: float = 100.0) -> None:
        self.value = value

    def __call__(self) -> float:
        return self.value

    def advance(self, seconds: float) -> None:
        self.value += seconds


def test_entry_lines_parses_joined_viewer_prompts():
    lines = [
        OcrLine("互动消息", 0),
        OcrLine("3 兔呈 自动焊厂家 来了", 20),
        OcrLine("来了", 30),
        OcrLine("说点什么", 40),
    ]
    entries = entry_lines(lines)
    assert [item.text for item in entries] == ["兔呈自动焊厂家来了"]
    assert entry_name("：英 来了") == "英"
    assert entry_name("7 英 来了") == "英"
    assert entry_name("： 英 来 了 ") == "英"
    assert welcome_text("：英 来了") == "欢迎英来到直播间，点点关注不迷路。"


def test_test_only_repeat_once_reopens_a_seen_name():
    clock = FakeClock()
    tracker = LiveCompanionTracker(cooldown_seconds=30.0, clock=clock)
    lines = [OcrLine("孙艺畛珍来了", 10)]
    assert tracker.observe(lines) is None
    assert tracker.observe(lines) is None
    tracker.request_repeat_once()
    assert tracker.observe(lines) == "孙艺畛珍来了"
    assert tracker.observe(lines) is None


def test_live_companion_tracker_uses_baseline_and_30s_cooldown():
    clock = FakeClock()
    tracker = LiveCompanionTracker(cooldown_seconds=30.0, clock=clock)

    # Existing entry prompts at startup are history, not new viewers.
    assert tracker.observe([OcrLine("旧观众来了", 10)]) is None
    assert tracker.current_entry == "旧观众来了"
    assert tracker.current_name == "旧观众"
    assert tracker.welcome_count == 0
    assert tracker.observe([OcrLine("旧观众来了", 10)]) is None

    clock.advance(1)
    assert tracker.observe([OcrLine("新观众甲来了", 20)]) == "新观众甲来了"
    assert tracker.welcome_count == 1
    assert tracker.detected_count == 1

    # Another viewer during the cooldown is counted but not welcomed.
    clock.advance(10)
    assert tracker.observe([OcrLine("新观众乙来了", 20)]) is None
    assert tracker.detected_count == 2
    assert tracker.skipped_count == 1

    # Still inside 30 seconds since the first welcome.
    clock.advance(19)
    assert tracker.observe([OcrLine("新观众丙来了", 20)]) is None
    assert tracker.skipped_count == 2

    # That last prompt is now baseline history; only a later new prompt can
    # satisfy the cooldown and be welcomed.
    clock.advance(1)
    assert tracker.observe([OcrLine("新观众丁来了", 20)]) == "新观众丁来了"
    assert tracker.welcome_count == 2
