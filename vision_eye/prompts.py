"""Prompts used to evaluate the vision eye."""

from __future__ import annotations

import json
import re

DESCRIBE_PROMPT = """请客观描述这张截图里能看到的内容，重点说明界面、区域、按钮、文字和任何异常。
不要猜测看不清的文字；不确定时明确说“不清楚”。
用简洁的中文回答。"""

WARMUP_OBSERVE_PROMPT = """你是直播间助手的视觉观察眼。直播间主题是“现场直播怎么用AI工作”。只观察画面中与这个主题相关的内容，供冷场暖场使用。
重点描述：正在演示的AI工具或助手在做什么、电脑操作和自动化流程、语音交互、软件或代码界面、三维模型/设备/图纸，以及直播互动。
忽略与直播主题无关的任务管理器、计费/API/余额/账号页面、系统托盘、私人聊天和无关后台窗口。
如果看不到任何与主题相关的内容，只输出“无相关直播内容”。不要读取密码、个人聊天隐私等敏感内容。
只输出 2～3 句中文，不超过 90 个字；不要标题、编号、列表、Markdown 或表情。"""

LIVE_ENTRIES_PROMPT = """你是直播间互动消息的视觉识别器。只依据图片中“互动消息”区域作答，不要推算或补全。
找出其中所有“某某 来了”的进入提示，按画面从上到下的顺序输出。
只输出一个 JSON 对象，不要 Markdown，不要解释，格式必须严格为：
{"entries":[{"name":"昵称","text":"原文"}],"latest":"最新一条原文或 null"}
看不清昵称时 name 用空字符串，不能臆造。没有“来了”提示时 entries 为 []、latest 为 null。"""

PROMPTS = {
    "describe": DESCRIBE_PROMPT,
    "warmup_observe": WARMUP_OBSERVE_PROMPT,
    "live": LIVE_ENTRIES_PROMPT,
}


def prompt_for(task: str) -> str:
    try:
        return PROMPTS[task]
    except KeyError as exc:
        raise ValueError(f"未知任务：{task}") from exc


def extract_json_object(text: str):
    """Pull the first JSON object out of a model response, if possible."""
    value = (text or "").strip()
    if not value:
        return None
    fenced = re.search(r"```(?:json)?\s*(.*?)```", value, flags=re.S | re.I)
    if fenced:
        value = fenced.group(1).strip()
    else:
        start = value.find("{")
        end = value.rfind("}")
        if start >= 0 and end > start:
            value = value[start : end + 1]
    try:
        parsed = json.loads(value)
    except Exception:  # noqa: BLE001
        return None
    return parsed if isinstance(parsed, dict) else None
