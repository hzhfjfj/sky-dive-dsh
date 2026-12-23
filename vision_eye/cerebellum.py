"""Text fast-path functions: pre-ack, semantic duplicate check, intent routing."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass

from .prompts import extract_json_object
from .providers import OllamaVision, OpenAIVision, VisionResult

ModelClient = OllamaVision | OpenAIVision

PRE_ACK_SYSTEM_PROMPT = (
    "你是语音助手的事前确认生成器。用户刚说出一条语音指令，任务还没有开始。"
    "请只输出一句马上要执行的确认，必须用“好的，我这就……”或“好的，马上……”开头，"
    "后面接用户指令里的具体动作，例如用户说“打开 UG”时输出“好的，我这就打开 UG”。"
    "绝不能声称动作已经完成，不能出现“已、已经、完成了、查到了、好了、结果是”等完成态。"
    "不要真的执行任务，不要回答问题，不要提问，不要输出解释，"
    "不要使用 Markdown、列表、引号或表情符号，也不要包含“小D”。"
    "不要只说“好的，正在处理”这类笼统套话，要结合用户指令的具体内容。"
    "整句控制在 18 个汉字以内。"
)

SEMANTIC_DUPLICATE_SYSTEM_PROMPT = (
    "你是语音回复去重判定器。比较“提前回复”和“正文”的语义。"
    "如果正文只是在重复提前回复，没有新增有效信息，只输出“相同”。"
    "如果正文提供了新的信息、结果、步骤，或表达了不同的动作或意思，"
    "只输出“不同”。不要解释。"
)

INTENT_ROUTER_SYSTEM_PROMPT = (
    "你是语音助手的意图路由器，只做快速分类，不回答用户问题。"
    "判断用户指令应如何处理："
    "dsh 表示需要调用电脑、文件、浏览器、代码、设备或工具来执行任务；"
    "chat 表示普通问答或闲聊，不需要执行电脑任务；"
    "control 表示控制播报、停止、取消、切换等语音/界面操作；"
    "unknown 表示无法判断。"
    "只输出 JSON，不要 Markdown，不要解释，格式为："
    '{"label":"dsh|chat|control|unknown","needs_dsh":true,"reason":"简短原因"}'
)

DEFAULT_WARMUP_TOPIC = (
    "现场直播怎么用AI工作：用AI辅助实际工作，比如语音控制电脑、自动执行重复操作、"
    "辅助 NX/UG 建模和设备及直播工作"
)
WARMUP_SYSTEM_TEMPLATE = (
    "你是直播间里负责冷场暖场的主播小脑。直播间主题是：{topic}。"
    "下面是你和主播刚才的真实对话记录（已经去掉“小D”唤醒词）。"
    "你现在只负责向主播提出一个自然、好回答的问题，让主播接着讲下去。"
    "问题要结合刚才的对话和直播主题，并引导主播讲出观众留在直播间能得到什么，"
    "例如观众能学会、看懂、解决什么问题，或少走什么弯路。"
    "不要自问自答，不要替主播回答，不要给出答案、提示、解释或第二个问题。"
    "只输出一个问句，控制在 20～45 个汉字，必须以一个问号结尾；不要追加第二个问题。"
    "说话方式：用正常人日常聊天的自然口语，像朋友聊天；"
    "不要评书腔、夸张表演、网络热梗、生造词或空洞推销词。"
    "不要编造对话中没有的具体型号、价格、客户案例、效果承诺或数据。"
    "不要讲与直播主题无关的账号余额、API 计费、系统或程序员段子。"
    "不要输出标题、表情符号、列表、Markdown 或括号动作说明。"
)
WARMUP_SYSTEM_PROMPT = WARMUP_SYSTEM_TEMPLATE.format(topic=DEFAULT_WARMUP_TOPIC)
WARMUP_REPLY_SYSTEM_TEMPLATE = (
    "你是直播间里负责暖场问答的主播小脑。直播间主题是：{topic}。"
    "下面是你和主播刚才的真实对话记录（已经去掉“小D”唤醒词），主播最后说的那句话就是你要接的话。"
    "请直接回应主播最后说的话：他在说观点就顺着补充，他在问你问题就回答。"
    "用正常人日常聊天的自然口语，像朋友聊天，回答 1～3 句，控制在 20～80 个汉字。"
    "回答要让观众听懂和自己能得到什么，比如能学会、看懂、解决什么问题，或少走什么弯路；内容要具体，不要喊空口号。"
    "不要复述主播的话，不要自问自答，不要替主播说话，也不要再向主播提问（下一轮提问会单独生成）。"
    "不要评书腔、夸张表演、网络热梗、生造词或空洞推销词。"
    "不要编造对话中没有的具体型号、价格、客户案例、效果承诺或数据；不要讲账号余额、API 计费或程序员段子。"
    "不要出现百分比、倍数、分钟数、小时数之类的量化承诺，不要说“效率翻倍”“提升一倍”“几分钟搞定”这类话。"
    "不要输出标题、表情符号、列表、Markdown 或括号动作说明。"
)


def warmup_topic() -> str:
    return (
        os.environ.get("VOICE_RING_WARMUP_TOPIC") or DEFAULT_WARMUP_TOPIC
    ).strip() or DEFAULT_WARMUP_TOPIC

VALID_LABELS = {"dsh", "chat", "control", "unknown"}


@dataclass
class AckResult:
    text: str
    result: VisionResult


@dataclass
class SemanticCheckResult:
    same: bool
    used_model: bool
    result: VisionResult | None = None


@dataclass
class IntentResult:
    label: str
    needs_dsh: bool
    reason: str
    parse_ok: bool
    result: VisionResult


@dataclass
class WarmupResult:
    text: str
    result: VisionResult


def _plain_text(text: str) -> str:
    value = re.sub(r"```.*?```", " ", text or "", flags=re.S)
    value = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", value)
    value = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", value)
    value = re.sub(r"^[#>*_\-\s]+", "", value, flags=re.M)
    value = re.sub(r"[`*_~]", "", value)
    return re.sub(r"\s+", " ", value).strip()


def _normalized(text: str) -> str:
    cleaned = re.sub(r"[\W_]+", "", text or "", flags=re.UNICODE).lower()
    return re.sub(r"^(好的|收到|明白|知道了)", "", cleaned)


def clean_ack(text: str) -> str:
    value = _plain_text(text)
    value = value.strip(" \t\r\n\"“”'`")
    value = re.sub(r"^小D[，,：:\s]*", "", value)
    if not value:
        return ""
    first = re.split(r"(?<=[。！？!?])", value, maxsplit=1)[0].strip()
    if first:
        value = first
    if len(value) > 24:
        value = value[:24].rstrip("，,、：:；; ") + "。"
    return value


def clean_warmup(text: str) -> str:
    value = _plain_text(text)
    value = value.strip(" \t\r\n\"“”'`")
    value = re.sub(r"^(暖场(口播|话术)?|主播|小脑)[：:\s]*", "", value)
    value = re.sub(r"\s+", " ", value)
    if not value:
        return ""
    if len(value) > 160:
        value = value[:160].rstrip("，,、：:；; ") + "。"
    return value


def _format_dialogue(conversation) -> str:
    if isinstance(conversation, str):
        return conversation.strip()
    rows: list[str] = []
    for item in conversation or []:
        if isinstance(item, dict):
            role = str(item.get("role") or "")
            text = str(item.get("text") or "")
        elif isinstance(item, (tuple, list)) and len(item) >= 2:
            role = str(item[0] or "")
            text = str(item[1] or "")
        else:
            continue
        text = re.sub(r"^\s*(小D|小弟|小d)[，,：:\s]*", "", text, flags=re.I)
        text = re.sub(r"\s+", " ", text).strip()
        if not text:
            continue
        label = "主播" if role.lower() in {"user", "主播", "human"} else "助手"
        rows.append(f"{label}：{text[:500]}")
    return "\n".join(rows[-6:])


def generate_warmup(
    client: ModelClient,
    conversation,
    previous: list[str] | None = None,
) -> WarmupResult:
    dialogue = _format_dialogue(conversation)
    if not dialogue:
        raise ValueError("缺少对话记录")
    lines = [str(item).strip() for item in (previous or []) if str(item).strip()]
    prompt = f"最近的真实对话（已去掉“小D”唤醒词）：\n{dialogue}\n"
    if lines:
        prompt += (
            "刚才已经问过的问题（不要重复）：\n"
            + "\n".join(f"- {item[:160]}" for item in lines[-3:])
            + "\n请换一个角度再向主播提一个问题，只输出这个问句。"
        )
    else:
        prompt += "请基于这段对话向主播提一个自然的问题，只输出这个问句。"
    result = client.generate_text(
        prompt,
        system=WARMUP_SYSTEM_TEMPLATE.format(topic=warmup_topic()),
        max_tokens=220,
        temperature=0.6,
    )
    text = clean_warmup(result.text)
    first_question = re.match(r"^(.+?[？?])", text)
    if first_question:
        text = first_question.group(1).strip()
    if not text or not re.search(r"[？?]\s*$", text):
        raise ValueError("模型没有返回可用的暖场问题")
    return WarmupResult(text, result)


def generate_warmup_reply(
    client: ModelClient,
    conversation,
) -> WarmupResult:
    """Generate the local co-host's immediate reply to the host's last line."""
    dialogue = _format_dialogue(conversation)
    if not dialogue:
        raise ValueError("缺少对话记录")
    prompt = (
        "最近的真实对话（已去掉“小D”唤醒词）：\n"
        + dialogue
        + "\n请直接回应主播最后说的那句话，只输出你要接的话，不要提问。"
    )
    result = client.generate_text(
        prompt,
        system=WARMUP_REPLY_SYSTEM_TEMPLATE.format(topic=warmup_topic()),
        max_tokens=220,
        temperature=0.55,
    )
    text = clean_warmup(result.text)
    # The small local model sometimes adds unsupported numeric promises.
    # Drop any sentence that contains one; keep the rest of the reply.
    risky = re.compile(
        r"(\d+(?:\.\d+)?\s*(?:倍|%|分钟|小时|秒|天))|"
        r"(翻倍|翻番|效率提(?:升|高)|提升(?:一|两|几|\d+)?倍|保证|绝对能)"
    )
    sentences = re.split(r"(?<=[。！？!?])", text)
    text = "".join(
        item for item in sentences if item.strip() and not risky.search(item)
    ).strip()
    if not text:
        raise ValueError("模型没有返回可用的暖场接话")
    return WarmupResult(text, result)


def generate_ack(client: ModelClient, command: str) -> AckResult:
    text = (command or "").strip()
    if not text:
        raise ValueError("用户指令不能为空")
    result = client.generate_text(
        f"用户指令：{text}",
        system=PRE_ACK_SYSTEM_PROMPT,
        max_tokens=64,
        temperature=0.3,
    )
    ack = clean_ack(result.text)
    if not ack:
        raise ValueError("模型没有返回可用的提前回复")
    return AckResult(ack, result)


def reply_repeats_ack(
    client: ModelClient, ack: str, reply: str
) -> SemanticCheckResult:
    ack_text = _plain_text(ack)
    reply_text = _plain_text(reply)
    if not ack_text or not reply_text:
        return SemanticCheckResult(False, False)
    if _normalized(ack_text) == _normalized(reply_text):
        return SemanticCheckResult(True, False)
    if len(ack_text) > 60 or len(reply_text) > 120:
        return SemanticCheckResult(False, False)
    result = client.generate_text(
        f"提前回复：{ack_text}\n正文：{reply_text}",
        system=SEMANTIC_DUPLICATE_SYSTEM_PROMPT,
        max_tokens=8,
        temperature=0.0,
    )
    normalized_answer = re.sub(r"\s+", "", result.text or "")
    if "不同" in normalized_answer or "不一样" in normalized_answer:
        return SemanticCheckResult(False, True, result)
    same = "相同" in normalized_answer or "一样" in normalized_answer
    return SemanticCheckResult(same, True, result)


def classify_intent(client: ModelClient, command: str) -> IntentResult:
    text = (command or "").strip()
    if not text:
        raise ValueError("用户指令不能为空")
    result = client.generate_text(
        f"用户指令：{text}",
        system=INTENT_ROUTER_SYSTEM_PROMPT,
        max_tokens=160,
        temperature=0.1,
    )
    parsed = extract_json_object(result.text) or {}
    raw_label = str(parsed.get("label") or "").strip().lower()
    if raw_label not in VALID_LABELS:
        return IntentResult(
            label="unknown",
            needs_dsh=True,
            reason="模型未返回可解析的分类",
            parse_ok=False,
            result=result,
        )
    needs_dsh = parsed.get("needs_dsh")
    if not isinstance(needs_dsh, bool):
        needs_dsh = raw_label in {"dsh", "unknown"}
    reason = str(parsed.get("reason") or "").strip()[:80]
    return IntentResult(
        label=raw_label,
        needs_dsh=bool(needs_dsh),
        reason=reason,
        parse_ok=True,
        result=result,
    )
