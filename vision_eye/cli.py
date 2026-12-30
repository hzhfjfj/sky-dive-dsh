"""CLI for the standalone vision-eye experiment."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

from .brain import CerebellumRuntime
from .capture import (
    apply_crop,
    capture_screen,
    capture_window,
    list_windows,
    parse_crop,
    prepare_image,
    save_image,
)
from .cerebellum import classify_intent, generate_ack, reply_repeats_ack
from .ears import Ear, list_input_devices
from .prompts import extract_json_object, prompt_for
from .providers import OllamaVision, OpenAIVision, ProviderError, VisionResult

DEFAULT_WINDOW = "直播伴侣"
DEFAULT_MODEL = "qwen3.5:4b"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
ASR_MODEL = PROJECT_ROOT / "models" / "asr" / "model.int8.onnx"
ASR_TOKENS = PROJECT_ROOT / "models" / "asr" / "tokens.txt"


def _default_model() -> str:
    return os.environ.get("VISION_EYE_MODEL") or DEFAULT_MODEL


def _add_provider_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--provider",
        choices=("ollama", "openai"),
        default=os.environ.get("VISION_EYE_PROVIDER") or "ollama",
        help="视觉模型后端（默认 ollama）",
    )
    parser.add_argument(
        "--model",
        default=_default_model(),
        help=f"视觉模型名（默认 {DEFAULT_MODEL}）",
    )
    parser.add_argument(
        "--ollama-host",
        default=os.environ.get("OLLAMA_HOST") or "http://127.0.0.1:11434",
        help="Ollama 地址",
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get("VISION_EYE_BASE_URL") or "",
        help="OpenAI 兼容接口的 base URL",
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("VISION_EYE_API_KEY") or "",
        help="OpenAI 兼容接口的 API Key",
    )
    parser.add_argument("--timeout", type=float, default=240.0, help="模型请求超时秒数")
    parser.add_argument("--max-tokens", type=int, default=512, help="最大输出 token")
    parser.add_argument("--think", action="store_true", help="开启模型的思考模式")


def _build_provider(args) -> OllamaVision | OpenAIVision:
    if args.provider == "ollama":
        return OllamaVision(
            args.model,
            host=args.ollama_host,
            timeout_s=args.timeout,
            think=args.think,
            max_tokens=args.max_tokens,
        )
    if not args.base_url:
        raise ProviderError("OpenAI 兼容模式需要 --base-url 或 VISION_EYE_BASE_URL")
    return OpenAIVision(
        args.model,
        base_url=args.base_url,
        api_key=args.api_key,
        timeout_s=args.timeout,
        max_tokens=args.max_tokens,
    )


def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def _resolve_prompt(args) -> str:
    task = getattr(args, "task", "describe")
    if args.prompt is not None:
        return args.prompt
    if task == "custom":
        raise ProviderError("task=custom 时必须提供 --prompt")
    return prompt_for(task)


def _prepare(
    image,
    *,
    crop: str | None,
    upscale: float,
    contrast: float,
    grayscale: bool,
):
    cropped = apply_crop(image, parse_crop(crop))
    return prepare_image(
        cropped,
        upscale=upscale,
        contrast=contrast,
        grayscale=grayscale,
    )


def _result_payload(
    result: VisionResult,
    *,
    image_path: Path,
    task: str,
    prompt: str,
    include_parsed: bool = False,
) -> dict:
    payload = {
        "provider": result.provider,
        "model": result.model,
        "image": str(image_path),
        "task": task,
        "prompt": prompt,
        "elapsed_s": round(result.elapsed_s, 4),
        "metrics": result.metrics,
        "response": result.text,
    }
    if include_parsed:
        payload["parsed"] = extract_json_object(result.text)
    return payload


def _run_analysis(args, image_path: Path, *, task: str | None = None) -> int:
    task = task or getattr(args, "task", "describe")
    try:
        prompt = _resolve_prompt(args)
        client = _build_provider(args)
        result = client.analyze(image_path, prompt)
    except (ProviderError, ValueError, RuntimeError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1
    if args.json:
        print(
            json.dumps(
                _result_payload(
                    result,
                    image_path=image_path,
                    task=task,
                    prompt=prompt,
                    include_parsed=task == "live",
                ),
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        print(f"任务：{task}")
        print(f"图片：{image_path}")
        print(f"模型：{result.model} ({result.provider})")
        print(f"耗时：{result.elapsed_s:.2f}s")
        if result.metrics:
            print("指标：" + json.dumps(result.metrics, ensure_ascii=False))
        print("响应：")
        print(result.text or "(空)")
    return 0


def _capture_target(args):
    if getattr(args, "window", None):
        captured = capture_window(args.window)
        return captured.image, captured.window
    return capture_screen(), None


def cmd_windows(args) -> int:
    try:
        windows = list_windows()
    except Exception as exc:  # noqa: BLE001
        print(f"错误：{exc}", file=sys.stderr)
        return 1
    if getattr(args, "title", None):
        needle = args.title.lower()
        windows = [window for window in windows if needle in window.title.lower()]
    if args.json:
        print(json.dumps([window.__dict__ for window in windows], ensure_ascii=False, indent=2))
    else:
        for window in windows:
            print(
                f"0x{window.hwnd:X}  {window.width}x{window.height}  "
                f"{window.title}"
            )
    return 0


def cmd_capture(args) -> int:
    try:
        image, window = _capture_target(args)
        prepared = _prepare(
            image,
            crop=args.crop,
            upscale=args.upscale,
            contrast=args.contrast,
            grayscale=args.grayscale,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"错误：{exc}", file=sys.stderr)
        return 1
    output = Path(args.out or f"shots/capture-{_timestamp()}.png")
    try:
        save_image(prepared, output)
    except Exception as exc:  # noqa: BLE001
        print(f"保存失败：{exc}", file=sys.stderr)
        return 1
    if args.json:
        print(
            json.dumps(
                {
                    "path": str(output.resolve()),
                    "size": [prepared.width, prepared.height],
                    "window": window.title if window else None,
                    "crop": args.crop,
                    "upscale": args.upscale,
                    "contrast": args.contrast,
                    "grayscale": bool(args.grayscale),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        if window:
            print(f"窗口：{window.title}")
        print(f"已保存：{output.resolve()} ({prepared.width}x{prepared.height})")
    return 0


def cmd_ask(args) -> int:
    image_path = Path(args.image)
    if not image_path.is_file():
        print(f"错误：图片不存在：{image_path}", file=sys.stderr)
        return 1
    return _run_analysis(args, image_path)


def cmd_live(args) -> int:
    try:
        captured = capture_window(args.window)
        prepared = _prepare(
            captured.image,
            crop=args.crop,
            upscale=args.upscale,
            contrast=args.contrast,
            grayscale=args.grayscale,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"错误：{exc}", file=sys.stderr)
        return 1
    output = Path(args.out or f"shots/live-{_timestamp()}.png")
    try:
        save_image(prepared, output)
    except Exception as exc:  # noqa: BLE001
        print(f"保存失败：{exc}", file=sys.stderr)
        return 1
    if not args.json:
        print(f"窗口：{captured.window.title}")
        print(f"已保存：{output.resolve()} ({prepared.width}x{prepared.height})")
    return _run_analysis(args, output, task=args.task)


def _echo_text_result(args, payload: dict) -> None:
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        for key, value in payload.items():
            if key in {"prompt", "raw"}:
                continue
            print(f"{key}：{value}")


def cmd_ack(args) -> int:
    try:
        client = _build_provider(args)
        result = generate_ack(client, args.command)
    except (ProviderError, ValueError, RuntimeError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1
    payload = {
        "task": "ack",
        "provider": result.result.provider,
        "model": result.result.model,
        "command": args.command,
        "ack": result.text,
        "elapsed_s": round(result.result.elapsed_s, 4),
        "metrics": result.result.metrics,
    }
    _echo_text_result(args, payload)
    return 0


def cmd_same(args) -> int:
    try:
        client = _build_provider(args)
        result = reply_repeats_ack(client, args.ack, args.final)
    except (ProviderError, ValueError, RuntimeError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1
    payload = {
        "task": "same",
        "provider": result.result.provider if result.result else args.provider,
        "model": result.result.model if result.result else args.model,
        "ack": args.ack,
        "final": args.final,
        "same": result.same,
        "used_model": result.used_model,
        "elapsed_s": round(result.result.elapsed_s, 4) if result.result else 0.0,
        "metrics": result.result.metrics if result.result else {},
    }
    _echo_text_result(args, payload)
    return 0


def cmd_route(args) -> int:
    try:
        client = _build_provider(args)
        result = classify_intent(client, args.command)
    except (ProviderError, ValueError, RuntimeError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1
    payload = {
        "task": "route",
        "provider": result.result.provider,
        "model": result.result.model,
        "command": args.command,
        "label": result.label,
        "needs_dsh": result.needs_dsh,
        "reason": result.reason,
        "parse_ok": result.parse_ok,
        "elapsed_s": round(result.result.elapsed_s, 4),
        "metrics": result.result.metrics,
    }
    _echo_text_result(args, payload)
    return 0


def _make_ear(args) -> Ear:
    ear = Ear(ASR_MODEL, ASR_TOKENS, num_threads=args.threads)
    if not ear.initialize():
        raise RuntimeError(ear.last_error or "ASR 初始化失败")
    return ear


def cmd_transcribe(args) -> int:
    audio_path = Path(args.audio)
    if not audio_path.is_file():
        print(f"错误：音频不存在：{audio_path}", file=sys.stderr)
        return 1
    try:
        ear = _make_ear(args)
        text, elapsed = ear.transcribe_file(audio_path)
    except Exception as exc:  # noqa: BLE001
        print(f"错误：{exc}", file=sys.stderr)
        return 1
    payload = {"task": "transcribe", "audio": str(audio_path), "text": text, "elapsed_s": round(elapsed, 4)}
    _echo_text_result(args, payload)
    return 0


def cmd_listen(args) -> int:
    try:
        ear = _make_ear(args)
        started = time.perf_counter()
        text, _samples, info = ear.listen_once(
            max_seconds=args.max_seconds,
            silence_seconds=args.silence_seconds,
            threshold=args.threshold,
        )
        elapsed = time.perf_counter() - started
    except Exception as exc:  # noqa: BLE001
        print(f"错误：{exc}", file=sys.stderr)
        return 1
    payload = {
        "task": "listen",
        "text": text,
        "elapsed_s": round(elapsed, 4),
        "speech_detected": info.get("speech_detected"),
        "recorded_seconds": info.get("recorded_seconds"),
    }
    _echo_text_result(args, payload)
    return 0


def cmd_pipeline(args) -> int:
    try:
        client = _build_provider(args)
        runtime = CerebellumRuntime(client, num_threads=args.threads)
        source = ""
        transcript = ""
        hear_s = 0.0
        info = None
        if args.audio:
            started = time.perf_counter()
            transcript, _ = runtime.hear_file(Path(args.audio))
            hear_s = time.perf_counter() - started
            source = args.audio
        elif args.mic:
            started = time.perf_counter()
            transcript, info = runtime.hear_microphone(
                max_seconds=args.max_seconds,
                silence_seconds=args.silence_seconds,
                threshold=args.threshold,
            )
            hear_s = time.perf_counter() - started
            source = "microphone"
        else:
            transcript = args.command or ""
            source = "text"
        if not transcript.strip():
            print("错误：没有可用指令（未检测到语音或输入为空）", file=sys.stderr)
            return 1
        result = runtime.process_command(
            transcript,
            final_text=args.final,
            see=args.see,
            window_title=args.window,
            image_path=Path(args.image) if args.image else None,
            crop=args.crop,
            upscale=args.upscale,
            save_dir=Path(args.save_dir) if args.save_dir else None,
        )
        result["source"] = source
        result["transcript"] = transcript
        result["hearing"] = {
            "elapsed_s": round(hear_s, 4),
            "device_info": info,
        }
    except (ProviderError, ValueError, RuntimeError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(f"输入：{transcript}")
        print(f"意图：{result['route']['label']} (needs_dsh={result['route']['needs_dsh']})")
        print(f"提前回复：{result['ack']}")
        if result["same"] is not None:
            print(f"正文是否重复提前回复：{result['same']}")
        if result["vision"]:
            print("视觉：")
            print(result["vision"]["response"])
        print("耗时：" + json.dumps(result["timings"], ensure_ascii=False))
    return 0


def cmd_devices(args) -> int:
    try:
        devices = list_input_devices()
    except Exception as exc:  # noqa: BLE001
        print(f"错误：{exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(devices, ensure_ascii=False, indent=2))
    else:
        for device in devices:
            print(f"{device['index']}: {device['name']} ({device['channels']} ch @ {device['default_rate']:.0f})")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vision_eye",
        description="Voice Ring 小脑测试项目（视觉 + 文本 + 耳朵）",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    windows = sub.add_parser("windows", help="列出可见窗口")
    windows.add_argument("--title", help="按标题子串筛选")
    windows.add_argument("--json", action="store_true")
    windows.set_defaults(func=cmd_windows)

    capture = sub.add_parser("capture", help="截图并保存")
    capture.add_argument("--window", help="窗口标题子串；不填则截全屏")
    capture.add_argument("--crop", default="none", help="none、panel 或 x1,y1,x2,y2")
    capture.add_argument("--out", help="输出 PNG 路径")
    capture.add_argument("--upscale", type=float, default=1.0, help="缩放倍数")
    capture.add_argument("--contrast", type=float, default=1.0, help="对比度")
    capture.add_argument("--grayscale", action="store_true")
    capture.add_argument("--json", action="store_true")
    capture.set_defaults(func=cmd_capture)

    ask = sub.add_parser("ask", help="分析已有截图")
    ask.add_argument("--image", required=True, help="截图路径")
    ask.add_argument(
        "--task", choices=("describe", "live", "custom"), default="describe"
    )
    ask.add_argument("--prompt", help="自定义提示词；覆盖 task 预设")
    ask.add_argument("--json", action="store_true")
    _add_provider_args(ask)
    ask.set_defaults(func=cmd_ask)

    live = sub.add_parser("live", help="直接抓取直播窗口互动区域并分析")
    live.add_argument("--window", default=DEFAULT_WINDOW, help="窗口标题子串")
    live.add_argument("--crop", default="panel", help="none、panel 或 x1,y1,x2,y2")
    live.add_argument("--out", help="保存分析用截图的路径")
    live.add_argument("--upscale", type=float, default=2.0, help="缩放倍数")
    live.add_argument("--contrast", type=float, default=1.0, help="对比度")
    live.add_argument("--grayscale", action="store_true")
    live.add_argument(
        "--task", choices=("describe", "live", "custom"), default="live"
    )
    live.add_argument("--prompt", help="自定义提示词；覆盖 task 预设")
    live.add_argument("--json", action="store_true")
    _add_provider_args(live)
    live.set_defaults(func=cmd_live)

    ack = sub.add_parser("ack", help="用本地模型生成一句前置确认")
    ack.add_argument("--command", required=True, help="用户指令")
    ack.add_argument("--json", action="store_true")
    _add_provider_args(ack)
    ack.set_defaults(func=cmd_ack)

    same = sub.add_parser("same", help="判断正文是否只是在重复提前回复")
    same.add_argument("--ack", required=True, help="提前回复")
    same.add_argument("--final", required=True, help="正文回复")
    same.add_argument("--json", action="store_true")
    _add_provider_args(same)
    same.set_defaults(func=cmd_same)

    route = sub.add_parser("route", help="对小脑做快速意图路由")
    route.add_argument("--command", required=True, help="用户指令")
    route.add_argument("--json", action="store_true")
    _add_provider_args(route)
    route.set_defaults(func=cmd_route)

    transcribe = sub.add_parser("transcribe", help="转写已有音频文件")
    transcribe.add_argument("--audio", required=True, help="16kHz/其他采样率的 WAV 或 soundfile 支持的音频")
    transcribe.add_argument("--threads", type=int, default=4)
    transcribe.add_argument("--json", action="store_true")
    transcribe.set_defaults(func=cmd_transcribe)

    listen = sub.add_parser("listen", help="听一次麦克风语音并转写")
    listen.add_argument("--max-seconds", type=float, default=10.0)
    listen.add_argument("--silence-seconds", type=float, default=0.7)
    listen.add_argument("--threshold", type=float, default=0.012)
    listen.add_argument("--threads", type=int, default=4)
    listen.add_argument("--json", action="store_true")
    listen.set_defaults(func=cmd_listen)

    devices = sub.add_parser("devices", help="列出可用麦克风输入设备")
    devices.add_argument("--json", action="store_true")
    devices.set_defaults(func=cmd_devices)

    pipeline = sub.add_parser(
        "pipeline",
        help="完整小脑流程：耳朵/文本 -> 路由与提前回复 -> 语义判重 -> 眼睛",
    )
    source_group = pipeline.add_mutually_exclusive_group(required=True)
    source_group.add_argument("--command", help="直接输入指令文本")
    source_group.add_argument("--audio", help="从音频文件转写指令")
    source_group.add_argument("--mic", action="store_true", help="从麦克风听一条指令")
    pipeline.add_argument("--final", help="可选的正文回复，用于语义判重")
    pipeline.add_argument("--see", action="store_true", help="调用视觉眼睛分析直播窗口")
    pipeline.add_argument("--window", default=DEFAULT_WINDOW)
    pipeline.add_argument("--image", help="已有图片路径；提供后自动执行视觉分析")
    pipeline.add_argument("--crop", default="panel")
    pipeline.add_argument("--upscale", type=float, default=2.0)
    pipeline.add_argument("--save-dir", help="保存视觉输入截图的目录")
    pipeline.add_argument("--max-seconds", type=float, default=10.0)
    pipeline.add_argument("--silence-seconds", type=float, default=0.7)
    pipeline.add_argument("--threshold", type=float, default=0.012)
    pipeline.add_argument("--threads", type=int, default=4)
    pipeline.add_argument("--json", action="store_true")
    _add_provider_args(pipeline)
    pipeline.set_defaults(func=cmd_pipeline)

    return parser


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass
    args = build_parser().parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
