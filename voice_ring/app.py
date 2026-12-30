"""Desktop entry point: python -m voice_ring."""

from __future__ import annotations

import argparse
import logging
import sys
import threading
from dataclasses import replace
from logging.handlers import RotatingFileHandler
from pathlib import Path

from .config import APP_NAME, AppPaths, default_data_dir, default_models_dir
from .settings import SettingsStore


def setup_logging(paths: AppPaths) -> None:
    root = logging.getLogger()
    if root.handlers:
        return
    root.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        paths.log_dir.mkdir(parents=True, exist_ok=True)
        handler = RotatingFileHandler(
            paths.log_dir / "voice_ring.log",
            maxBytes=1_000_000,
            backupCount=3,
            encoding="utf-8",
        )
        handler.setFormatter(formatter)
        root.addHandler(handler)
    except OSError:
        pass
    console = logging.StreamHandler()
    console.setFormatter(formatter)
    root.addHandler(console)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="voice-ring",
        description="唤醒词锚定的本地 ASR + 异步大模型对话 + TTS（Windows / macOS 桌面）",
    )
    parser.add_argument("--data-dir", type=Path, default=None, help="环境音库/设置/日志目录")
    parser.add_argument("--models-dir", type=Path, default=None, help="模型目录")
    parser.add_argument("--no-tts", action="store_true", help="禁用语音回复")
    parser.add_argument(
        "--no-noise-filter", action="store_true", help="禁用 Bloom 环境音过滤（调试用）"
    )
    parser.add_argument("--threads", type=int, default=4, help="Paraformer CPU 线程数")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="只初始化模型/运行时并打印状态，不打开界面（环境自检）",
    )
    parser.add_argument(
        "--dsh-mode",
        action="store_true",
        help="无界面 DSH 模式：启动麦克风、ASR、TTS 和本地 DSH 桥接",
    )
    parser.add_argument(
        "--dsh-port",
        type=int,
        default=8765,
        help="DSH 本地桥接端口（默认 8765）",
    )
    parser.add_argument(
        "--watch-stdin",
        action="store_true",
        help="DSH 模式下 stdin 关闭/EOF 时自动退出（供插件托管）",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    paths = AppPaths(
        data_dir=args.data_dir.resolve() if args.data_dir else default_data_dir(),
        models_dir=args.models_dir.resolve() if args.models_dir else default_models_dir(),
    )
    setup_logging(paths)
    store = SettingsStore(paths.data_dir)
    settings, warning = store.load()
    if warning:
        logging.getLogger("voice_ring").warning(warning)
    if args.no_tts:
        settings = replace(settings, tts_enabled=False)

    if args.dsh_mode:
        from .bootstrap import build_runtime
        from .events import EventBus

        dsh_logger = logging.getLogger("voice_ring.dsh_mode")

        def log_dsh_event(event) -> None:
            if event.kind == "recognition":
                data = event.data
                raw = str(data.get("raw", ""))[:500]
                dsh_logger.info(
                    "recognition valid=%s stage=%s wake=%s raw=%r reason=%s",
                    data.get("valid"),
                    data.get("stage"),
                    data.get("wake"),
                    raw,
                    event.message,
                )
                return
            if event.kind in (
                "log",
                "state",
                "tts_status",
                "tts",
                "dsh_ack",
                "dsh_forward",
                "dsh_reply",
                "warmup",
            ):
                dsh_logger.info("%s: %s", event.kind, str(event.message)[:1000])

        events = EventBus()
        runtime = build_runtime(
            paths,
            events,
            model_settings=settings.model,
            tts_settings=settings.tts,
            tts_enabled=settings.tts_enabled,
            enable_noise_filter=not args.no_noise_filter,
            num_threads=args.threads,
        )
        stop_event = threading.Event()
        try:
            ok, message = runtime.start_dsh_bridge(args.dsh_port)
            if not ok:
                print(f"DSH_MODE_ERROR 无法启动桥接：{message}", file=sys.stderr, flush=True)
                return 2
            ok, message = runtime.start()
            if not ok:
                print(f"DSH_MODE_ERROR 麦克风启动失败：{message}", file=sys.stderr, flush=True)
                return 3
            from .cerebellum_local import (
                local_cerebellum_enabled,
                warmup_in_background,
            )
            from .live_companion import (
                LiveCompanionMonitor,
                create_live_reader,
                welcome_text,
            )

            if local_cerebellum_enabled():
                from .cerebellum_live import CerebellumLiveReader

                reader_factory = CerebellumLiveReader
                warmup_in_background()
                dsh_logger.info("cerebellum: enabled; warming local model")
            else:
                reader_factory = create_live_reader
                dsh_logger.info("cerebellum: disabled")

            if local_cerebellum_enabled() and settings.tts_enabled:
                from .cerebellum_warmup import WarmupService, warmup_enabled

                warmup_state = paths.data_dir / "warmup.state"
                initial_enabled = warmup_enabled()
                try:
                    saved = warmup_state.read_text(encoding="utf-8").strip().lower()
                except FileNotFoundError:
                    saved = ""
                except Exception as exc:  # noqa: BLE001
                    saved = ""
                    dsh_logger.warning("warmup: state read failed: %s", exc)
                if saved in {"on", "off"}:
                    initial_enabled = saved == "on"
                warmup_service = WarmupService(
                    runtime,
                    runtime.local_cerebellum,
                    events=events,
                )
                runtime.warmup_service = warmup_service
                runtime.warmup_flag_path = warmup_state
                warmup_service.set_enabled(initial_enabled)
                warmup_service.start()
                dsh_logger.info(
                    "warmup: service ready; enabled=%s",
                    warmup_service.enabled,
                )
            else:
                runtime.warmup_service = None
                dsh_logger.info("warmup: unavailable (local cerebellum or TTS off)")

            def on_live_viewer(entry: str) -> None:
                phrase = welcome_text(entry)
                dsh_logger.info(
                    "live_companion: new viewer prompt=%r welcome=%r",
                    entry,
                    phrase,
                )
                runtime.speak_welcome(phrase)

            live_welcome = LiveCompanionMonitor(
                reader_factory,
                on_welcome=on_live_viewer,
                poll_seconds=1.0,
                cooldown_seconds=30.0,
                # Presence of this local file enables test-only same-name reuse.
                repeat_flag_path=paths.data_dir / "test_repeat_names.flag",
            )
            runtime.live_welcome = live_welcome
            live_welcome.start()
            print(
                f"DSH_VOICE_READY port={runtime.dsh_port} tts={settings.tts.provider}",
                flush=True,
            )
            if args.watch_stdin and sys.stdin is not None:
                def watch_stdin() -> None:
                    try:
                        while sys.stdin.buffer.read(1):
                            pass
                    except Exception:  # noqa: BLE001
                        pass
                    stop_event.set()

                threading.Thread(
                    target=watch_stdin, name="voice-ring-stdin-watch", daemon=True
                ).start()
            try:
                while not stop_event.wait(0.2):
                    for event in events.drain():
                        log_dsh_event(event)
                        if event.kind in (
                            "log",
                            "tts_status",
                            "dsh_ack",
                            "dsh_forward",
                            "dsh_reply",
                            "warmup",
                            "state",
                        ):
                            print(f"[{event.kind}] {event.message}", flush=True)
            except KeyboardInterrupt:
                pass
        finally:
            runtime.close()
            print("DSH_VOICE_STOPPED", flush=True)
        return 0

    if args.smoke:
        from .bootstrap import build_runtime
        from .events import EventBus

        events = EventBus()
        runtime = build_runtime(
            paths,
            events,
            model_settings=settings.model,
            tts_settings=settings.tts,
            tts_enabled=settings.tts_enabled,
            enable_noise_filter=not args.no_noise_filter,
            num_threads=args.threads,
        )
        try:
            print("SMOKE OK: 模型与运行时已初始化")
            print("ASR:", runtime.asr.ready)
            print("VAD available:", bool(runtime.speech_detector and runtime.speech_detector.ready))
            print("Noise:", runtime.noise_description())
            print("Model:", settings.model.provider, settings.model.model, settings.model.base_url)
            print("TTS:", settings.tts.provider, settings.tts.voice, settings.tts.rate)
            import time

            time.sleep(0.4)  # allow the async TTS init status to arrive
            for event in events.drain():
                if event.kind in ("log", "tts_status"):
                    print(f"[{event.kind}] {event.message}")
        finally:
            runtime.close()
        return 0

    from PySide6.QtWidgets import QApplication

    from .ui.main_window import MainWindow

    app = QApplication(sys.argv if argv is None else [sys.argv[0], *argv])
    app.setApplicationName(APP_NAME)
    app.setOrganizationName("VoiceRing")
    window = MainWindow(
        paths,
        settings_store=store,
        settings=settings,
        enable_noise_filter=not args.no_noise_filter,
        num_threads=args.threads,
    )
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
