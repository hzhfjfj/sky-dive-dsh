"""Integrated cerebellum flow: ears -> text cerebellum -> eyes."""

from __future__ import annotations

import time
from pathlib import Path

from .capture import (
    apply_crop,
    capture_window,
    parse_crop,
    prepare_image,
    save_image,
)
from .cerebellum import (
    classify_intent,
    generate_ack,
    reply_repeats_ack,
)
from .ears import Ear
from .prompts import LIVE_ENTRIES_PROMPT, extract_json_object
from .providers import OllamaVision, OpenAIVision

ModelClient = OllamaVision | OpenAIVision
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ASR_MODEL = PROJECT_ROOT / "models" / "asr" / "model.int8.onnx"
DEFAULT_ASR_TOKENS = PROJECT_ROOT / "models" / "asr" / "tokens.txt"


class CerebellumRuntime:
    """One integrated runtime for the test project's senses and fast decisions."""

    def __init__(
        self,
        client: ModelClient,
        *,
        asr_model: Path | None = None,
        asr_tokens: Path | None = None,
        num_threads: int = 4,
    ) -> None:
        self.client = client
        self.asr_model = Path(asr_model) if asr_model else DEFAULT_ASR_MODEL
        self.asr_tokens = Path(asr_tokens) if asr_tokens else DEFAULT_ASR_TOKENS
        self.num_threads = num_threads
        self._ear: Ear | None = None

    def _ensure_ear(self) -> Ear:
        if self._ear is None:
            ear = Ear(
                self.asr_model,
                self.asr_tokens,
                num_threads=self.num_threads,
            )
            if not ear.initialize():
                raise RuntimeError(ear.last_error or "ASR 初始化失败")
            self._ear = ear
        return self._ear

    def hear_file(self, audio_path: Path) -> tuple[str, float]:
        return self._ensure_ear().transcribe_file(Path(audio_path))

    def hear_microphone(
        self,
        *,
        max_seconds: float = 10.0,
        silence_seconds: float = 0.7,
        threshold: float = 0.012,
    ) -> tuple[str, dict]:
        text, _samples, info = self._ensure_ear().listen_once(
            max_seconds=max_seconds,
            silence_seconds=silence_seconds,
            threshold=threshold,
        )
        return text, info

    def see(
        self,
        *,
        window_title: str | None = "直播伴侣",
        image_path: Path | None = None,
        crop: str = "panel",
        upscale: float = 2.0,
        contrast: float = 1.0,
        grayscale: bool = False,
        save_dir: Path | None = None,
    ) -> dict:
        started = time.perf_counter()
        window = None
        if image_path is not None:
            from PIL import Image

            image = Image.open(Path(image_path)).convert("RGB")
        else:
            if not window_title:
                raise ValueError("视觉分析需要窗口标题或 image_path")
            captured = capture_window(window_title)
            window = captured.window.title
            image = captured.image
        prepared = prepare_image(
            apply_crop(image, parse_crop(crop)),
            upscale=upscale,
            contrast=contrast,
            grayscale=grayscale,
        )
        saved_path = None
        if save_dir is not None:
            saved = Path(save_dir) / f"pipeline-see-{time.strftime('%Y%m%d-%H%M%S')}.png"
            save_image(prepared, saved)
            saved_path = str(saved)
        else:
            import tempfile

            saved = Path(tempfile.gettempdir()) / f"vision-eye-pipeline-{time.time_ns()}.png"
            save_image(prepared, saved)
            saved_path = str(saved)
        result = self.client.analyze(saved, LIVE_ENTRIES_PROMPT)
        return {
            "window": window,
            "image_path": saved_path,
            "size": [prepared.width, prepared.height],
            "response": result.text,
            "parsed": extract_json_object(result.text),
            "elapsed_s": round(result.elapsed_s, 4),
            "total_s": round(time.perf_counter() - started, 4),
            "metrics": result.metrics,
        }

    def process_command(
        self,
        command: str,
        *,
        final_text: str | None = None,
        see: bool = False,
        window_title: str = "直播伴侣",
        image_path: Path | None = None,
        crop: str = "panel",
        upscale: float = 2.0,
        save_dir: Path | None = None,
    ) -> dict:
        """Route, pre-ack, optional semantic check, and optional vision."""
        value = (command or "").strip()
        if not value:
            raise ValueError("指令不能为空")
        started = time.perf_counter()
        timings: dict[str, float] = {}

        route = classify_intent(self.client, value)
        timings["route_s"] = round(route.result.elapsed_s, 4)
        ack = generate_ack(self.client, value)
        timings["ack_s"] = round(ack.result.elapsed_s, 4)

        semantic = None
        if final_text is not None:
            semantic = reply_repeats_ack(self.client, ack.text, final_text)
            if semantic.result is not None:
                timings["same_s"] = round(semantic.result.elapsed_s, 4)
        vision = None
        if see or image_path is not None:
            vision = self.see(
                window_title=window_title,
                image_path=image_path,
                crop=crop,
                upscale=upscale,
                save_dir=save_dir,
            )
            timings["see_s"] = vision["elapsed_s"]
        timings["total_s"] = round(time.perf_counter() - started, 4)
        return {
            "command": value,
            "route": {
                "label": route.label,
                "needs_dsh": route.needs_dsh,
                "reason": route.reason,
                "parse_ok": route.parse_ok,
            },
            "ack": ack.text,
            "final": final_text,
            "same": semantic.same if semantic else None,
            "same_used_model": semantic.used_model if semantic else None,
            "vision": vision,
            "timings": timings,
        }
