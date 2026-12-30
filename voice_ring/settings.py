"""Persistent application settings (model endpoint, system prompt, TTS flag).

Non-secret model settings are stored as JSON. The API key is kept in the
Windows DPAPI blob or the macOS login keychain when available; it is never
written in plaintext. Environment variables (VOICE_RING_API_KEY /
DEEPSEEK_API_KEY / OPENAI_API_KEY) are used when no stored key exists.
"""

from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Mapping

from .conversation.client import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    DEFAULT_SYSTEM_PROMPT,
    OLLAMA_BASE_URL,
    ModelSettings,
    normalize_provider,
)
from .feedback.tts import DEFAULT_EDGE_VOICE, TtsSettings, normalize_tts_settings

PROVIDER_DEFAULTS = {
    "openai": (DEFAULT_BASE_URL, DEFAULT_MODEL),
    "ollama": (OLLAMA_BASE_URL, "qwen2.5:7b"),
    "echo": ("local://echo", "echo"),
}
PROVIDER_CHOICES = (
    ("openai", "OpenAI 兼容（DeepSeek 云 / 兼容 API）"),
    ("ollama", "Ollama 本地（原生 /api/chat）"),
)
_ENV_KEYS = {
    "openai": ("DEEPSEEK_API_KEY", "OPENAI_API_KEY"),
    "ollama": ("OLLAMA_API_KEY",),
    "echo": (),
}

_KEYCHAIN_SERVICE = os.environ.get("VOICE_RING_KEYCHAIN_SERVICE") or "VoiceRingPython"
_KEYCHAIN_ACCOUNT = "model-api-key"
_KEYCHAIN_TOKEN = f"keychain:{_KEYCHAIN_SERVICE}:{_KEYCHAIN_ACCOUNT}"


def _keychain_store(value: str) -> bool:
    try:
        result = subprocess.run(
            [
                "/usr/bin/security",
                "add-generic-password",
                "-U",
                "-s",
                _KEYCHAIN_SERVICE,
                "-a",
                _KEYCHAIN_ACCOUNT,
                "-w",
                value,
            ],
            capture_output=True,
            text=True,
            timeout=15,
        )
        return result.returncode == 0
    except Exception:  # noqa: BLE001
        return False


def _keychain_load() -> str | None:
    try:
        result = subprocess.run(
            [
                "/usr/bin/security",
                "find-generic-password",
                "-s",
                _KEYCHAIN_SERVICE,
                "-a",
                _KEYCHAIN_ACCOUNT,
                "-w",
            ],
            capture_output=True,
            text=True,
            timeout=15,
        )
    except Exception:  # noqa: BLE001
        return None
    if result.returncode != 0:
        return None
    value = result.stdout.rstrip("\n")
    return value or None


def _protect_secret(value: str) -> str | None:
    if not value:
        return None
    if sys.platform == "darwin":
        return _KEYCHAIN_TOKEN if _keychain_store(value) else None
    if sys.platform != "win32":
        return None
    try:
        import win32crypt
    except Exception:  # noqa: BLE001
        return None
    try:
        blob = win32crypt.CryptProtectData(
            value.encode("utf-8"),
            "VoiceRing model API key",
            None,
            None,
            None,
            0,
        )
        return base64.b64encode(blob).decode("ascii")
    except Exception:  # noqa: BLE001
        return None


def _unprotect_secret(token: str) -> str | None:
    if not token:
        return None
    if token.startswith("keychain:"):
        return _keychain_load() if sys.platform == "darwin" else None
    try:
        import win32crypt

        blob = base64.b64decode(token.encode("ascii"))
        _, data = win32crypt.CryptUnprotectData(blob, None, None, None, 0)
        return data.decode("utf-8")
    except Exception:  # noqa: BLE001
        return None


@dataclass(frozen=True)
class AppSettings:
    model: ModelSettings = field(default_factory=ModelSettings)
    tts_enabled: bool = True
    tts: TtsSettings = field(default_factory=TtsSettings)


def _env_api_key(provider: str, env: Mapping[str, str]) -> str:
    for name in _ENV_KEYS.get(normalize_provider(provider), ()):
        value = env.get(name)
        if value:
            return value
    return ""


def default_model_settings(env: Mapping[str, str] | None = None) -> ModelSettings:
    env = os.environ if env is None else env
    provider = normalize_provider(env.get("VOICE_RING_MODEL_PROVIDER", "openai"))
    preset_base, preset_model = PROVIDER_DEFAULTS.get(provider, PROVIDER_DEFAULTS["openai"])
    base_url = env.get("VOICE_RING_BASE_URL") or preset_base
    model = env.get("VOICE_RING_MODEL") or preset_model
    api_key = env.get("VOICE_RING_API_KEY") or _env_api_key(provider, env)
    return ModelSettings(
        provider=provider,
        base_url=base_url,
        model=model,
        api_key=api_key,
        system_prompt=DEFAULT_SYSTEM_PROMPT,
    )


class SettingsStore:
    def __init__(self, data_dir: Path, env: Mapping[str, str] | None = None) -> None:
        self.data_dir = Path(data_dir)
        self.path = self.data_dir / "settings.json"
        self.env = os.environ if env is None else env

    def load(self) -> tuple[AppSettings, str]:
        defaults = default_model_settings(self.env)
        warning = ""
        if not self.path.is_file():
            return (
                AppSettings(model=defaults, tts_enabled=True, tts=TtsSettings()),
                warning,
            )
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            return (
                AppSettings(model=defaults, tts_enabled=True, tts=TtsSettings()),
                f"设置文件损坏，已使用默认值：{exc}",
            )
        if not isinstance(raw, dict):
            return (
                AppSettings(model=defaults, tts_enabled=True, tts=TtsSettings()),
                "设置文件格式错误，已使用默认值",
            )
        model_raw = raw.get("model") if isinstance(raw.get("model"), dict) else {}
        provider = normalize_provider(str(model_raw.get("provider") or defaults.provider))
        base_url = str(model_raw.get("base_url") or defaults.base_url)
        model = str(model_raw.get("model") or defaults.model)
        system_prompt = str(
            model_raw.get("system_prompt")
            if model_raw.get("system_prompt") is not None
            else defaults.system_prompt
        )
        try:
            temperature = float(model_raw.get("temperature", defaults.temperature))
        except (TypeError, ValueError):
            temperature = defaults.temperature
        try:
            timeout_s = float(model_raw.get("timeout_s", defaults.timeout_s))
        except (TypeError, ValueError):
            timeout_s = defaults.timeout_s
        try:
            max_turns = int(model_raw.get("max_turns", defaults.max_turns))
        except (TypeError, ValueError):
            max_turns = defaults.max_turns
        try:
            max_tokens = int(model_raw.get("max_tokens", defaults.max_tokens))
        except (TypeError, ValueError):
            max_tokens = defaults.max_tokens
        max_turns = max(1, min(200, max_turns))
        max_tokens = max(32, min(8192, max_tokens))
        timeout_s = max(5.0, min(600.0, timeout_s))

        api_key = ""
        token = model_raw.get("api_key_enc")
        if isinstance(token, str) and token:
            decrypted = _unprotect_secret(token)
            if decrypted:
                api_key = decrypted
            else:
                warning = "API Key 解密失败，已改用环境变量/空密钥"
        if not api_key:
            api_key = _env_api_key(provider, self.env)
        tts_enabled = bool(raw.get("tts_enabled", True))
        tts_raw = raw.get("tts") if isinstance(raw.get("tts"), dict) else {}
        tts_settings = normalize_tts_settings(
            TtsSettings(
                provider=str(tts_raw.get("provider") or "edge"),
                voice=str(tts_raw.get("voice") or DEFAULT_EDGE_VOICE),
                rate=str(tts_raw.get("rate") or "+0%"),
            )
        )
        model_settings = ModelSettings(
            provider=provider,
            base_url=base_url,
            model=model,
            api_key=api_key,
            system_prompt=system_prompt,
            temperature=max(0.0, min(2.0, temperature)),
            timeout_s=timeout_s,
            max_turns=max_turns,
            max_tokens=max_tokens,
        )
        return (
            AppSettings(
                model=model_settings,
                tts_enabled=tts_enabled,
                tts=tts_settings,
            ),
            warning,
        )

    def save(self, settings: AppSettings) -> tuple[bool, str]:
        try:
            self.data_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            return False, f"无法创建设置目录：{exc}"
        model_dict = asdict(settings.model)
        api_key = str(model_dict.pop("api_key", "") or "")
        warning = ""
        if api_key:
            token = _protect_secret(api_key)
            if token:
                model_dict["api_key_enc"] = token
            else:
                warning = "系统安全存储（DPAPI/钥匙串）不可用，API Key 未落盘；本次运行仍会使用"
        payload = {
            "model": model_dict,
            "tts_enabled": bool(settings.tts_enabled),
            "tts": asdict(normalize_tts_settings(settings.tts)),
        }
        tmp = self.path.with_name(self.path.name + ".tmp")
        try:
            with open(tmp, "w", encoding="utf-8") as fp:
                json.dump(payload, fp, ensure_ascii=False, indent=2)
                fp.flush()
                os.fsync(fp.fileno())
            os.replace(tmp, self.path)
        except OSError as exc:
            try:
                tmp.unlink()
            except OSError:
                pass
            return False, f"保存设置失败：{exc}"
        return True, warning

    @staticmethod
    def provider_defaults(provider: str) -> tuple[str, str]:
        return PROVIDER_DEFAULTS.get(normalize_provider(provider), (DEFAULT_BASE_URL, DEFAULT_MODEL))


def provider_defaults(provider: str) -> tuple[str, str]:
    return SettingsStore.provider_defaults(provider)


def with_tts_enabled(settings: AppSettings, enabled: bool) -> AppSettings:
    return replace(settings, tts_enabled=bool(enabled))
