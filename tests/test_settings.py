from __future__ import annotations

import json
import sys
from dataclasses import replace

import pytest

from voice_ring.conversation.client import ModelSettings
from voice_ring.feedback.tts import DEFAULT_EDGE_VOICE, TtsSettings
from voice_ring.settings import (
    AppSettings,
    SettingsStore,
    default_model_settings,
    with_tts_enabled,
)


def test_defaults_from_environment(tmp_path):
    store = SettingsStore(tmp_path, env={"DEEPSEEK_API_KEY": "env-key"})
    settings, warning = store.load()
    assert warning == ""
    assert settings.model.provider == "openai"
    assert settings.model.base_url == "https://api.deepseek.com"
    assert settings.model.model == "deepseek-chat"
    assert settings.model.api_key == "env-key"
    assert settings.tts_enabled is True
    assert settings.tts.provider == "edge"
    assert settings.tts.voice == DEFAULT_EDGE_VOICE


def test_environment_overrides_provider_and_model(tmp_path):
    store = SettingsStore(
        tmp_path,
        env={
            "VOICE_RING_MODEL_PROVIDER": "ollama",
            "VOICE_RING_BASE_URL": "http://127.0.0.1:11434",
            "VOICE_RING_MODEL": "qwen2.5:7b",
            "OLLAMA_API_KEY": "",
        },
    )
    settings, _ = store.load()
    assert settings.model.provider == "ollama"
    assert settings.model.model == "qwen2.5:7b"
    assert settings.model.base_url == "http://127.0.0.1:11434"


def test_save_roundtrip_and_api_key_is_not_plaintext(tmp_path, monkeypatch):
    # Do not touch the developer's real credential store from a unit test.
    monkeypatch.setattr("voice_ring.settings._protect_secret", lambda value: None)
    store = SettingsStore(tmp_path, env={})
    settings = AppSettings(
        model=ModelSettings(
            provider="openai",
            base_url="https://example.test/v1",
            model="deepseek-chat",
            api_key="sk-secret-value",
            system_prompt="自定义提示词",
            max_turns=7,
            temperature=0.2,
        ),
        tts_enabled=False,
    )
    ok, message = store.save(settings)
    assert ok
    raw_text = store.path.read_text(encoding="utf-8")
    assert "sk-secret-value" not in raw_text
    raw = json.loads(raw_text)
    assert raw["tts_enabled"] is False
    assert raw["model"]["model"] == "deepseek-chat"
    assert raw["model"]["system_prompt"] == "自定义提示词"
    assert raw["model"]["max_turns"] == 7

    loaded, warning = store.load()
    assert loaded.tts_enabled is False
    assert loaded.model.base_url == "https://example.test/v1"
    assert loaded.model.system_prompt == "自定义提示词"
    assert loaded.model.max_turns == 7
    # DPAPI is available on the target Windows host; otherwise the key is
    # intentionally not written and a warning explains that.
    if "api_key_enc" in raw["model"]:
        assert loaded.model.api_key == "sk-secret-value"
    else:
        assert "DPAPI" in message or "钥匙串" in message
        assert loaded.model.api_key == ""


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Keychain test")
def test_macos_keychain_roundtrip_uses_security_cli(monkeypatch):
    calls: list[list[str]] = []

    class Result:
        def __init__(self, returncode: int, stdout: str = "") -> None:
            self.returncode = returncode
            self.stdout = stdout
            self.stderr = ""

    def fake_run(args, **_kwargs):
        calls.append(list(args))
        if "add-generic-password" in args:
            return Result(0)
        if "find-generic-password" in args:
            return Result(0, "sk-from-keychain\n")
        return Result(1)

    monkeypatch.setattr("voice_ring.settings.subprocess.run", fake_run)
    from voice_ring.settings import _protect_secret, _unprotect_secret

    token = _protect_secret("sk-from-keychain")
    assert token and token.startswith("keychain:")
    assert "sk-from-keychain" in calls[0]
    assert calls[0][1] == "add-generic-password"
    assert token not in calls[0]  # marker, not the secret

    assert _unprotect_secret(token) == "sk-from-keychain"
    assert calls[1][1] == "find-generic-password"


def test_corrupt_settings_file_falls_back_to_defaults(tmp_path):
    store = SettingsStore(tmp_path, env={})
    store.path.write_text("{not valid json", encoding="utf-8")
    settings, warning = store.load()
    assert "损坏" in warning
    assert settings.model.provider == "openai"
    assert settings.model.api_key == ""


def test_load_ignores_unknown_fields_and_clamps(tmp_path):
    data = {
        "model": {
            "provider": "openai",
            "base_url": "https://api.deepseek.com",
            "model": "deepseek-chat",
            "max_turns": 9999,
            "max_tokens": 1,
            "temperature": 9,
            "unknown": "ignored",
        },
        "tts_enabled": True,
        "extra": {"x": 1},
    }
    store = SettingsStore(tmp_path, env={})
    store.path.write_text(json.dumps(data), encoding="utf-8")
    settings, _ = store.load()
    assert settings.model.max_turns == 200
    assert settings.model.max_tokens == 32
    assert settings.model.temperature == 2.0


def test_tts_settings_roundtrip_and_legacy_default(tmp_path):
    store = SettingsStore(tmp_path, env={})
    chosen = TtsSettings(
        provider="edge", voice="zh-CN-YunxiNeural", rate="+10%"
    )
    settings = AppSettings(
        model=default_model_settings({}),
        tts_enabled=True,
        tts=chosen,
    )
    ok, _ = store.save(settings)
    assert ok
    loaded, _ = store.load()
    assert loaded.tts == chosen
    raw = json.loads(store.path.read_text(encoding="utf-8"))
    assert raw["tts"] == {
        "provider": "edge",
        "voice": "zh-CN-YunxiNeural",
        "rate": "+10%",
    }

    # Old settings files had no "tts" section: default to the natural voice.
    legacy = json.loads(store.path.read_text(encoding="utf-8"))
    legacy.pop("tts")
    store.path.write_text(json.dumps(legacy), encoding="utf-8")
    loaded, _ = store.load()
    assert loaded.tts.provider == "edge"
    assert loaded.tts.voice == DEFAULT_EDGE_VOICE


def test_invalid_tts_settings_are_normalized(tmp_path):
    store = SettingsStore(tmp_path, env={})
    raw = {
        "model": {"provider": "openai", "base_url": "https://api.deepseek.com", "model": "deepseek-chat"},
        "tts": {"provider": "not-a-provider", "voice": "", "rate": "fast"},
    }
    store.path.write_text(json.dumps(raw), encoding="utf-8")
    loaded, _ = store.load()
    assert loaded.tts.provider == "edge"
    assert loaded.tts.voice == DEFAULT_EDGE_VOICE
    assert loaded.tts.rate == "+0%"


def test_with_tts_enabled_returns_new_settings():
    settings = AppSettings(model=default_model_settings({}))
    updated = with_tts_enabled(settings, False)
    assert updated.tts_enabled is False
    assert settings.tts_enabled is True
    assert replace(settings, tts_enabled=False).tts_enabled is False
    assert settings.tts.provider == "edge"
