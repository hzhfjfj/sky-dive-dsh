"""PySide6 main window: ASR + asynchronous model conversation + TTS."""

from __future__ import annotations

import logging
import threading
from dataclasses import replace
from datetime import datetime
from typing import Any

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ..audio.source import list_input_devices
from ..bootstrap import build_runtime
from ..config import AppPaths
from ..conversation.client import ModelSettings
from ..events import EventBus, UiEvent
from ..feedback.tts import (
    DEFAULT_EDGE_VOICE,
    EDGE_VOICES,
    TTS_PROVIDERS,
    TtsSettings,
    normalize_tts_settings,
    tts_provider_label,
    tts_voice_label,
)
from ..settings import AppSettings, SettingsStore, provider_defaults

LOGGER = logging.getLogger("voice_ring.ui")

_STATUS_STYLES = {
    "idle": ("#eef2f7", "#415269", "#718096"),
    "working": ("#fff7e6", "#8a5a00", "#f0a020"),
    "valid": ("#e8f7ef", "#11643b", "#1f9d55"),
    "invalid": ("#fdecec", "#8a1c1c", "#d64545"),
    "info": ("#e9f1ff", "#1b4b91", "#3b82f6"),
}


class ModelSettingsDialog(QDialog):
    def __init__(
        self,
        settings: ModelSettings,
        tts_settings: TtsSettings | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("模型与语音设置")
        self.setMinimumWidth(580)
        self._settings = settings
        self._tts_settings = normalize_tts_settings(tts_settings or TtsSettings())
        self._loading = True
        self._previous_provider = settings.provider

        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.provider_combo = QComboBox()
        self.provider_combo.addItem("OpenAI 兼容（DeepSeek 云 / 兼容 API）", "openai")
        self.provider_combo.addItem("Ollama 本地（原生 /api/chat）", "ollama")
        if settings.provider not in ("openai", "ollama"):
            self.provider_combo.addItem(f"{settings.provider}（当前配置）", settings.provider)
        index = self.provider_combo.findData(settings.provider)
        self.provider_combo.setCurrentIndex(index if index >= 0 else 0)
        self.provider_combo.currentIndexChanged.connect(self._on_provider_changed)
        form.addRow("协议", self.provider_combo)

        self.base_url_edit = QLineEdit(settings.base_url)
        self.base_url_edit.setPlaceholderText("例如 https://api.deepseek.com")
        form.addRow("接口地址", self.base_url_edit)
        self.model_edit = QLineEdit(settings.model)
        self.model_edit.setPlaceholderText("例如 deepseek-chat")
        form.addRow("模型", self.model_edit)
        self.api_key_edit = QLineEdit(settings.api_key)
        self.api_key_edit.setEchoMode(QLineEdit.Password)
        self.api_key_edit.setPlaceholderText("DeepSeek/兼容 API Key；留空使用环境变量")
        form.addRow("API Key", self.api_key_edit)
        self.max_turns_spin = QSpinBox()
        self.max_turns_spin.setRange(1, 100)
        self.max_turns_spin.setValue(int(settings.max_turns))
        self.max_turns_spin.setSuffix(" 轮")
        form.addRow("上下文轮数", self.max_turns_spin)

        self.system_prompt_edit = QPlainTextEdit(settings.system_prompt)
        self.system_prompt_edit.setMinimumHeight(140)
        self.system_prompt_edit.setPlaceholderText("系统提示词；可留空")
        form.addRow("系统提示词", self.system_prompt_edit)

        tts_caption = QLabel("语音合成（TTS）")
        tts_caption.setObjectName("fieldLabel")
        form.addRow(tts_caption)
        self.tts_provider_combo = QComboBox()
        for value, label in TTS_PROVIDERS:
            self.tts_provider_combo.addItem(label, value)
        if self._tts_settings.provider not in {v for v, _ in TTS_PROVIDERS}:
            self.tts_provider_combo.addItem(
                f"{self._tts_settings.provider}（当前配置）", self._tts_settings.provider
            )
        tts_index = self.tts_provider_combo.findData(self._tts_settings.provider)
        self.tts_provider_combo.setCurrentIndex(tts_index if tts_index >= 0 else 0)
        form.addRow("TTS 引擎", self.tts_provider_combo)

        self.tts_voice_combo = QComboBox()
        for value, label in EDGE_VOICES:
            self.tts_voice_combo.addItem(label, value)
        if self._tts_settings.voice not in {v for v, _ in EDGE_VOICES}:
            self.tts_voice_combo.addItem(
                f"{self._tts_settings.voice}（当前）", self._tts_settings.voice
            )
        voice_index = self.tts_voice_combo.findData(self._tts_settings.voice)
        self.tts_voice_combo.setCurrentIndex(voice_index if voice_index >= 0 else 0)
        form.addRow("TTS 音色", self.tts_voice_combo)

        self.tts_rate_combo = QComboBox()
        for value, label in (
            ("-10%", "稍慢（-10%）"),
            ("+0%", "正常"),
            ("+10%", "稍快（+10%）"),
            ("+20%", "较快（+20%）"),
        ):
            self.tts_rate_combo.addItem(label, value)
        rate_index = self.tts_rate_combo.findData(self._tts_settings.rate)
        self.tts_rate_combo.setCurrentIndex(rate_index if rate_index >= 0 else 1)
        form.addRow("TTS 语速", self.tts_rate_combo)
        layout.addLayout(form)

        hint = QLabel(
            "OpenAI 兼容：DeepSeek 云默认 https://api.deepseek.com / deepseek-chat。"
            "系统会按“系统提示词 + 历史交流 + 新内容”的顺序发送。"
            "Edge 神经语音更自然但需要联网；本地 VITS 离线、低延迟；"
            f"失败时回退 {tts_provider_label('sapi')}。"
        )
        hint.setWordWrap(True)
        hint.setObjectName("hint")
        layout.addWidget(hint)
        self._update_tts_controls()
        self.tts_provider_combo.currentIndexChanged.connect(self._update_tts_controls)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self._loading = False
        self._previous_provider = settings.provider

    def _update_tts_controls(self, _index: int | None = None) -> None:
        provider = self.tts_provider_combo.currentData()
        self.tts_voice_combo.setEnabled(provider == "edge")
        self.tts_rate_combo.setEnabled(provider in ("edge", "local"))

    def _on_provider_changed(self, _index: int) -> None:
        if self._loading:
            return
        new_provider = self.provider_combo.currentData()
        old_base, old_model = provider_defaults(self._previous_provider)
        new_base, new_model = provider_defaults(new_provider)
        if self.base_url_edit.text().strip() == old_base and self.model_edit.text().strip() == old_model:
            self.base_url_edit.setText(new_base)
            self.model_edit.setText(new_model)
        elif self.base_url_edit.text().strip() == old_base:
            self.base_url_edit.setText(new_base)
        self._previous_provider = str(new_provider)

    def accept(self) -> None:  # noqa: D401
        base_url = self.base_url_edit.text().strip()
        model = self.model_edit.text().strip()
        if not base_url or not model:
            QMessageBox.warning(self, "模型与语音设置", "接口地址和模型名称不能为空。")
            return
        super().accept()

    def result_settings(self) -> ModelSettings:
        return replace(
            self._settings,
            provider=str(self.provider_combo.currentData()),
            base_url=self.base_url_edit.text().strip(),
            model=self.model_edit.text().strip(),
            api_key=self.api_key_edit.text().strip(),
            system_prompt=self.system_prompt_edit.toPlainText().strip(),
            max_turns=int(self.max_turns_spin.value()),
        )

    def result_tts_settings(self) -> TtsSettings:
        return normalize_tts_settings(
            TtsSettings(
                provider=str(self.tts_provider_combo.currentData()),
                voice=str(self.tts_voice_combo.currentData()),
                rate=str(self.tts_rate_combo.currentData()),
            )
        )


class MainWindow(QMainWindow):
    def __init__(
        self,
        paths: AppPaths,
        *,
        settings_store: SettingsStore,
        settings: AppSettings,
        enable_noise_filter: bool = True,
        num_threads: int = 4,
    ) -> None:
        super().__init__()
        self.paths = paths
        self._settings_store = settings_store
        self._settings = settings
        self._enable_noise_filter = enable_noise_filter
        self._num_threads = num_threads

        self.events = EventBus()
        self._runtime = None
        self._running = False
        self._closing = False
        self._device_updating = False
        self._boot_lock = threading.Lock()
        self._boot_result = None

        self.setWindowTitle("Voice Ring · 语音对话")
        self.resize(1120, 860)
        self.setMinimumSize(940, 720)
        self._build_ui()
        self._apply_style()
        self._set_controls_ready(False)
        self._update_model_summary(settings.model)
        self._update_tts_summary(settings.tts)
        self.tts_check.setChecked(bool(settings.tts_enabled))
        self.tts_check.toggled.connect(self._on_tts_toggled)

        self._timer = QTimer(self)
        self._timer.setInterval(50)
        self._timer.timeout.connect(self._poll_events)
        self._timer.start()

        self._boot_thread = threading.Thread(
            target=self._bootstrap, name="voice-ring-bootstrap", daemon=True
        )
        self._boot_thread.start()

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        root = QWidget(self)
        root.setObjectName("root")
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(24, 20, 24, 20)
        outer.setSpacing(14)

        header = QHBoxLayout()
        title_box = QVBoxLayout()
        title = QLabel("Voice Ring")
        title.setObjectName("title")
        subtitle = QLabel("唤醒词锚定 ASR · Bloom 环境音过滤 · 环形上下文 · 异步大模型对话 · TTS")
        subtitle.setObjectName("subtitle")
        title_box.addWidget(title)
        title_box.addWidget(subtitle)
        header.addLayout(title_box)
        header.addStretch(1)
        self.pill = QLabel("正在加载模型")
        self.pill.setObjectName("pill")
        self.pill.setAlignment(Qt.AlignCenter)
        self.pill.setMinimumWidth(180)
        header.addWidget(self.pill)
        outer.addLayout(header)

        columns = QHBoxLayout()
        columns.setSpacing(16)
        left = QVBoxLayout()
        left.setSpacing(14)
        right = QVBoxLayout()
        right.setSpacing(14)
        columns.addLayout(left, 0)
        columns.addLayout(right, 1)
        outer.addLayout(columns, 1)

        # ---- listen controls ----
        control = QGroupBox("监听控制")
        cv = QVBoxLayout(control)
        cv.setSpacing(8)
        device_label = QLabel("麦克风")
        device_label.setObjectName("fieldLabel")
        cv.addWidget(device_label)
        device_row = QHBoxLayout()
        self.device_combo = QComboBox()
        self.device_combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.device_combo.currentIndexChanged.connect(self._on_device_changed)
        self.refresh_button = QPushButton("刷新")
        self.refresh_button.clicked.connect(self._refresh_devices)
        device_row.addWidget(self.device_combo, 1)
        device_row.addWidget(self.refresh_button)
        cv.addLayout(device_row)
        self.device_hint = QLabel("模型加载后可用")
        self.device_hint.setObjectName("hint")
        self.device_hint.setWordWrap(True)
        cv.addWidget(self.device_hint)

        self.start_button = QPushButton("开始监听")
        self.start_button.setObjectName("primary")
        self.start_button.clicked.connect(self._toggle_listen)
        cv.addWidget(self.start_button)

        self.tts_check = QCheckBox("TTS 播报模型回复")
        cv.addWidget(self.tts_check)
        self.tts_status = QLabel("TTS：等待初始化")
        self.tts_status.setObjectName("hint")
        self.tts_status.setWordWrap(True)
        cv.addWidget(self.tts_status)
        left.addWidget(control)

        # ---- model config ----
        model_box = QGroupBox("模型与语音")
        mv = QVBoxLayout(model_box)
        self.model_summary = QLabel("—")
        self.model_summary.setObjectName("hint")
        self.model_summary.setWordWrap(True)
        self.model_summary.setTextInteractionFlags(Qt.TextSelectableByMouse)
        mv.addWidget(self.model_summary)
        self.tts_summary = QLabel("TTS：—")
        self.tts_summary.setObjectName("hint")
        self.tts_summary.setWordWrap(True)
        mv.addWidget(self.tts_summary)
        model_buttons = QHBoxLayout()
        self.model_settings_button = QPushButton("模型与语音…")
        self.model_settings_button.clicked.connect(self._open_model_settings)
        self.clear_context_button = QPushButton("清空上下文")
        self.clear_context_button.clicked.connect(self._clear_context)
        model_buttons.addWidget(self.model_settings_button)
        model_buttons.addWidget(self.clear_context_button)
        mv.addLayout(model_buttons)
        self.context_label = QLabel("上下文 0 条")
        self.context_label.setObjectName("hint")
        mv.addWidget(self.context_label)
        left.addWidget(model_box)

        # ---- noise library ----
        noise_box = QGroupBox("环境音库（Bloom 预筛）")
        nv = QVBoxLayout(noise_box)
        self.noise_stats = QLabel("等待环境音库初始化")
        self.noise_stats.setObjectName("hint")
        self.noise_stats.setWordWrap(True)
        nv.addWidget(self.noise_stats)
        self.clear_noise_button = QPushButton("清空环境音库")
        self.clear_noise_button.clicked.connect(self._clear_noise)
        nv.addWidget(self.clear_noise_button)
        left.addWidget(noise_box)

        # ---- ring state ----
        ring_box = QGroupBox("环形缓存状态")
        rv = QVBoxLayout(ring_box)
        self.ring_label = QLabel("尚无语音段")
        self.ring_label.setObjectName("hint")
        self.ring_label.setWordWrap(True)
        rv.addWidget(self.ring_label)
        left.addWidget(ring_box)
        left.addStretch(1)

        # ---- conversation ----
        chat_box = QGroupBox("对话")
        chat_layout = QVBoxLayout(chat_box)
        self.chat_view = QPlainTextEdit()
        self.chat_view.setReadOnly(True)
        self.chat_view.setObjectName("chat")
        self.chat_view.setPlaceholderText("说“小D + 你想说的话”，模型回复会在这里显示并播报。")
        chat_layout.addWidget(self.chat_view)
        right.addWidget(chat_box, 3)

        # ---- last recognition ----
        result = QGroupBox("本次识别")
        rsv = QVBoxLayout(result)
        rsv.setSpacing(6)
        raw_caption = QLabel("ASR 原始文本")
        raw_caption.setObjectName("fieldLabel")
        rsv.addWidget(raw_caption)
        self.raw_label = self._result_label("—")
        rsv.addWidget(self.raw_label)
        content_caption = QLabel("发送给模型的内容（唤醒词已移除）")
        content_caption.setObjectName("fieldLabel")
        rsv.addWidget(content_caption)
        self.content_label = self._result_label("—")
        rsv.addWidget(self.content_label)
        reason_caption = QLabel("判定")
        reason_caption.setObjectName("fieldLabel")
        rsv.addWidget(reason_caption)
        self.reason_label = self._result_label("等待语音")
        self.reason_label.setObjectName("reason")
        rsv.addWidget(self.reason_label)
        self.tts_label = self._result_label("TTS：—")
        self.tts_label.setObjectName("tts")
        rsv.addWidget(self.tts_label)
        right.addWidget(result, 1)

        # ---- log ----
        log_box = QGroupBox("运行日志")
        lv = QVBoxLayout(log_box)
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(1500)
        self.log_view.setObjectName("log")
        lv.addWidget(self.log_view)
        right.addWidget(log_box, 2)

    @staticmethod
    def _result_label(text: str) -> QLabel:
        label = QLabel(text)
        label.setWordWrap(True)
        label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        label.setMinimumHeight(26)
        return label

    def _apply_style(self) -> None:
        self.setStyleSheet(
            """
            QWidget#root { background: #f4f7fb; }
            QLabel#title { font-size: 28px; font-weight: 700; color: #172033; }
            QLabel#subtitle { font-size: 12px; color: #64748b; }
            QLabel#pill { font-size: 14px; font-weight: 600; border-radius: 14px; padding: 7px 14px; }
            QGroupBox {
                background: #ffffff; border: 1px solid #dfe6f0; border-radius: 12px;
                margin-top: 12px; padding: 12px 14px 12px 14px;
                font-weight: 600; color: #334155;
            }
            QGroupBox::title { subcontrol-origin: margin; left: 14px; padding: 0 6px; }
            QLabel#fieldLabel { color: #64748b; font-size: 11px; font-weight: 600; }
            QLabel#hint { color: #64748b; font-size: 12px; font-weight: 400; }
            QLabel#reason { background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 8px; font-weight: 500; }
            QLabel#tts { background: #eef6ff; border: 1px solid #d7e7ff; border-radius: 8px; padding: 8px; color: #174a86; font-weight: 600; }
            QPushButton { background: #eef2f8; border: 1px solid #d7dfeb; border-radius: 8px; padding: 8px 14px; color: #1f2d3d; }
            QPushButton:hover { background: #e2e8f2; }
            QPushButton:disabled { color: #9aa7b8; background: #f2f5f9; }
            QPushButton#primary { background: #2563eb; color: white; border: none; font-weight: 700; padding: 10px; }
            QPushButton#primary:hover { background: #1d4ed8; }
            QPushButton#primary:disabled { background: #a9bce6; }
            QComboBox, QLineEdit { padding: 6px 8px; border: 1px solid #d7dfeb; border-radius: 6px; background: white; }
            QPlainTextEdit#log { background: #0f172a; color: #d7e3f4; border: none; border-radius: 8px; padding: 8px; font-family: Consolas, 'Cascadia Mono', monospace; font-size: 12px; }
            QPlainTextEdit#chat { background: #fbfdff; border: 1px solid #e4ebf4; border-radius: 8px; padding: 10px; font-size: 13px; color: #172033; }
            QCheckBox { color: #334155; }
            """
        )

    # ------------------------------------------------------------------ bootstrap
    def _bootstrap(self) -> None:
        try:
            runtime = build_runtime(
                self.paths,
                self.events,
                model_settings=self._settings.model,
                tts_settings=self._settings.tts,
                tts_enabled=self._settings.tts_enabled,
                enable_noise_filter=self._enable_noise_filter,
                num_threads=self._num_threads,
            )
        except Exception as exc:  # noqa: BLE001
            LOGGER.exception("runtime bootstrap failed")
            self.events.emit("bootstrap_error", f"模型/运行时加载失败：{exc}")
            return
        with self._boot_lock:
            self._boot_result = runtime
            closing = self._closing
        if closing:
            try:
                runtime.close()
            except Exception:  # noqa: BLE001
                pass
            return
        self.events.emit("bootstrap_ok", "离线识别模型已就绪")

    # ------------------------------------------------------------------ controls
    def _set_controls_ready(self, ready: bool) -> None:
        self.start_button.setEnabled(ready)
        self.clear_noise_button.setEnabled(ready)
        self.tts_check.setEnabled(ready)
        self.model_settings_button.setEnabled(ready)
        self.clear_context_button.setEnabled(ready)
        self.refresh_button.setEnabled(True)

    def _refresh_devices(self) -> None:
        previous = self.device_combo.currentData()
        devices = list_input_devices()
        self._device_updating = True
        self.device_combo.blockSignals(True)
        self.device_combo.clear()
        self.device_combo.addItem("默认输入设备（系统选择）", None)
        for device in devices:
            self.device_combo.addItem(device.label(), device.index)
        index = self.device_combo.findData(previous)
        self.device_combo.setCurrentIndex(index if index >= 0 else 0)
        self.device_combo.blockSignals(False)
        self._device_updating = False
        if devices:
            self.device_hint.setText(f"找到 {len(devices)} 个输入设备")
        else:
            self.device_hint.setText("未找到麦克风；请检查 Windows 声音设置或 sounddevice")
            self._append_log("未找到可用麦克风设备")
        self._apply_device_selection()

    def _on_device_changed(self, _index: int) -> None:
        if self._device_updating:
            return
        self._apply_device_selection()

    def _apply_device_selection(self) -> None:
        if self._runtime is None or self._running:
            return
        try:
            self._runtime.set_input_device(self.device_combo.currentData())
        except Exception as exc:  # noqa: BLE001
            self._append_log(f"切换麦克风失败：{exc}")

    def _toggle_listen(self) -> None:
        if self._runtime is None:
            return
        if self._running:
            self._runtime.stop()
            self._running = False
            self.start_button.setText("开始监听")
            self.device_combo.setEnabled(True)
            self.refresh_button.setEnabled(True)
            return
        ok, message = self._runtime.start()
        if not ok:
            self._append_log(message)
            return
        self._running = True
        self.start_button.setText("停止监听")
        self.device_combo.setEnabled(False)
        self.refresh_button.setEnabled(False)

    def _update_model_summary(self, settings: ModelSettings) -> None:
        provider = "OpenAI 兼容" if settings.provider in ("openai", "deepseek") else (
            "Ollama 本地" if settings.provider == "ollama" else settings.provider
        )
        self.model_summary.setText(
            f"{provider} · {settings.model}\n{settings.base_url}"
        )

    def _update_tts_summary(self, settings: TtsSettings) -> None:
        if settings.provider == "sapi":
            self.tts_summary.setText(f"TTS：{tts_provider_label('sapi')}")
        else:
            self.tts_summary.setText(
                f"TTS：{tts_provider_label(settings.provider)}\n"
                f"音色：{tts_voice_label(settings.voice)}"
            )

    def _open_model_settings(self) -> None:
        if self._runtime is None:
            return
        dialog = ModelSettingsDialog(self._settings.model, self._settings.tts, self)
        if dialog.exec() != QDialog.Accepted:
            return
        model_settings = dialog.result_settings()
        tts_settings = dialog.result_tts_settings()
        self._settings = replace(
            self._settings, model=model_settings, tts=tts_settings
        )
        ok, warning = self._settings_store.save(self._settings)
        if not ok:
            self._append_log(warning)
            QMessageBox.warning(self, "保存设置", warning)
        elif warning:
            self._append_log(warning)
        self._runtime.update_model_settings(model_settings)
        self._runtime.update_tts_settings(tts_settings)
        self._update_model_summary(model_settings)
        self._update_tts_summary(tts_settings)
        self._append_log(
            f"模型设置已更新：{model_settings.provider} / {model_settings.model}；"
            f"TTS：{tts_settings.provider} / {tts_settings.voice}"
        )

    def _clear_context(self) -> None:
        if self._runtime is None:
            return
        self._runtime.clear_context()
        self.chat_view.clear()
        self._append_log("对话上下文已清空")

    def _on_tts_toggled(self, checked: bool) -> None:
        self._settings = replace(self._settings, tts_enabled=bool(checked))
        if self._runtime is not None:
            self._runtime.set_tts_enabled(bool(checked))
        self._settings_store.save(self._settings)
        self._append_log("TTS 回复播报已" + ("开启" if checked else "关闭"))

    def _clear_noise(self) -> None:
        if self._runtime is None:
            return
        description = self._runtime.clear_noise_library()
        self.noise_stats.setText(description)
        self._append_log("环境音库已清空，后续遇到的新背景会重新学习")

    # ------------------------------------------------------------------ events
    def _poll_events(self) -> None:
        for event in self.events.drain():
            self._handle_event(event)

    def _handle_event(self, event: UiEvent) -> None:
        kind = event.kind
        data = event.data
        if kind == "bootstrap_ok":
            with self._boot_lock:
                runtime = self._boot_result
            if runtime is None or self._closing:
                return
            self._runtime = runtime
            self._set_controls_ready(True)
            self._refresh_devices()
            self.noise_stats.setText(runtime.noise_description())
            self.context_label.setText(f"上下文 {runtime.conversation.context_count} 条")
            self._set_pill("模型就绪 · 待启动", "info")
            self._append_log("模型加载完成；点击“开始监听”")
            return
        if kind == "bootstrap_error":
            self._set_pill("加载失败", "invalid")
            self.reason_label.setText(event.message)
            self._append_log(event.message)
            return
        if kind == "state":
            self._handle_state(data.get("state", ""), event.message)
            return
        if kind == "log":
            self._append_log(event.message)
            return
        if kind == "recognition":
            self._handle_recognition(data, event.message)
            return
        if kind == "pending":
            self._set_pill("有效 · 1 秒去重窗口", "valid")
            self.reason_label.setText(event.message)
            self._append_log(event.message)
            return
        if kind == "voice_input":
            self._append_log(event.message)
            self.reason_label.setText(event.message)
            return
        if kind == "user_message":
            self._append_chat("你", str(data.get("content", "")))
            self._set_pill("模型思考中…", "working")
            return
        if kind == "model_pending":
            self._set_pill("模型思考中…", "working")
            self.reason_label.setText(event.message)
            self._append_log(event.message)
            return
        if kind == "assistant_message":
            reply = str(event.message or "")
            self._append_chat("助手", reply)
            self._set_pill("已回复", "valid")
            self.reason_label.setText("模型已回复" + (
                f"（{(data.get('duration_ms', 0) / 1000.0):.2f}s）"
                if data.get("duration_ms") is not None
                else ""
            ))
            self._append_log(f"模型回复：{reply}")
            return
        if kind == "model_error":
            self._set_pill("模型失败", "invalid")
            self.reason_label.setText(event.message)
            self._append_chat("系统", event.message)
            self._append_log(event.message)
            return
        if kind == "context":
            self.context_label.setText(str(event.message))
            return
        if kind == "context_cleared":
            self.chat_view.clear()
            self.context_label.setText("上下文 0 条")
            self._append_chat("系统", "对话上下文已清空")
            return
        if kind == "model_settings":
            try:
                if self._runtime is not None:
                    self._update_model_summary(self._runtime.conversation.settings)
            except Exception:  # noqa: BLE001
                pass
            return
        if kind == "ring":
            chunks = int(data.get("chunks", 0))
            ms = int(data.get("audio_ms", 0))
            active = int(data.get("active_start_seq", -1))
            read_seq = data.get("read_seq", 0)
            self.ring_label.setText(
                f"环形 {chunks}/64 块 · {ms / 1000:.1f}s\n"
                f"read_seq={read_seq} · 唤醒锚点="
                + (str(active) if active >= 0 else "未锁定")
            )
            return
        if kind == "noise":
            self._update_noise_stats()
            return
        if kind == "tts":
            if event.message:
                self.tts_label.setText("TTS：" + event.message)
            return
        if kind == "tts_status":
            self.tts_status.setText("TTS：" + event.message)
            self._append_log(event.message)
            return

    def _handle_state(self, state: str, message: str) -> None:
        if state == "starting":
            self._set_pill("正在启动", "working")
        elif state == "listening":
            self._set_pill("监听中", "info")
        elif state == "stopped":
            self._set_pill("已停止", "idle")
        elif state == "error":
            self._set_pill("启动失败", "invalid")
            self._append_log(message)
            if self._running:
                self._running = False
                self.start_button.setText("开始监听")
                self.device_combo.setEnabled(True)
                self.refresh_button.setEnabled(True)
        elif state == "speech_start":
            self._set_pill("正在听…", "working")
        elif state == "noise_drop":
            self._set_pill("环境音 · 已过滤", "idle")
        if message:
            self._append_log(message)

    def _handle_recognition(self, data: dict[str, Any], message: str) -> None:
        raw = str(data.get("raw", ""))
        content = str(data.get("normalized", ""))
        stage = str(data.get("stage", ""))
        valid = bool(data.get("valid", False))
        if raw:
            self.raw_label.setText(raw)
        if content:
            self.content_label.setText(content)
        self.reason_label.setText(message)
        if valid:
            self._set_pill("有效", "valid")
        elif stage in ("no_wake", "incomplete"):
            self._set_pill("无效 · 继续等待", "working")
        elif stage == "garbage":
            self._set_pill("无效 · 垃圾/复读", "invalid")
        elif stage == "time":
            self._set_pill("无效 · 超过 3 秒", "invalid")
        else:
            self._set_pill("无效", "invalid")
        self._append_log(f"[{stage}] {message}" + (f"：{raw}" if raw else ""))

    def _update_noise_stats(self) -> None:
        if self._runtime is None:
            return
        self.noise_stats.setText(self._runtime.noise_description())
        self._append_log("环境音库：" + self._runtime.noise_description())

    # ------------------------------------------------------------------ helpers
    def _set_pill(self, text: str, state: str) -> None:
        bg, fg, border = _STATUS_STYLES.get(state, _STATUS_STYLES["idle"])
        self.pill.setText(text)
        self.pill.setStyleSheet(
            f"background:{bg}; color:{fg}; border:1px solid {border}; "
            "border-radius:14px; padding:7px 14px; font-size:14px; font-weight:600;"
        )

    def _append_chat(self, speaker: str, text: str) -> None:
        if not text:
            return
        self.chat_view.appendPlainText(f"{speaker}：{text}")
        self.chat_view.appendPlainText("")

    def _append_log(self, message: str) -> None:
        if not message:
            return
        timestamp = datetime.now().strftime("%H:%M:%S.%f")[:-3]
        self.log_view.appendPlainText(f"[{timestamp}] {message}")
        LOGGER.info(message)

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        self._closing = True
        self._timer.stop()
        runtime = self._runtime
        if runtime is not None:
            try:
                runtime.close()
            except Exception:  # noqa: BLE001
                LOGGER.exception("runtime close failed")
        event.accept()
