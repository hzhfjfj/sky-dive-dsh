# sky-dive-dsh DSH 插件

Sky Dive 的 DSH 版插件：给 DSH 加上眼睛、耳朵、嘴巴和本地小脑。插件负责启动、停止 sky-dive-dsh 后端；插件显示名、包名和行 id 都是 `sky-dive-dsh`。

## 提供什么

- **耳朵**：麦克风采集、VAD、唤醒词和离线 ASR（sherpa-onnx Paraformer-small）。
- **嘴巴**：把 DSH 最终回复交给 TTS 播报（Edge / 系统语音：Windows SAPI 或 macOS `say` / 可选本地 VITS），支持分段、打断和 Markdown 清理。
- **本地小脑**：Ollama `qwen3.5:4b` 生成前置确认、快速路由和语义判重；不可用时降级到 Voice Ring 模型配置。
- **眼睛**：同一项目的 `vision_eye/` 模块提供屏幕捕获和视觉模型适配；本插件启动的后端在读取画面时使用 `cerebellumModel` / `cerebellumHost` 配置的 Ollama 视觉模型。
- **DSH 桥**：把识别到的语音命令注入当前 DSH 会话；DSH 正在执行时，新语音会取消当前回合并开始新指令；最终回复回传 Voice Ring。
- **状态与设置**：右侧状态面板和数据目录沿用原有实现（`127.0.0.1:8765`；Windows 数据目录 `%LOCALAPPDATA%\VoiceRingPython`，macOS 为 `~/.voiceringpython`）。

## 依赖

- Windows 10/11 或 macOS（Apple Silicon 已验证；macOS 的 Vision OCR 需 `xcode-select --install`）、Python 3.10+（本仓库的 `.venv`）
- `models/asr` 和 `models/vad` 中的耳朵模型
- Ollama 和 `qwen3.5:4b`（本地小脑 + 视觉）
- DSH 桌面版

## 安装形态

本插件自带语音后端。启用前停用其他占用麦克风或 `8765` 端口的语音插件，避免争用端口和麦克风。

插件配置项：

- `projectDir`：sky-dive-dsh 项目目录（默认是本插件目录的上级目录）
- `pythonExe`：项目的 Python（默认 Windows：`.venv\Scripts\python.exe`，macOS：`.venv/bin/python`，相对 `projectDir`）
- `cerebellumModel`：本地小脑 / 集成视觉模型（默认 `qwen3.5:4b`）
- `cerebellumHost`：Ollama 地址（默认 `http://127.0.0.1:11434`）
- `cerebellumEnabled`：是否启用本地小脑（默认 `true`）
- `dataDir`：可选数据目录

后台会启动 Voice Ring 后端；如果 `8765` 已经有桥在运行，则附着而不重复启动。

插件启动后会读取后端 `/status` 做健康检查（监听状态、麦克风输入块/重连次数、小脑、TTS），并在运行期间持续监控。如果麦克风输入块长期不增长而后端还在不断重连输入流，插件会重启一次整个后端（带冷却时间），以修复“流还在但收不到音频回调”的情况。附着到外部手动启动的后端时不会强杀它，只记录告警。

## 注意

- 本地小脑和视觉模型预热需要时间；冷启动期间会回退到兼容实现或平台 OCR（Windows OCR / macOS Vision）。
- 语义判重只对较短正文使用本地模型；长正文仍按分段队列播报。
- 插件不保存 DSH 主模型配置；主模型、会话和工具执行由 DSH 负责。
- 详细模型配置见仓库根目录的 README。
