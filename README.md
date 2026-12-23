# sky-dive-dsh

Voice Ring 小脑的 DSH 语音插件与本地运行时。

Windows 10/11 上的本地语音对话前端，作为 DeepSeek Harness（DSH）的语音插件运行：

```text
麦克风 → 16 kHz PCM → VAD/环境音门控 → 唤醒词 + 离线 ASR
      → 本地小脑（Ollama）快速判断
      → DSH 当前会话执行任务
      → 最终回复回传 Voice Ring → TTS 播报
```

语音命令会注入当前 DSH 会话；语音不会替代或绕过 DSH 的会话、模型和工具。Voice Ring 负责耳朵、嘴巴、本地小脑和直播伴侣互动。

## 功能

- **唤醒词**：默认“小D”，支持近音/常见 ASR 误识别形式；唤醒词后才是发送给 DSH 的内容。
- **离线语音识别**：sherpa-onnx Paraformer-small，适用 Windows CPU。
- **语音输入前端**：64 块环形缓存、Silero VAD、Bloom 环境音过滤、3 秒时效和 300 毫秒去重，避免机器噪声和上一轮唤醒词误触发。
- **DSH 语音桥**：识别后先把语音命令追加到当前 DSH 会话；DSH 正在执行时新语音会取消当前回合并发起新指令。命令完成后，最终回复回传 Voice Ring 播报。
- **本地小脑**：Ollama `qwen3.5:4b` 负责前置确认、语义判重、意图路由和直播观众识别兜底；本地模型不可用时自动回退。
- **TTS**：Edge 神经语音（默认，需联网）、Windows SAPI 离线回退、可选本地 VITS；支持长回复分段队列、打断旧播报和清理 Markdown。
- **直播伴侣互动**：读取直播伴侣“互动消息”中的“来了”提示，自动播报新观众欢迎词，30 秒冷却；使用本地视觉/Windows OCR，失败时回退。
- **暖场问答**：默认关闭。打开后冷场超过 5 秒，小脑向用户提问；用户真实声音回答会立即打断播报并进入本地问答。
- **设置与隐私**：API Key 使用 Windows DPAPI 加密；语音桥只绑定 `127.0.0.1`；运行数据不随仓库发布。
- **DSH 插件**：`dsh-plugin/` 提供本地 DSH 插件包，负责启动/停止 Voice Ring 后端。

## 环境要求

- Windows 10/11
- Python 3.10+（已在 Python 3.12 上测试）
- 麦克风
- DSH 桌面版（用于插件集成）
- [Ollama](https://ollama.com/) 和 `qwen3.5:4b` 模型（本地小脑/视觉）
- 网络连接：访问你配置的 DSH 模型服务；使用 Edge TTS 时需要访问 Edge 语音服务
- 可选：NVIDIA GPU（本地 Ollama 推理更快）

> 本仓库不包含模型文件。ASR/VAD 模型和 Ollama 模型需要本地准备，详见下文。

## 安装

### 1. Python 依赖

```powershell
git clone https://github.com/hzhfjfj/sky-dive-dsh.git sky-dive-dsh
cd voice-ring-cerebellum
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. 下载 ASR/VAD 模型

将以下文件放到项目的 `models/` 目录：

```text
models/
  asr/
    model.int8.onnx
    tokens.txt
  vad/
    silero_vad.onnx
```

模型文件不随仓库分发。sherpa-onnx 的官方模型发布页提供 Paraformer-small（中文）和 Silero VAD 资源，下载后按上面的目录结构放置即可。请遵守各模型自带的许可证。

### 3. 准备本地小脑（Ollama）

```powershell
ollama pull qwen3.5:4b
```

Ollama 默认监听 `http://127.0.0.1:11434`；如果使用别的地址，在插件配置里修改 `cerebellumHost`。

### 4. 安装 DSH 插件

1. 在 DSH 中停用旧的 Voice Ring 语音插件（同一时间只允许一个 Voice Ring 后端占用麦克风和 8765 端口）。
2. 在 DSH 的插件管理里选择“添加本地插件”，选择本仓库的 `dsh-plugin/` 目录；或者用 DSH 的插件管理器安装这个本地目录。
3. 启用的插件行名为 `voice-ring-cerebellum`。默认配置会启动 Voice Ring 后端，监听 `127.0.0.1:8765`。
4. 插件配置项：

   | 配置 | 默认值 | 说明 |
   |---|---|---|
   | `projectDir` | `dsh-plugin/` 的上级目录 | Voice Ring 项目目录 |
   | `pythonExe` | `.venv\Scripts\python.exe`（相对 `projectDir`） | 安装依赖的 Python |
   | `cerebellumModel` | `qwen3.5:4b` | 本地小脑模型 |
   | `cerebellumHost` | `http://127.0.0.1:11434` | Ollama 地址 |
   | `cerebellumEnabled` | `true` | 是否使用本地小脑 |
   | `dataDir` | 空（使用用户数据目录） | 可选数据目录 |

   如果插件不是以链接方式放在仓库目录里，请把 `projectDir` 和 `pythonExe` 明确设为本机路径。

### 5. 配置模型和 TTS

设置保存在用户数据目录（Windows 默认 `%LOCALAPPDATA%\VoiceRingPython\settings.json`）。可以通过 Voice Ring 的图形界面修改，也可以由 DSH 插件启动后使用默认设置：

- DSH 主模型由 DSH 自己负责，不需要在 Voice Ring 里再填一次。
- 本地小脑默认使用 Ollama；不需要云端 API Key。
- 前置确认在本地小脑不可用时会回退到 Voice Ring 配置的模型；可使用环境变量 `DEEPSEEK_API_KEY` 或 `OPENAI_API_KEY`。
- TTS 默认使用 Edge 语音；可在设置中切换 SAPI 或本地 VITS。
- 暖场默认关闭，可以在 DSH 插件状态浮窗或图形界面里打开。

## 运行

正常使用时不需要手动启动后端，启用 DSH 插件即可。也可以无界面启动：

```powershell
.\.venv\Scripts\python.exe -m voice_ring --dsh-mode --watch-stdin --dsh-port 8765
```

语音桥接口只在本机可用：

```text
127.0.0.1:8765/status
127.0.0.1:8765/pending?since=...
127.0.0.1:8765/reply
```

听到提示后，对麦克风说：

```text
小D + 你想交给 DSH 的任务
```

## 数据与配置

- 数据目录：`%LOCALAPPDATA%\VoiceRingPython`（也可用 `--data-dir` 或 `VOICE_RING_DATA` 覆盖）
- 模型目录：`models/`（也可用 `--models-dir` 或 `VOICE_RING_MODELS` 覆盖）
- 日志和环境音库：在数据目录中
- API Key：使用 Windows DPAPI 加密存储，不会写入仓库；也可通过环境变量提供
- DSH 语音桥：只监听 `127.0.0.1`，不提供远程写入接口

## 目录

```text
voice_ring/       语音识别、环形缓存、TTS、本地小脑、DSH 桥、设置和运行时
vision_eye/       屏幕捕获、直播面板识别、视觉模型适配
dsh-plugin/       DSH 插件（Host 侧启动后端）
tests/            自动化测试
tools/            本地辅助脚本
```

## 测试

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

测试大量使用假 ASR/假模型/假 TTS；需要真实模型文件或真实硬件的测试会在条件不满足时跳过。

## 安全与隐私

- Voice Ring 会持续使用麦克风；直播伴侣识别会读取屏幕截图。请只在信任的本机上运行。
- 语音命令会进入当前 DSH 会话，并可能由 DSH 调用工具执行任务；请确认当前会话和权限设置正确。
- 远程模型/TTS 服务只接收你配置并使用的内容；API Key 请使用环境变量或设置界面保存，不要提交到 Git。
- 直播观众昵称、欢迎词和屏幕内容不会上传到本仓库；运行数据、截图和报告已从仓库排除。

## 说明

- 本仓库当前只包含 **DSH 版**；WorkBuddy 桌面版适配、本地声音克隆实验和第三方模型/配置不在此仓库。
- 第三方组件（sherpa-onnx、Ollama、edge-tts、PySide6 等）遵循各自的许可证。
- 暖场问答、本地小脑和直播伴侣在本地模型未就绪时会降级，不会阻止 DSH 插件启动。

## 许可证

[MIT](LICENSE)
