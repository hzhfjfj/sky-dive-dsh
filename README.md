# sky-dive-dsh

中文 | [English](README.en.md)

[![tests](https://github.com/hzhfjfj/sky-dive-dsh/actions/workflows/tests.yml/badge.svg)](https://github.com/hzhfjfj/sky-dive-dsh/actions/workflows/tests.yml)
[![release](https://img.shields.io/github/v/release/hzhfjfj/sky-dive-dsh)](https://github.com/hzhfjfj/sky-dive-dsh/releases/latest)
[![license](https://img.shields.io/github/license/hzhfjfj/sky-dive-dsh)](LICENSE)

**Sky Dive 的 DSH 版：给 DSH 装上眼睛、耳朵、嘴巴和本地小脑。**

[![30 秒功能演示](docs/demo.gif)](docs/demo.mp4)

▶ **[查看带声音的 30 秒演示](docs/demo.mp4)** · [演示说明](docs/DEMO.md)

sky-dive-dsh 是 DSH 的感官层，不是一个只会听命令、念答案的语音助手。它让 DSH 同时具备视觉、听觉、发声和本地快速判断：

- **眼睛**：看屏幕或窗口截图，把画面交给视觉模型理解；
- **耳朵**：持续听麦克风，做 VAD、唤醒词和离线语音识别；
- **嘴巴**：把 DSH 的最终回复转成语音播报；
- **本地小脑**：用 Ollama 做低延迟的前置确认、意图路由和语义判重。

真正的主脑仍是 DSH 里配置的模型；会话、任务、工具执行都由 DSH 负责。sky-dive-dsh 不替代 DSH，而是补齐它的感官。

```text
屏幕/窗口 ── 眼睛（视觉模型） ─┐
麦克风     ── 耳朵（ASR/VAD）  ─┼→ 本地小脑（Ollama）→ DSH（主脑/工具）
DSH 最终回复 ───────────────────→ 嘴巴（TTS）────────→ 扬声器
```

## 三个感官、模型与小脑

| 部位 | 负责什么 | 默认模型 / 引擎 | 说明 |
|---|---|---|---|
| **眼睛** | 屏幕/窗口截图、图像理解、视觉问答 | Ollama `qwen3.5:4b`（视觉语言模型） | 支持 OpenAI 兼容视觉模型；图片只发给配置的模型服务 |
| **耳朵** | 麦克风采集、VAD、唤醒词、离线 ASR | sherpa-onnx Paraformer-small；Silero VAD；Bloom 环境音过滤 | 唤醒词后内容进入对话；语音输入输出都在本机处理 |
| **嘴巴** | DSH 回复转语音、长文分段、打断旧播报 | Edge TTS `zh-CN-XiaoxiaoNeural`（默认，在线） | 可切换系统语音离线回退（Windows SAPI / macOS `say`）或本地 VITS；会清理 Markdown |
| **本地小脑** | 前置确认、意图路由、语义判重、短回复 | Ollama `qwen3.5:4b`（文本） | 本地模型不可用时降级到 Voice Ring 模型配置 |
| **主脑** | 会话、任务、工具调用 | 你在 DSH 中配置的模型 | sky-dive-dsh 不接管主脑 |

> 眼睛和小脑默认共用同一个 `qwen3.5:4b`，但调用方式不同：眼睛传图片，小脑处理文本。

## 能力

### 眼睛

- 捕获全屏或指定窗口，也可以直接分析已有图片。
- 默认调用本地 Ollama 视觉模型；也可以切换到 OpenAI 兼容视觉模型。
- 支持窗口/屏幕裁切、缩放、对比度调整和灰度处理。
- 视觉模型不可用时，部分文字面板识别可回退到 Windows OCR（macOS 使用 Vision OCR）。

### 耳朵

- 默认唤醒词是“小D”，兼容近音和常见 ASR 误识别形式。
- 16 kHz PCM、VAD、64 块环形缓存、Bloom 环境音过滤。
- 12 秒语音段时效和 300 毫秒去重，既能接收较长的自然语言指令，也避免机器噪声和上一轮唤醒词误触发。
- 唤醒词之后的内容才发送给 DSH。

### 嘴巴

- 默认 Edge 神经语音，音色默认 `zh-CN-XiaoxiaoNeural`。
- 支持系统语音离线回退（Windows SAPI / macOS `say`）和可选的本地 VITS 离线模型。
- 支持长回复分段、打断旧播报、清理 Markdown 和代码块。
- 新语音命令会中断旧语音和当前 DSH 回合，然后开始新指令。

### DSH 集成

- `dsh-plugin/` 是 DSH 本地插件包，负责启动和停止 Voice Ring 后端。
- 语音命令会注入当前 DSH 会话；DSH 正在执行时，新语音会取消当前回合并注入新指令。
- DSH 的最终回复会回传 sky-dive-dsh，由嘴巴播报；最终回复排在当前前置确认之后，不抢先打断前置确认。用户发出新语音命令时仍会立即打断旧播报。
- 插件启动时会检查后端 `/status` 的监听状态、麦克风输入、小脑和 TTS；运行中若麦克风输入块持续不增长且后端反复重连输入流，会自动重启一次整个后端（带冷却时间）。
- 语音桥只绑定 `127.0.0.1:8765`，不提供远程写入接口。

## 环境要求

- Windows 10/11，或 macOS（Apple Silicon 已在 macOS 27.3.1 验证；macOS 的 Vision OCR 需要一次 `xcode-select --install`）
- Python 3.10+（已在 Python 3.12 上测试）
- 麦克风（耳朵输入）
- 屏幕/窗口访问权限（眼睛输入；Windows 为屏幕捕获权限，macOS 为「屏幕录制」）
- DSH 桌面版（用于插件集成）
- [Ollama](https://ollama.com/) 和 `qwen3.5:4b` 模型（眼睛 + 本地小脑）
- 网络连接：DSH 主模型、Edge TTS，或你选择的远程视觉模型
- 可选：NVIDIA GPU（本地 Ollama 和视觉模型更快）

> 模型文件不随仓库分发。耳朵模型、Ollama 视觉/文本模型和 TTS 模型都需要本地准备。

> **macOS 用户**：完整说明见 [docs/MACOS.md](docs/MACOS.md)。使用 `./setup.sh` 准备环境；插件默认 Python 路径为 `.venv/bin/python`；API Key 存在登录钥匙串；系统 TTS 使用 `/usr/bin/say`。

## 安装

### 0. 一键准备环境（推荐）

在仓库根目录打开 PowerShell：

```powershell
.\setup.ps1
```

也可以双击 `setup.bat`。脚本会创建 `.venv`、安装 `requirements.txt`、下载 Paraformer-small ASR 和 Silero VAD 模型、检查/拉取 Ollama 的 `qwen3.5:4b`。如果本机安装了 `uv`，脚本优先用 `uv` 创建 Python 3.12 环境。

常用开关：

```powershell
.\setup.ps1 -DryRun       # 只展示将要执行的操作
.\setup.ps1 -SkipModels   # 跳过 ASR/VAD 模型下载
.\setup.ps1 -SkipOllama   # 跳过 Ollama 检查
.\setup.ps1 -SkipDeps     # 跳过 pip install
```

macOS 在仓库根目录运行：

```bash
chmod +x setup.sh
./setup.sh
```

参数对应 `--dry-run`、`--skip-models`、`--skip-ollama`、`--skip-deps`。脚本不会修改 DSH profile；运行时权限与插件配置见 [docs/MACOS.md](docs/MACOS.md)。

脚本**不会修改 DSH profile**；运行环境准备好后，仍按下面步骤在 DSH 的插件界面里添加 sky-dive-dsh。

### 1. 获取代码和 Python 依赖

```powershell
git clone https://github.com/hzhfjfj/sky-dive-dsh.git sky-dive-dsh
cd sky-dive-dsh
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. 下载耳朵模型（ASR / VAD）

耳朵使用 sherpa-onnx 的 Paraformer-small 和 Silero VAD。把文件放到：

```text
models/
  asr/
    model.int8.onnx
    tokens.txt
  vad/
    silero_vad.onnx
```

可以直接下载官方发布资源：

- [sherpa-onnx-paraformer-zh-small-2024-03-09.tar.bz2](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-paraformer-zh-small-2024-03-09.tar.bz2)
- [silero_vad.onnx](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx)

PowerShell 示例：

```powershell
curl.exe -L -o asr.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-paraformer-zh-small-2024-03-09.tar.bz2
tar -xjf asr.tar.bz2
New-Item -ItemType Directory -Force -Path models\asr, models\vad | Out-Null
Copy-Item .\sherpa-onnx-paraformer-zh-small-2024-03-09\model.int8.onnx models\asr\
Copy-Item .\sherpa-onnx-paraformer-zh-small-2024-03-09\tokens.txt models\asr\
curl.exe -L -o models\vad\silero_vad.onnx https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx
```

模型目录也可以通过 `--models-dir` 或环境变量 `VOICE_RING_MODELS` 指定。

### 3. 安装到 DSH

仓库根目录和 `dsh-plugin/` 都声明了 DSH bundle。DSH 的 **Git 仓库安装**和**本地目录安装**都可以用。安装不会自动安装 Python 依赖、模型或 Ollama 模型，所以请先完成上面的 Python 依赖和耳朵模型步骤。

#### 方式 A：本地目录安装（推荐本机开发）

1. 打开 DSH 的插件入口：**Plugins / 插件** → **Add plugin / 添加插件** → **本地目录**。
2. 选择本仓库的 `dsh-plugin/` 目录（包含 `package.json`、`index.js`、`cordis.patch.yml` 的那一层）。DSH 会链接这个本地目录；安装后不要随意移动仓库。
3. 如果插件没有立刻出现在列表里，重启 DSH 或新建一个会话。插件显示名、包名和行 id 都是 **sky-dive-dsh**。
4. 仓库没有移动时，默认的 `projectDir`（`dsh-plugin/` 的上级目录）和 `pythonExe`（Windows：`.venv\Scripts\python.exe`，macOS：`.venv/bin/python`）可以直接使用；移动过仓库或 Python 环境时，改成绝对路径。

#### 方式 B：Git 仓库安装（直接填 GitHub 地址）

1. 先在本地克隆并准备运行环境：按上面的步骤创建 `.venv`、安装依赖、放好 `models/` 并启动 Ollama。DSH 从 Git 安装的是插件/源码，**不会包含**被 Git 忽略的 `.venv` 和 `models/`。
2. 打开 DSH：**Plugins / 插件** → **Add plugin / 添加插件** → **Git 仓库**，填写：

   ```text
   https://github.com/hzhfjfj/sky-dive-dsh
   ```

3. 安装成功后，打开 sky-dive-dsh 插件配置，把 `projectDir` 指向第 1 步准备好的本地 sky-dive-dsh 目录（含 `.venv` 和 `models/` 的目录），`pythonExe` 指向 `.venv\Scripts\python.exe`（或绝对路径）。
4. 启用插件并重启 DSH。如果之前装过旧版 `Voice Ring 小脑版` 插件，先停用它，避免两个后端争用麦克风和 `8765` 端口。

#### 方式 C：DSH CLI

如果你的 DSH 提供 CLI，也可以交给 DSH 的插件管理器安装（把 `desktop` 换成你的 profile 名，Web profile 通常是 `web`）：

```powershell
# Desktop profile
npx @deepseek-ai/dsh plugin --profile desktop add github:hzhfjfj/sky-dive-dsh

# Web profile
npx @deepseek-ai/dsh plugin --profile web add github:hzhfjfj/sky-dive-dsh
```

CLI 安装同样不会安装 `.venv` 或模型，也不会自动填好 `projectDir`；安装后仍需按下面的配置指向本地准备好的目录。

#### 三种方式共用的配置

启用前停用其他会占用麦克风或 `8765` 端口的语音后端。确认以下插件配置：

| 配置 | 默认值 | 说明 |
|---|---|---|
| `projectDir` | `dsh-plugin/` 的上级目录 | sky-dive-dsh 项目目录（Git 安装时改成准备好的本地目录） |
| `pythonExe` | Windows：`.venv\Scripts\python.exe`；macOS：`.venv/bin/python`（相对 `projectDir`） | 安装依赖的 Python |
| `cerebellumModel` | `qwen3.5:4b` | 本地小脑 / 集成视觉模型 |
| `cerebellumHost` | `http://127.0.0.1:11434` | Ollama 地址 |
| `cerebellumEnabled` | `true` | 是否启用本地小脑 |
| `dataDir` | 空（使用用户数据目录） | 可选的数据目录 |

插件本身不需要 `npm install` 或前端构建。保存配置后，重启 DSH 插件或 Voice Ring 后端。

#### 验证安装

- 用浏览器打开 `http://127.0.0.1:8765/status`，返回 JSON 中应包含 `"listening": true`，表示耳朵后端已经启动。
- DSH 的插件状态浮窗/侧栏应出现；对麦克风说“小D + 指令”应能收到前置确认并交给 DSH，最终回复会由嘴巴播报。
- 如果后端没有启动：检查 `projectDir`、`pythonExe`、Python 依赖和耳朵模型。可以先停用插件，再手动运行 `.\.venv\Scripts\python.exe -m voice_ring --dsh-mode --watch-stdin --dsh-port 8765` 查看错误。

#### 更新与卸载

在 DSH 插件管理中停用/移除插件即可。本地目录安装时，更新流程是停用插件 → 在本地仓库 `git pull` → 重新启用或重启 DSH；Git 仓库安装时，由 DSH 重新安装/更新该仓库。移动仓库目录后，需要重新添加本地插件或更新 `projectDir`。

## 安装踩坑与排查

### 1. 安装提示“这个包没有声明组合包，不能作为插件管理”

原因通常是使用了旧版本仓库，或者选择了错误的目录：DSH 的 Git 仓库安装会读取仓库根目录的 `package.json`，并要求它声明 `dsh.bundle`。

- 当前版本（`v1.1.2` 及以上）仓库根目录已经声明 DSH bundle，Git 仓库地址可以直接安装。
- 如果仍看到该错误，请确认填的是 `https://github.com/hzhfjfj/sky-dive-dsh`，并重新安装/更新到最新版本。
- 旧版本只能通过本地目录安装，选择包含 `package.json`、`cordis.patch.yml`、`index.js` 的那一层（仓库根目录或 `dsh-plugin/`）。

### 2. 安装成功，但浮窗显示“状态请求超时”“后端未连接”或“TTS 关闭”

最常见的原因是 **Git 安装只拿到插件源码，没有拿到 Python 环境和模型**：

- Git 安装的包在 DSH 的 `node_modules/sky-dive-dsh` 下，其中没有 `.venv/` 和 `models/`。
- 插件默认 `projectDir` 指向插件自身目录，默认 `pythonExe` 是 `.venv\Scripts\python.exe`；如果该目录没有 Python 环境，后端不会启动，浮窗就会一直显示状态请求超时。
- 先用浏览器确认 `http://127.0.0.1:8765/status`。如果连接失败，说明后端没有启动。

处理方式：

1. 在本地准备一个完整的 sky-dive-dsh 目录（`.venv` 已安装依赖、`models/` 已放好）。
2. 在 DSH 的 sky-dive-dsh 插件配置中设置：
   - `projectDir`：这个本地目录的绝对路径；
   - `pythonExe`：这个目录下的 `.venv\Scripts\python.exe`（或绝对路径）。
3. 不要把这个 `projectDir` 指向 DSH 安装的 `node_modules\sky-dive-dsh`，除非你已经在那里另外安装了 `.venv` 和模型。
4. 保存配置，重新启用插件或重启 DSH，再打开 `http://127.0.0.1:8765/status` 确认 `"listening": true`。

### 3. 插件配置入口找不到，或配置改了不生效

DSH 插件配置通常走插件设置界面；如果界面没有显示配置项，可以在当前 profile 的用户 patch 文件里添加覆盖项，然后重启 DSH。默认桌面 profile 的路径是：

```text
%USERPROFILE%\.dsh\profiles\desktop\cordis.patch.yml
```

在文件末尾加：

```yaml
- id: sky-dive-dsh
  name: sky-dive-dsh
  config:
    projectDir: 'C:\path\to\sky-dive-dsh'
    pythonExe: 'C:\path\to\sky-dive-dsh\.venv\Scripts\python.exe'
    cerebellumModel: 'qwen3.5:4b'
    cerebellumHost: 'http://127.0.0.1:11434'
    cerebellumEnabled: true
```

注意：DSH 的匹配覆盖会**替换整个 config**，所以要把 `cerebellumModel`、`cerebellumHost`、`cerebellumEnabled` 一起写上，不能只写 `projectDir`。旧版插件名下的配置不会自动应用到新包名；新插件 id/包名是 `sky-dive-dsh`。修改前建议备份该文件。

### 4. 8765 端口或麦克风被占用

- 先停用旧的 **Voice Ring 小脑版**、旧 Voice Ring 语音桥，或其他会占用麦克风的语音插件。
- 同一时间只运行一个 Voice Ring 后端；否则新插件可能附着到旧后端，或者两个后端争用麦克风。
- 如果 `http://127.0.0.1:8765/status` 有响应但行为不对，检查占用 8765 的 Python 进程是否来自错误项目。

### 5. 本地目录安装后移动了仓库

本地目录安装会链接仓库目录。移动或重命名目录后，旧链接会失效：

- 在 DSH 中移除并重新添加新的 `dsh-plugin/` 目录；或者
- 在插件配置里更新 `projectDir` 和 `pythonExe`，然后重启插件。

### 6. 修改插件代码或更新后没有生效

- 修改 **Python 后端**后，需要重启 Voice Ring 后端（或重新启用插件）。
- 修改 **DSH 前端插件**后，需要刷新 DSH 页面或重启 DSH。
- Git 仓库安装的更新，需要通过 DSH 重新安装/更新该仓库；只改本地 `node_modules` 下的文件不会更新插件包。
- Git 安装不会补齐 `.venv` 和 `models/`；每次更新后确认 `projectDir` 仍指向准备好的本地目录。

### 7. 后端起不来、没有耳朵或小脑未启用

- 检查 `pythonExe` 是否存在，以及 `.venv` 中是否装好 `requirements.txt`。
- 检查 `models/asr/model.int8.onnx`、`models/asr/tokens.txt`、`models/vad/silero_vad.onnx` 是否存在。
- 检查 Ollama 是否在运行：`http://127.0.0.1:11434`；本地小脑模型是否已拉取：`ollama pull qwen3.5:4b`。
- 在停用插件后手动运行 `.\.venv\Scripts\python.exe -m voice_ring --dsh-mode --watch-stdin --dsh-port 8765`，可以直接看到后端启动错误。

## 模型配置

### 主脑：在 DSH 里配置

sky-dive-dsh 不保存、不接管 DSH 的主模型。请在 DSH 的模型设置里选择你的主模型；sky-dive-dsh 只负责把耳朵听到的内容送进当前 DSH 会话，并把最终回复交给嘴巴。

### 本地小脑：Ollama 文本模型

默认模型是 `qwen3.5:4b`：

```powershell
ollama pull qwen3.5:4b
ollama serve
```

Ollama 默认地址是 `http://127.0.0.1:11434`。在 DSH 插件配置里修改：

- `cerebellumModel`：本地小脑模型名；
- `cerebellumHost`：Ollama 地址；
- `cerebellumEnabled`：设为 `false` 可关闭本地小脑。

也可以在启动后端前设置环境变量：

```powershell
$env:VOICE_RING_CEREBELLUM_ENABLED = "1"
$env:VOICE_RING_CEREBELLUM_MODEL = "qwen3.5:4b"
$env:VOICE_RING_CEREBELLUM_HOST = "http://127.0.0.1:11434"
```

换本地小脑模型时，先 `ollama pull <模型名>`，再修改 `cerebellumModel` 并重启 DSH 插件。本地小脑不可用时，前置确认会回退到 Voice Ring 设置里的模型配置（可使用 `DEEPSEEK_API_KEY` 或 `OPENAI_API_KEY`）。

### 眼睛：视觉模型

默认使用 Ollama 的 `qwen3.5:4b` 看图片。也可以使用 OpenAI 兼容的视觉接口。

命令行示例：

```powershell
# 列出可见窗口
.\.venv\Scripts\python.exe -m vision_eye windows

# 截取窗口
.\.venv\Scripts\python.exe -m vision_eye capture --window "窗口标题" --out shots\screen.png

# 让本地视觉模型看图
.\.venv\Scripts\python.exe -m vision_eye ask --image shots\screen.png --task describe --model qwen3.5:4b

# 使用 OpenAI 兼容视觉模型
.\.venv\Scripts\python.exe -m vision_eye ask --provider openai `
  --base-url "https://example.com/v1" --model "vision-model" --api-key "your-key" `
  --image shots\screen.png --task describe
```

眼睛的 CLI 配置可通过环境变量设置：

| 环境变量 | 说明 |
|---|---|
| `VISION_EYE_PROVIDER` | `ollama` 或 `openai` |
| `VISION_EYE_MODEL` | 视觉模型名，默认 `qwen3.5:4b` |
| `VISION_EYE_BASE_URL` | OpenAI 兼容接口地址 |
| `VISION_EYE_API_KEY` | OpenAI 兼容接口密钥 |
| `OLLAMA_HOST` | Ollama 地址，默认 `http://127.0.0.1:11434` |

DSH 插件启动的后端在做集成画面读取时，使用的是插件里的 `cerebellumModel` 和 `cerebellumHost`；如果只改 `VISION_EYE_MODEL`，只影响独立运行的 `vision_eye` CLI。独立 CLI 与后端都只把图片发给配置的视觉服务，Windows OCR 只在文字面板读取失败时兜底。

### 耳朵：离线 ASR / VAD

耳朵模型就是上面 `models/asr` 和 `models/vad` 里的文件。它不调用云端接口，配置入口是：

- 默认项目目录下的 `models/`；
- `--models-dir` 命令行参数；
- 环境变量 `VOICE_RING_MODELS`。

ASR 使用的是 sherpa-onnx Paraformer-small（中文，CPU）；VAD 使用 Silero。唤醒词由 ASR 文本和拼音规则匹配，不依赖额外的云端唤醒服务。

### 嘴巴：TTS 引擎和模型

嘴巴配置保存在用户数据目录（Windows 默认 `%LOCALAPPDATA%\VoiceRingPython\settings.json`）。可以在停用 DSH 插件后运行 Voice Ring 界面修改：

```powershell
.\.venv\Scripts\python.exe -m voice_ring
```

也可以编辑设置文件中的 TTS 部分：

```json
{
  "tts_enabled": true,
  "tts": {
    "provider": "edge",
    "voice": "zh-CN-XiaoxiaoNeural",
    "rate": "+0%"
  }
}
```

- `provider`：`edge`（Edge 神经语音，需联网）、`sapi`（Windows 离线语音）、`local`（本地 VITS，离线）；
- `voice`：Edge 音色，例如 `zh-CN-XiaoxiaoNeural`、`zh-CN-YunxiNeural`；
- `rate`：语速，例如 `+0%`、`+10%`、`-10%`。

本地 VITS 是可选的：把 `vits-icefall-zh-aishell3` 模型放到 `%LOCALAPPDATA%\VoiceRingPython\models\tts\vits-icefall-zh-aishell3\`，确认其中包含 `model.onnx`、`lexicon.txt`、`tokens.txt`（以及可选的 `date.fst`、`phone.fst`、`number.fst`），然后把 `provider` 改为 `local`。Edge 或本地 VITS 失败时会自动回退到 SAPI。修改 TTS 配置后需要重启 DSH 插件或 Voice Ring 后端。

## 运行和使用

启用 DSH 插件后，后端会自行启动；不需要手动运行语音服务。然后：

```text
小D + 你想交给 DSH 的任务
```

耳朵识别后，本地小脑做快速判断，DSH 在当前会话执行任务；DSH 执行过程中，新语音会取消当前回合并开始新指令；最终回复会通过嘴巴播报。

也可以手动启动后端（用于调试）：

```powershell
.\.venv\Scripts\python.exe -m voice_ring --dsh-mode --watch-stdin --dsh-port 8765
```

眼睛是独立感官模块，不需要启动语音后端就可以使用：

```powershell
.\.venv\Scripts\python.exe -m vision_eye --help
```

## 数据与隐私

- 数据目录：Windows 为 `%LOCALAPPDATA%\VoiceRingPython`，macOS 为 `~/.voiceringpython`（可用 `--data-dir` 或 `VOICE_RING_DATA` 覆盖）
- 模型目录：`models/`（可用 `--models-dir` 或 `VOICE_RING_MODELS` 覆盖）
- 日志和环境音库：在数据目录中
- API Key：Windows 使用 DPAPI、macOS 使用登录钥匙串存储，也可以使用环境变量；不会写入仓库
- 眼睛会把截图发给配置的视觉模型；耳朵的离线识别在本地完成；Edge TTS 会把待朗读文本发给 Edge 语音服务；系统语音（Windows SAPI / macOS `say`）和本地 VITS 离线完成
- 语音桥只监听 `127.0.0.1`；运行数据、模型、截图和报告不随仓库发布

## 目录

```text
voice_ring/       耳朵、嘴巴、本地小脑、DSH 桥、设置和运行时
vision_eye/       眼睛：屏幕捕获、图像理解、视觉模型适配
dsh-plugin/       DSH 插件（Host 侧启动 Voice Ring 后端）
tests/            自动化测试
tools/            本地辅助脚本
docs/             演示视频/预览图、演示说明、传播材料
setup.ps1/.bat    Windows 一键准备脚本
setup.sh          macOS 一键准备脚本
docs/MACOS.md     macOS 适配与权限说明
```

## 测试

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

macOS：

```bash
.venv/bin/python -m pytest -q
```

测试大量使用假 ASR、假模型和假 TTS；需要真实模型文件或硬件的测试会在条件不满足时跳过。

## 说明

- 项目对外名称、DSH 插件显示名、DSH 插件包名和插件行 id 都是 **sky-dive-dsh**。为了兼容已有数据，内部 Python 模块名沿用 `voice_ring`；Windows 数据目录沿用 `%LOCALAPPDATA%\VoiceRingPython`，macOS 使用 `~/.voiceringpython`。
- 第三方组件（sherpa-onnx、Ollama、edge-tts、PySide6 等）遵循各自的许可证。
- 本仓库是 DSH 版，支持 Windows 与 macOS；Linux 未适配。
- 本仓库不包含 ASR/VAD、Ollama、VITS 等模型文件，也不包含 API Key 或运行数据。
- 传播文案和社区发布注意项见 [docs/LAUNCH_KIT.md](docs/LAUNCH_KIT.md)。

如果这个项目帮你省了时间，欢迎点个 Star。

## 许可证

[MIT](LICENSE)
