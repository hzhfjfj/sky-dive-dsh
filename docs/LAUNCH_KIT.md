# Launch kit

Ready-to-edit copy for sharing sky-dive-dsh. Use the language and community
tone that fit each place, and answer comments honestly.

## One-line pitch

**English:** Give DeepSeek Harness eyes, ears, a mouth, and a local Ollama
cerebellum — on Windows.

**中文：** 给 DeepSeek Harness 装上眼睛、耳朵、嘴巴和本地小脑（Windows）。

## Short description

**English:**

sky-dive-dsh is the Sky Dive DSH sensory layer. A local vision model reads the
screen, Paraformer-small + Silero VAD hears voice commands, Edge TTS speaks
DSH's final replies, and a local `qwen3.5:4b` cerebellum produces fast
pre-acks. DSH remains the main brain and tool runner. The Windows setup script
creates the environment, installs dependencies, downloads the ear models, and
prepares Ollama.

**中文：**

sky-dive-dsh 是 Sky Dive 的 DSH 感官层：本地视觉模型看屏幕，
Paraformer-small + Silero VAD 听语音，Edge TTS 播报回复，本地
`qwen3.5:4b` 小脑负责快速前置确认。主脑仍然是 DSH。Windows 一键脚本负责
Python 环境、依赖、耳朵模型和 Ollama 准备。

## Links to include

- Repository: https://github.com/hzhfjfj/sky-dive-dsh
- Release: https://github.com/hzhfjfj/sky-dive-dsh/releases/latest
- Demo: https://github.com/hzhfjfj/sky-dive-dsh/blob/main/docs/demo.mp4
- English README: https://github.com/hzhfjfj/sky-dive-dsh/blob/main/README.en.md
- Chinese README: https://github.com/hzhfjfj/sky-dive-dsh/blob/main/README.md

## DSH / Sky Dive community

```text
给 DSH 加了眼睛、耳朵、嘴巴和本地小脑：sky-dive-dsh

- 眼睛：本地视觉模型看屏幕/窗口
- 耳朵：离线 ASR + VAD + 唤醒词
- 嘴巴：Edge TTS 播报 DSH 最终回复
- 本地小脑：qwen3.5:4b 前置确认，主脑仍是 DSH
- Windows 一键 setup.ps1：环境、依赖、模型、Ollama 准备

30 秒演示：https://github.com/hzhfjfj/sky-dive-dsh/blob/main/docs/demo.mp4
仓库：https://github.com/hzhfjfj/sky-dive-dsh

欢迎 DSH 用户试用和提 issue；也欢迎指出真实使用中的安装/识别问题。
```

## r/LocalLLaMA

**Title:** `Show and tell: sky-dive-dsh — eyes, ears, mouth, and a local cerebellum for DeepSeek Harness (Windows)`

**Body:**

```text
I built sky-dive-dsh to give DeepSeek Harness a sensory layer while keeping DSH
as the main brain and tool runner:

- Eyes: local vision model (Ollama qwen3.5:4b default) reads the screen/window
- Ears: Paraformer-small + Silero VAD + wake-word handling, offline
- Mouth: Edge TTS (Xiaoxiao default), with SAPI fallback and optional local VITS
- Local cerebellum: qwen3.5:4b makes fast pre-acks and short routes; final DSH
  replies wait for the pre-ack instead of cutting it off

It is Windows-focused. A setup.ps1 creates .venv, installs dependencies,
downloads the ASR/VAD models, and prepares Ollama. DSH plugin installation is
still a UI step.

30-second demo (real local vision/ASR/TTS outputs, assembled as a montage):
https://github.com/hzhfjfj/sky-dive-dsh/blob/main/docs/demo.mp4

Repo: https://github.com/hzhfjfj/sky-dive-dsh

I am especially interested in feedback on installation friction, local model
latency, and ASR accuracy on real desktop noise. The demo is a composite, not a
live screen recording; details are in docs/DEMO.md.
```

## Hacker News (Show HN)

**Title:** `Show HN: sky-dive-dsh – eyes, ears, mouth and a local cerebellum for DeepSeek Harness`

**First comment:**

```text
This is a Windows-focused plugin/sidecar for DeepSeek Harness. DSH stays the
main agent and tool runner; this project adds screen vision, offline ASR, TTS,
and a local Ollama cerebellum.

The setup script handles the Python environment, ASR/VAD model downloads, and
Ollama model pull. The DSH plugin is then added through the DSH plugin UI.

The 30-second demo is a montage of real outputs from the components (vision,
ASR, pre-ack, TTS), with English narration. It is not a continuous live
recording, and I try to be explicit about that in docs/DEMO.md.

Happy to answer questions about the architecture, local-first tradeoffs, or
what did not work.
```

## V2EX

**标题：** 给 DSH 装上了眼睛、耳朵、嘴巴和本地小脑：sky-dive-dsh 开源

**正文：**

```text
做这个项目是为了给 DSH 补上感官层，不替代 DSH 的主脑和工具执行。

- 眼睛：本地视觉模型读取屏幕/窗口
- 耳朵：Paraformer-small + Silero VAD，离线识别，唤醒词触发
- 嘴巴：Edge TTS（晓晓），支持 SAPI 和本地 VITS 回退
- 本地小脑：qwen3.5:4b 生成前置确认；最终回复排队，不打断前置确认
- 插件：DSH 插件启动/附着后端，监听 127.0.0.1:8765

安装方面我把踩过的坑都写进了 README：Git 安装报“未声明组合包”、Git
包缺少 .venv/models、DSH profile 配置覆盖、旧插件占端口/麦克风等。

30 秒演示：https://github.com/hzhfjfj/sky-dive-dsh/blob/main/docs/demo.mp4
仓库：https://github.com/hzhfjfj/sky-dive-dsh
英文 README：https://github.com/hzhfjfj/sky-dive-dsh/blob/main/README.en.md
```

## 知乎 / B站 / 小红书

**中文标题：** 我给 DeepSeek Harness 做了眼睛、耳朵、嘴巴和本地小脑（Windows 开源）

**短文案：**

```text
不是另一个聊天窗，而是 DSH 的感官层：
本地视觉看屏幕、离线 ASR 听指令、Edge TTS 播报 DSH 回复、本地小脑做
快速前置确认。主脑仍由 DSH 负责。Windows 一键准备环境；演示和安装踩坑
都放在 GitHub。

视频：30 秒演示（B站可直接上传 docs/demo.mp4）
仓库：https://github.com/hzhfjfj/sky-dive-dsh
```

B站简介建议：

```text
给 DeepSeek Harness 装上眼睛、耳朵、嘴巴和本地小脑。
开源项目 sky-dive-dsh。演示由真实视觉/ASR/TTS 输出剪辑而成，
不是连续录屏；详细说明见仓库 docs/DEMO.md。
```

## Checklist

- [ ] Publish v1.2.0 release and use the latest tag in posts.
- [x] Submit to the DSH Hub catalog: https://github.com/coderPerseus/dsh-hub/issues/128
- [ ] Pin the release / repository where appropriate.
- [ ] Post to DSH / Sky Dive community first; answer real questions.
- [ ] Share the demo and English README in international communities.
- [ ] Share a Chinese post with the installation pitfalls linked.
- [ ] Reply to issues and comments within a reasonable time.
- [ ] Do not mass-post the same text across communities.
- [ ] Do not buy stars, trade stars, or use fake accounts.

## Honesty rules

- Call the demo a **montage of real component outputs**, not a live screen
  recording.
- Do not claim Windows SAPI has a queue; it does not.
- Do not claim everything is offline: Edge TTS and any cloud main/vision model
  require network access.
- Do not promise stars or metrics; ask for use and feedback.
- Do not position the project as a generic voice assistant or a streaming
  companion. It is a sensory layer for DSH.
