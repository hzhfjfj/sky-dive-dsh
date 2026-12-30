# sky-dive-dsh

English | [中文](README.md)

[![tests](https://github.com/hzhfjfj/sky-dive-dsh/actions/workflows/tests.yml/badge.svg)](https://github.com/hzhfjfj/sky-dive-dsh/actions/workflows/tests.yml)
[![release](https://img.shields.io/github/v/release/hzhfjfj/sky-dive-dsh)](https://github.com/hzhfjfj/sky-dive-dsh/releases/latest)
[![license](https://img.shields.io/github/license/hzhfjfj/sky-dive-dsh)](LICENSE)

**Sky Dive's DSH edition: eyes, ears, a mouth, and a local cerebellum for DeepSeek Harness.**

sky-dive-dsh is a sensory layer for DSH, not a standalone voice assistant. It
adds screen vision, offline speech recognition, speech output, and fast local
pre-acks while DSH remains the main brain that owns the session, tasks, and
tools.

[![30-second demo](docs/demo.gif)](docs/demo.mp4)

▶ **[Watch the 30-second demo with audio](docs/demo.mp4)** ·
[what is real in the demo](docs/DEMO.md)

```text
screen/window ── eyes (vision model) ─┐
microphone    ── ears (ASR/VAD)       ─┼→ local cerebellum (Ollama) → DSH (main brain/tools)
DSH final reply ─────────────────────→ mouth (TTS) ─────────────→ speakers
```

## The senses and models

| Part | Job | Default model / engine | Notes |
|---|---|---|---|
| **Eyes** | Screen/window capture, image understanding, visual Q&A | Ollama `qwen3.5:4b` vision-language model | OpenAI-compatible vision models supported; images go only to the configured vision service |
| **Ears** | Microphone capture, VAD, wake word, offline ASR | sherpa-onnx Paraformer-small; Silero VAD; Bloom background filter | Only content after the wake word goes to DSH; ASR runs locally |
| **Mouth** | DSH replies to speech, long-text segmentation, interruptible playback | Edge TTS `zh-CN-XiaoxiaoNeural` (online default) | System-voice offline fallback (Windows SAPI / macOS `say`) and optional local VITS; Markdown is cleaned |
| **Local cerebellum** | Fast pre-ack, intent routing, semantic duplicate checks | Ollama `qwen3.5:4b` text model | Falls back to the Voice Ring model config when unavailable |
| **Main brain** | Conversation, tasks, tool calls | The model you configure in DSH | sky-dive-dsh does not replace the main brain |

The eyes and cerebellum both default to `qwen3.5:4b`, but call it differently:
the eyes send images; the cerebellum handles text.

## Capabilities

### Eyes

- Capture the full screen or a selected window, or analyze an existing image.
- Local Ollama vision by default; switchable to an OpenAI-compatible endpoint.
- Crop, resize, contrast, and grayscale controls.
- Windows OCR fallback for some text-panel reads on Windows when the vision model is
  unavailable.

### Ears

- Default wake word is "小D", with near-homophone tolerance and common ASR
  confusion handling.
- 16 kHz PCM, VAD, a 64-chunk ring buffer, and Bloom background-noise filtering.
- 12-second validity window and 300 ms deduplication: long natural-language
  commands are kept while machine noise and old wake-word repeats are still
  filtered.
- Only the content after the wake word is forwarded to DSH.

### Mouth

- Edge neural TTS by default, voice `zh-CN-XiaoxiaoNeural`.
- System-voice offline fallback (Windows SAPI / macOS `say`) and optional local VITS.
- Long replies split into segments; old playback is interrupted by a new voice
  command; Markdown/code fences are cleaned for speech.
- Final DSH replies queue behind the current pre-ack; a new user voice command
  still interrupts old playback.

### DSH integration

- `dsh-plugin/` starts and stops the Voice Ring backend.
- Voice commands are injected into the active DSH session. While DSH is
  working, a new voice command cancels the current turn and sends a new prompt.
- The final DSH reply is returned to sky-dive-dsh for TTS. A reply from a turn
  that existed before a new voice command is suppressed.
- On startup the plugin checks `/status` for listening, microphone input,
  cerebellum, and TTS health. During operation, if microphone input blocks stop
  progressing while the backend keeps reconnecting its input stream, the host
  restarts the whole backend once with a cooldown.
- The bridge binds only to `127.0.0.1:8765`; there is no remote write endpoint.

## Requirements

- Windows 10/11, or macOS (Apple Silicon verified on macOS 27.3.1; macOS Vision OCR needs one `xcode-select --install`)
- Python 3.10+ (tested on Python 3.12)
- A microphone (ears)
- Screen/window access (eyes; Screen Recording permission on macOS)
- DSH desktop (for plugin integration)
- [Ollama](https://ollama.com/) with `qwen3.5:4b` (eyes and local cerebellum)
- Network access for the DSH main model, Edge TTS, or your chosen remote vision
  model
- Optional: an NVIDIA GPU for faster local Ollama inference

> Model files are not distributed in this repository. Prepare the ear models,
> the Ollama model, and TTS settings locally.

> **macOS users:** see [docs/MACOS.md](docs/MACOS.md). Run `./setup.sh`; the
> plugin default Python is `.venv/bin/python`; the API key lives in the login
> Keychain; offline TTS uses `/usr/bin/say`.

## Installation

### Quick setup (recommended)

From a PowerShell prompt at the repository root:

```powershell
.\setup.ps1
```

You can also double-click `setup.bat`.

The script creates `.venv`, installs `requirements.txt`, downloads the
Paraformer-small ASR model and Silero VAD model, and checks or pulls
`qwen3.5:4b` through Ollama. If `uv` is installed, the script prefers it and
creates a Python 3.12 environment. It does **not** edit the DSH profile: add the
DSH plugin through DSH's own plugin UI afterwards.

Useful switches:

```powershell
.\setup.ps1 -DryRun       # show actions without changing files
.\setup.ps1 -SkipModels   # skip ASR/VAD downloads
.\setup.ps1 -SkipOllama   # skip Ollama checks
.\setup.ps1 -SkipDeps     # skip pip install
```

On macOS, from the repository root:

```bash
chmod +x setup.sh
./setup.sh
```

The corresponding flags are `--dry-run`, `--skip-models`, `--skip-ollama`, and
`--skip-deps`.

### Manual setup

```powershell
git clone https://github.com/hzhfjfj/sky-dive-dsh.git sky-dive-dsh
cd sky-dive-dsh
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Ear models

Place the files here:

```text
models/
  asr/
    model.int8.onnx
    tokens.txt
  vad/
    silero_vad.onnx
```

Official release resources:

- [sherpa-onnx-paraformer-zh-small-2024-03-09.tar.bz2](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-paraformer-zh-small-2024-03-09.tar.bz2)
- [silero_vad.onnx](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx)

```powershell
curl.exe -L -o asr.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-paraformer-zh-small-2024-03-09.tar.bz2
tar -xjf asr.tar.bz2
New-Item -ItemType Directory -Force -Path models\asr, models\vad | Out-Null
Copy-Item .\sherpa-onnx-paraformer-zh-small-2024-03-09\model.int8.onnx models\asr\
Copy-Item .\sherpa-onnx-paraformer-zh-small-2024-03-09\tokens.txt models\asr\
curl.exe -L -o models\vad\silero_vad.onnx https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx
```

The model directory can also be selected with `--models-dir` or
`VOICE_RING_MODELS`.

### Install into DSH

The repository root and `dsh-plugin/` both declare a DSH bundle. Both DSH Git
repository install and local-directory install work.

#### Option A: local directory

1. DSH: **Plugins → Add plugin → Local directory**.
2. Select this repository's `dsh-plugin/` directory (the layer containing
   `package.json`, `index.js`, and `cordis.patch.yml`). DSH links the local
   directory; do not move it afterwards.
3. The plugin display name, package name, and row id are all `sky-dive-dsh`.
4. Without moving the repo, the default `projectDir` (the parent of
   `dsh-plugin/`) and `pythonExe` (`.venv\Scripts\python.exe`) work directly.
   Use absolute paths if the repo or Python environment was moved.

#### Option B: Git repository

1. First prepare a local clone with `.venv`, dependencies, `models/`, and
   Ollama. DSH installs plugin source from Git; it does not include the ignored
   `.venv` or `models/`.
2. DSH: **Plugins → Add plugin → Git repository** and use:

   ```text
   https://github.com/hzhfjfj/sky-dive-dsh
   ```

3. Open the sky-dive-dsh plugin config and set `projectDir` to the prepared
   local clone (the directory with `.venv` and `models/`) and `pythonExe` to
   `.venv\Scripts\python.exe` (or an absolute path).
4. Disable any old **Voice Ring** plugin, enable sky-dive-dsh, and restart DSH.

#### Option C: DSH CLI

If your DSH installation provides the CLI, let DSH's plugin manager install it
(replace `desktop` with your profile name; the web profile is usually `web`):

```powershell
# Desktop profile
npx @deepseek-ai/dsh plugin --profile desktop add github:hzhfjfj/sky-dive-dsh

# Web profile
npx @deepseek-ai/dsh plugin --profile web add github:hzhfjfj/sky-dive-dsh
```

A CLI install also does not create `.venv`/models or fill in `projectDir`; point
the plugin at your prepared local directory as described below.

#### Common configuration

| Setting | Default | Meaning |
|---|---|---|
| `projectDir` | parent of `dsh-plugin/` | sky-dive-dsh project directory (use the prepared local directory for a Git install) |
| `pythonExe` | Windows: `.venv\Scripts\python.exe`; macOS: `.venv/bin/python` (relative to `projectDir`) | Python with dependencies installed |
| `cerebellumModel` | `qwen3.5:4b` | Local cerebellum / integrated vision model |
| `cerebellumHost` | `http://127.0.0.1:11434` | Ollama endpoint |
| `cerebellumEnabled` | `true` | Enable/disable the local cerebellum |
| `dataDir` | empty (use the user data directory) | Optional data directory |

State a single Voice Ring backend at a time. The plugin itself needs no `npm
install` or frontend build. Save config and restart the plugin or backend.

#### Verify

- Open `http://127.0.0.1:8765/status`; the JSON should contain
  `"listening": true`.
- The DSH plugin overlay/sidebar should appear.
- Say "小D + your request"; you should get a pre-ack, then the DSH final reply
  through the mouth.
- If the backend does not start, check `projectDir`, `pythonExe`, dependencies,
  and models. Disable the plugin and run
  `.\.venv\Scripts\python.exe -m voice_ring --dsh-mode --watch-stdin --dsh-port 8765`
  manually to see the startup error.

### Update and uninstall

Disable/remove the plugin in DSH. For local-directory installs: disable the
plugin, `git pull`, then re-enable or restart DSH. For Git installs, reinstall or
update the repository through DSH. After moving the repo, re-add the local
plugin or update `projectDir`.

## Installation pitfalls

These are the issues that came up in real installations. The Chinese README has
the expanded version with exact paths and YAML.

### “This package did not declare a bundle” from a Git install

Older repository versions did not declare the DSH bundle at the repo root.
Use the current version (`v1.1.2` or newer). For old versions, use a local
directory and pick the layer containing `package.json` and `cordis.patch.yml`
(repo root or `dsh-plugin/`).

### Installed but “status request timeout” / “TTS off”

A Git-installed package has no `.venv` or `models/`. The default `projectDir`
points into DSH's `node_modules`, so the Python backend does not start. Set
`projectDir`/`pythonExe` to a prepared local clone and verify
`http://127.0.0.1:8765/status`. Do not point `projectDir` at
`node_modules\sky-dive-dsh` unless you install `.venv` and models there.

### Config UI missing or values not taking effect

Use DSH's plugin settings when available. Otherwise edit the profile patch file
(default desktop profile:
`%USERPROFILE%\.dsh\profiles\desktop\cordis.patch.yml`) and restart DSH:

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

A matching DSH config override replaces the complete bundle config, so include
all fields. Back up the file before editing.

### Port/microphone conflicts

Disable old Voice Ring / voice-bridge plugins and other microphone users. Run
only one Voice Ring backend on `8765` at a time. If the status endpoint
responds with unexpected behavior, check which Python process owns the port.

### Local directory moved

Local installs are links. Remove and re-add the new `dsh-plugin/` directory, or
update `projectDir` and `pythonExe`, then restart.

### Updates not visible

- Python backend changes: restart the backend or re-enable the plugin.
- DSH client plugin changes: refresh/restart DSH.
- Git package updates: reinstall/update through DSH. Editing files under
  `node_modules` does not update the package.
- Git installs never add `.venv` or `models/`; recheck `projectDir` after each
  update.

### Missing ears or cerebellum

Check `pythonExe`, `requirements.txt` installation, the three model files, and
`ollama pull qwen3.5:4b` / `http://127.0.0.1:11434`.

## Model configuration

### Main brain: DSH

sky-dive-dsh does not store or take over the DSH main model. Choose it in
DSH's model settings. sky-dive-dsh only sends recognized speech into the active
DSH session and reads the final reply through the mouth.

### Local cerebellum: Ollama text model

```powershell
ollama pull qwen3.5:4b
ollama serve
```

Ollama defaults to `http://127.0.0.1:11434`. Configure the plugin with
`cerebellumModel`, `cerebellumHost`, and `cerebellumEnabled`. You can also set
environment variables before starting the backend:

```powershell
$env:VOICE_RING_CEREBELLUM_ENABLED = "1"
$env:VOICE_RING_CEREBELLUM_MODEL = "qwen3.5:4b"
$env:VOICE_RING_CEREBELLUM_HOST = "http://127.0.0.1:11434"
```

If the local cerebellum is unavailable, pre-acks fall back to the Voice Ring
model settings (`DEEPSEEK_API_KEY` or `OPENAI_API_KEY`).

### Eyes: vision model

Default: local Ollama `qwen3.5:4b`. An OpenAI-compatible vision endpoint is also
supported.

```powershell
# List visible windows
.\.venv\Scripts\python.exe -m vision_eye windows

# Capture a window
.\.venv\Scripts\python.exe -m vision_eye capture --window "Window title" --out shots\screen.png

# Ask the local vision model
.\.venv\Scripts\python.exe -m vision_eye ask --image shots\screen.png --task describe --model qwen3.5:4b

# Use an OpenAI-compatible vision model
.\.venv\Scripts\python.exe -m vision_eye ask --provider openai `
  --base-url "https://example.com/v1" --model "vision-model" --api-key "your-key" `
  --image shots\screen.png --task describe
```

| Environment variable | Meaning |
|---|---|
| `VISION_EYE_PROVIDER` | `ollama` or `openai` |
| `VISION_EYE_MODEL` | Vision model; default `qwen3.5:4b` |
| `VISION_EYE_BASE_URL` | OpenAI-compatible base URL |
| `VISION_EYE_API_KEY` | OpenAI-compatible API key |
| `OLLAMA_HOST` | Ollama endpoint; default `http://127.0.0.1:11434` |

The DSH plugin backend uses the plugin's `cerebellumModel` and
`cerebellumHost` for integrated screen reads. Changing `VISION_EYE_MODEL` only
affects the standalone `vision_eye` CLI. Images go only to the configured
vision service; Windows OCR is a fallback for text-panel reads.

### Ears: offline ASR / VAD

The ear models are the files in `models/asr` and `models/vad`. They are
selected by `models/` in the project, `--models-dir`, or `VOICE_RING_MODELS`.
ASR uses sherpa-onnx Paraformer-small (Chinese, CPU); VAD uses Silero. Wake-word
matching is based on ASR text and pinyin rules.

### Mouth: TTS engines and models

TTS settings live in the user data directory (default
`%LOCALAPPDATA%\VoiceRingPython\settings.json`). Stop the DSH plugin and run
`.\.venv\Scripts\python.exe -m voice_ring` to use the UI, or edit the TTS part
of the settings file:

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

- `provider`: `edge` (online Edge neural TTS), `sapi` (Windows offline),
  `local` (local VITS, offline).
- `voice`: Edge voice, e.g. `zh-CN-XiaoxiaoNeural` or `zh-CN-YunxiNeural`.
- `rate`: e.g. `+0%`, `+10%`, `-10%`.

Optional local VITS: place `vits-icefall-zh-aishell3` under
`%LOCALAPPDATA%\VoiceRingPython\models\tts\vits-icefall-zh-aishell3\` with
`model.onnx`, `lexicon.txt`, `tokens.txt` (and optional `date.fst`, `phone.fst`,
`number.fst`), then set `provider` to `local`. Edge or local VITS failure falls
back to SAPI. Restart the plugin/backend after changing TTS settings.

## Run and use

With the DSH plugin enabled, the backend starts automatically. Then say:

```text
小D + the task you want to give DSH
```

After recognition, the local cerebellum makes a fast judgment, DSH executes the
task in the current session, a new voice command cancels the current turn, and
the final reply is spoken by the mouth.

Manual backend startup for debugging:

```powershell
.\.venv\Scripts\python.exe -m voice_ring --dsh-mode --watch-stdin --dsh-port 8765
```

The eyes are an independent module and work without the voice backend:

```powershell
.\.venv\Scripts\python.exe -m vision_eye --help
```

## Data and privacy

- Data directory: `%LOCALAPPDATA%\VoiceRingPython` on Windows, `~/.voiceringpython`
  on macOS (override with `--data-dir`
  or `VOICE_RING_DATA`).
- Model directory: `models/` (override with `--models-dir` or
  `VOICE_RING_MODELS`).
- Logs and the background-noise library live in the data directory.
- API keys use Windows DPAPI or the macOS login Keychain where supported, or
  environment variables; they are never written to the repository.
- The eyes send screenshots to the configured vision model. The ears perform
  offline recognition locally. Edge TTS sends text to be spoken to Edge's
  service; system voices (Windows SAPI / macOS `say`) and local VITS run
  offline.
- The bridge listens on `127.0.0.1` only. Runtime data, models, screenshots, and
  reports are not published with the repository.

## Layout

```text
voice_ring/       ears, mouth, local cerebellum, DSH bridge, settings, runtime
vision_eye/       eyes: screen capture, image understanding, vision providers
dsh-plugin/       DSH plugin (host side starts the Voice Ring backend)
tests/            automated tests
tools/            local helper scripts
docs/             demo media, demo notes, launch kit
setup.ps1/.bat    Windows one-click setup helper
setup.sh          macOS one-click setup helper
docs/MACOS.md     macOS port, permissions and troubleshooting
```

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

macOS:

```bash
.venv/bin/python -m pytest -q
```

Most tests use fake ASR, model, and TTS objects; tests that need real model
files or audio hardware are skipped when prerequisites are unavailable. CI runs
the suite on Windows with Python 3.12.

## Notes

- The public project name, DSH plugin display name, package name, and plugin row
  id are all **sky-dive-dsh**. Internal Python modules keep the historical
  `voice_ring` name; Windows keeps `%LOCALAPPDATA%\VoiceRingPython` and macOS
  uses `~/.voiceringpython`.
- Third-party components (sherpa-onnx, Ollama, edge-tts, PySide6, etc.) keep
  their own licenses.
- This repository is the DSH edition and supports Windows and macOS; Linux is
  not adapted.
- The repository does not contain ASR/VAD, Ollama, or VITS model files, API
  keys, or runtime data.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Security reports should follow
[SECURITY.md](SECURITY.md). Sharing copy and community notes are in
[docs/LAUNCH_KIT.md](docs/LAUNCH_KIT.md).

If sky-dive-dsh saves you time, a star helps.

## License

[MIT](LICENSE)
