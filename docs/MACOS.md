# macOS support

This tree contains a macOS port of sky-dive-dsh. Windows code paths are kept
unchanged; macOS gets native implementations of the same pieces.

Verified on: macOS 27.3.1 (arm64, Apple Silicon), Python 3.12, DSH Desktop
0.4.0-rc.2. Xcode Command Line Tools (`xcode-select --install`) are needed once
for the Swift helpers.

## What changed

| Area | Windows | macOS |
|---|---|---|
| Screen / window capture (`vision_eye/capture.py`) | Win32 `PrintWindow` | Quartz window list + `/usr/sbin/screencapture -l` |
| Live viewer OCR (`voice_ring/live_companion.py`) | WinRT OCR | `Vision` framework via `voice_ring/macos_ocr.swift` |
| Offline system TTS (`voice_ring/feedback/tts.py`) | Windows SAPI | `/usr/bin/say` (`MacSayTts`) |
| API key at rest (`voice_ring/settings.py`) | Windows DPAPI | login Keychain via `/usr/bin/security` |
| DSH host Python (`dsh-plugin/index.js`) | `.venv\Scripts\python.exe` | `.venv/bin/python` |
| Setup | `setup.ps1` / `setup.bat` | `setup.sh` |

The TTS provider id `sapi` is kept for settings/status compatibility; on macOS
it means the offline macOS system voice and the UI labels it accordingly.

## Install

```bash
cd sky-dive-dsh
chmod +x setup.sh
./setup.sh
```

`setup.sh` creates `.venv`, installs `requirements.txt`, downloads
Paraformer-small ASR + Silero VAD into `models/`, and checks Ollama
(`qwen3.5:4b`). Useful flags:

```bash
./setup.sh --dry-run
./setup.sh --skip-models
./setup.sh --skip-ollama
./setup.sh --skip-deps
```

On macOS the Python requirements include `pyobjc-framework-Quartz` (for window
enumeration) and omit `pywin32` / WinRT packages.

## Permissions

Open **System Settings → Privacy & Security** and allow the app that runs the
backend (DeepSeek Harness Desktop, or Terminal/iTerm for manual runs):

- **Screen Recording** — required for window titles, screenshots and the live
  viewer OCR. Without it the plugin reports a clear permission error instead
  of returning a black image.
- **Microphone** — required by the ears (`sounddevice` input stream).

After changing Screen Recording, quit and reopen DeepSeek Harness. DSH's own
Computer Use (if you enable it) may separately ask for Accessibility.

## DSH plugin

The host now resolves `.venv/bin/python` on macOS by default. Add the plugin
from the local directory:

1. Plugins → Add plugin → Local directory → choose `sky-dive-dsh/dsh-plugin`.
2. Keep the defaults if the repository has not moved:
   - `projectDir`: parent of `dsh-plugin/` (the repository root)
   - `pythonExe`: `.venv/bin/python`
3. If installed from Git instead, set `projectDir` to the prepared local clone
   (the one that has `.venv/` and `models/`).

Manual backend run for troubleshooting:

```bash
.venv/bin/python -m voice_ring --dsh-mode --watch-stdin --dsh-port 8765
curl http://127.0.0.1:8765/status
```

## TTS on macOS

- Default: Edge neural voice (`edge-tts` + `sounddevice`), same as Windows.
- Offline fallback / selectable provider `sapi`: `/usr/bin/say`. It picks the
  first `zh_CN` voice reported by `say -v '?'`. Override with
  `VOICE_RING_SAY_VOICE=<voice name>`; list available names with
  `say -v '?'`.

## API key storage

On macOS the model API key is stored in the login Keychain as a generic
password (service `VoiceRingPython`, account `model-api-key`). Override the
service name with `VOICE_RING_KEYCHAIN_SERVICE`. `settings.json` only contains
a marker, never the secret. If Keychain access fails the key is not written
and a warning is shown.

## Vision / OCR details

- Window enumeration uses `Quartz.CGWindowListCopyWindowInfo` and captures the
  chosen window with `screencapture -x -o -l <CGWindowID>`.
- `voice_ring/macos_ocr.swift` is compiled on first use into
  `~/Library/Caches/VoiceRingPython/macos-ocr-<hash>` with
  `/usr/bin/swiftc` (Vision + ImageIO). Override the cache root with
  `VOICE_RING_CACHE_DIR`.
- The standalone `vision_eye` CLI works on macOS, for example:

  ```bash
  .venv/bin/python -m vision_eye windows
  .venv/bin/python -m vision_eye capture --out shots/screen.png
  .venv/bin/python -m vision_eye ask --image shots/screen.png --task describe
  ```

## Data and logs

The default data directory remains `~/.voiceringpython` on macOS (Windows uses
`%LOCALAPPDATA%\VoiceRingPython`). Override with `--data-dir` or
`VOICE_RING_DATA`.

## Known limits

- Live viewer OCR targets the macOS `直播伴侣` window; if that app is absent
  the monitor simply reports `未找到直播伴侣窗口` and does not affect voice
  input.
- The macOS `say` fallback is not sample-accurate and does not support
  priority welcome phrases; those use Edge/local TTS, as on Windows SAPI.
- Intel Macs use the same code path but were not tested on this machine.
