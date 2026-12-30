# Changelog

All notable changes to this project are documented here. Versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased] - macOS support

### Added

- macOS port: Quartz window enumeration plus `screencapture -l` window capture
  in `vision_eye/capture.py`.
- macOS Vision OCR helper (`voice_ring/macos_ocr.swift`) for the live viewer
  reader (`MacLiveReader`), with automatic compilation into the user cache.
- Offline macOS system TTS (`MacSayTts`, `/usr/bin/say`) as the `sapi`
  provider/fallback; the existing provider id stays compatible.
- macOS login Keychain storage for the model API key (`security` CLI), with a
  marker-only `settings.json`.
- `setup.sh` macOS setup helper and `docs/MACOS.md`; platform-aware default
  Python path in the DSH plugin host and TTS labels in the UI/client.
- Platform-marked Python dependencies: macOS installs
  `pyobjc-framework-Quartz`; `pywin32`/WinRT are Windows-only.

## [1.2.2] - 2026-12-24

### Fixed

- Long natural-language voice commands were being discarded by the ring
  engine's 3-second validity window. A 4.76-second request such as
  “小迪，根据他的名字你分析一下他是帮别人做什么” was recognized correctly but
  rejected as `stage=time`.
- Raised the validity window to 12 seconds, which covers normal multi-second
  DSH requests while still limiting stale ring audio. Added a regression test
  for commands longer than three seconds and updated the configuration test and
  documentation.

## [1.2.1] - 2026-12-24

### Added

- DSH host plugin now performs a **startup health check** after attaching or
  spawning the backend: `listening`, microphone blocks/restarts, cerebellum,
  and TTS are logged through the `[sky-dive-dsh] health(startup)` line.
- Continuous health monitoring watches for a wedged microphone stream. If input
  blocks stop progressing while the backend keeps reconnecting the mic, the
  host restarts the whole backend once (three-minute cooldown) so the audio
  stack is reopened.
- The DSH overlay now flags the microphone as unhealthy when input blocks are
  zero while automatic reconnects are already happening.

### Fixed

- Recovery from an audio-input stream that stayed alive but delivered no
  callbacks (the backend's own five-second stream restart could not recover it;
  a full backend restart could).

## [1.2.0] - 2026-12-23

### Added

- **One-click Windows setup** (`setup.ps1` / `setup.bat`): creates `.venv`, installs
  Python dependencies, downloads the Paraformer-small ASR model and Silero VAD
  model, and checks/pulls the Ollama model. DSH plugin installation remains a
  UI step by design.
- **30-second demo**: `docs/demo.mp4` (with English voiceover), `docs/demo.gif`,
  and `docs/demo-poster.png`. The demo uses real local-vision, offline-ASR,
  local-cerebellum pre-ack, and Edge TTS outputs; see `docs/DEMO.md`.
- **English README** (`README.en.md`) with installation, model-configuration,
  privacy, and troubleshooting coverage.
- **GitHub Actions CI** for Windows tests (`.github/workflows/tests.yml`).
- Project health files: `CONTRIBUTING.md`, `SECURITY.md`, issue templates, and
  a pull-request template.
- **Launch kit** (`docs/LAUNCH_KIT.md`) with ready-to-post copy for DSH,
  LocalLLaMA, Show HN, V2EX, Zhihu, and Bilibili.

### Changed

- README now starts with demo media, CI/release/license badges, language links,
  and the one-click setup path.
- DSH final replies queue behind the pre-action acknowledgement instead of
  interrupting it; late replies from an earlier turn are suppressed. A new user
  voice command still interrupts old playback and the old DSH turn.
- `README.md` installation section now includes the installer and links to the
  expanded troubleshooting section.

## [1.1.4] - 2026-12-23

### Added

- README “安装踩坑与排查” section covering the DSH bundle-install error,
  missing `.venv`/models after a Git install, profile `cordis.patch.yml`
  overrides, port/microphone conflicts, moved local checkouts, stale plugin
  code, and missing models/Ollama.

## [1.1.3] - 2026-12-23

### Fixed

- DSH final replies no longer cut off the local pre-action acknowledgement; they
  queue behind current audio.
- Final replies from a turn that existed before a new voice command are no
  longer read aloud.
- Added unit tests for queued announcements and stale-reply handling.

### Changed

- A new user voice command still interrupts old playback and the old DSH turn.
- Windows SAPI fallback remains interruptive because it has no queue API.

## [1.1.2] - 2026-12-23

### Added

- Repository root now declares the DSH bundle, so DSH can install directly from
  the Git repository URL.

### Fixed

- “这个包没有声明组合包，不能作为插件管理” when installing from Git.

## [1.1.1] - 2026-12-23

### Added

- Expanded DSH installation instructions and plugin naming alignment under
  `sky-dive-dsh`.

## [1.1.0] - 2026-12-23

### Added

- First public release.
- Eyes (screen capture + vision models), ears (Paraformer-small ASR + Silero
  VAD), mouth (Edge TTS / SAPI / optional local VITS), and local Ollama
  cerebellum.
- DSH plugin bridge and pre-action acknowledgement queue.
- Windows setup and model documentation.

[1.2.2]: https://github.com/hzhfjfj/sky-dive-dsh/releases/tag/v1.2.2
[1.2.1]: https://github.com/hzhfjfj/sky-dive-dsh/releases/tag/v1.2.1
[1.2.0]: https://github.com/hzhfjfj/sky-dive-dsh/releases/tag/v1.2.0
[1.1.4]: https://github.com/hzhfjfj/sky-dive-dsh/releases/tag/v1.1.4
[1.1.3]: https://github.com/hzhfjfj/sky-dive-dsh/releases/tag/v1.1.3
[1.1.2]: https://github.com/hzhfjfj/sky-dive-dsh/releases/tag/v1.1.2
[1.1.1]: https://github.com/hzhfjfj/sky-dive-dsh/releases/tag/v1.1.1
[1.1.0]: https://github.com/hzhfjfj/sky-dive-dsh/releases/tag/v1.1.0
