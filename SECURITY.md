# Security Policy

## Reporting a vulnerability

Please report security issues privately through
[GitHub Security Advisories](https://github.com/hzhfjfj/sky-dive-dsh/security/advisories/new).
Do not open a public issue for a vulnerability.

Include:

- affected version and Windows version;
- the component (`voice_ring`, `vision_eye`, `dsh-plugin`, installer, or CI);
- steps to reproduce;
- impact and any proof of concept that does not expose private data.

We aim to acknowledge reports and coordinate a fix and disclosure. This is a
small open-source project, so response times are best-effort.

## Supported versions

Security fixes are made on the latest release line. Users are encouraged to use
the current release or `main`.

## Security-relevant surfaces

- **Microphone and ASR**: audio stays local except for the configured model/TTS
  services. The repository does not upload recordings to the maintainers.
- **Screen capture and vision**: screenshots are sent only to the configured
  vision provider (`ollama` locally or an OpenAI-compatible endpoint).
- **DSH bridge**: bound to `127.0.0.1:8765`; it is a local write path for DSH
  voice commands and replies. Do not expose it to a public network or reverse
  proxy.
- **Credentials**: API keys are stored with Windows DPAPI where supported, or
  supplied through environment variables. They are never committed.
- **DSH profile**: the setup script does not modify the DSH profile. DSH plugin
  installation and configuration remain under DSH's own plugin manager.
- **Runtime data**: logs, settings, voice recordings, screenshots, and reports
  live under `%LOCALAPPDATA%\VoiceRingPython` (or the configured data dir) and
  are not part of the repository.

Please include screenshots/logs only after removing private information.
