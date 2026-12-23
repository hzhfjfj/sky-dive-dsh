# Contributing to sky-dive-dsh

Thanks for helping improve the Sky Dive sensory layer for DeepSeek Harness.
Issues and pull requests are welcome.

## Development setup

Windows 10/11 is required. Python 3.10+ is supported; Python 3.12 is the
tested version.

```powershell
git clone https://github.com/hzhfjfj/sky-dive-dsh.git
cd sky-dive-dsh
.\setup.ps1
```

Or manually:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The setup script also downloads the ASR/VAD models and prepares Ollama. See the
README for the manual steps if you prefer to run them separately.

## Running tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Most tests use fake ASR, model, and TTS objects. Tests needing real model files
or audio hardware are skipped when those prerequisites are unavailable. CI runs
the suite on Windows with Python 3.12.

## Making a change

1. Keep the focus on the **eyes / ears / mouth / local cerebellum** layers of
   DSH. The DSH session remains the main brain.
2. Keep Windows behavior in mind. Do not add macOS/Linux-specific requirements
   without a clear reason.
3. Do not commit `.venv/`, `models/`, screenshots of private screens, API keys,
   logs, or runtime data.
4. Add or update tests for behavior changes. Prefer deterministic fakes over
   real model calls.
5. Update `README.md`, `README.en.md`, and `CHANGELOG.md` when user-facing
   behavior or configuration changes.
6. Keep security-sensitive surfaces local: microphone, screenshot capture, the
   DSH bridge on `127.0.0.1:8765`, and stored credentials.

## Pull requests

- Describe the user-visible problem and what changed.
- Include the test command you ran and its result.
- Link related issues.
- Do not include unrelated formatting-only churn.
- Be ready to discuss edge cases, Windows-specific behavior, and privacy.

## Reporting security issues

Please do not open a public issue for a vulnerability. Follow
[SECURITY.md](SECURITY.md) instead.

## License

By contributing, you agree that your contributions are licensed under the
repository's MIT license.
