"""Record a clean reference sample for local voice cloning."""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import sounddevice as sd
import soundfile as sf


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=float, default=45.0)
    parser.add_argument("--delay", type=float, default=0.0)
    parser.add_argument("--out", default="")
    parser.add_argument("--device", type=int, default=None)
    args = parser.parse_args()

    if args.delay > 0:
        time.sleep(args.delay)
    device = args.device
    if device is None:
        device = sd.default.device[0]
    info = sd.query_devices(device, "input")
    rate = int(round(float(info.get("default_samplerate") or 48000)))
    channels = 1
    block = int(rate * 0.05)
    out = Path(args.out) if args.out else Path("results") / f"reference-voice-{datetime.now().strftime('%Y%m%d-%H%M%S')}.wav"
    out.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    recording = sd.rec(
        int(args.seconds * rate),
        samplerate=rate,
        channels=channels,
        dtype="int16",
        device=device,
        blocking=True,
    )
    sd.wait()
    sf.write(str(out), recording, rate, subtype="PCM_16")
    result = {
        "saved": str(out.resolve()),
        "seconds": round(args.seconds, 2),
        "sample_rate": rate,
        "device": str(info.get("name") or device),
        "elapsed_s": round(time.perf_counter() - started, 2),
    }
    Path("results").mkdir(exist_ok=True)
    Path("results/reference-recording.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
