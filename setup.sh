#!/usr/bin/env bash
# macOS setup helper for sky-dive-dsh.
#
# Creates .venv, installs Python dependencies, downloads the ASR/VAD models,
# and checks Ollama. It never changes the DSH profile.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_PY="$ROOT/.venv/bin/python"
DRY_RUN=0
SKIP_DEPS=0
SKIP_MODELS=0
SKIP_OLLAMA=0
ASR_URL="https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-paraformer-zh-small-2024-03-09.tar.bz2"
VAD_URL="https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx"
ASR_MODEL_MIRROR="https://hf-mirror.com/csukuangfj/sherpa-onnx-paraformer-zh-small-2024-03-09/resolve/main/model.int8.onnx"
ASR_TOKENS_MIRROR="https://hf-mirror.com/csukuangfj/sherpa-onnx-paraformer-zh-small-2024-03-09/resolve/main/tokens.txt"
VAD_MIRROR="https://hf-mirror.com/onnx-community/silero-vad/resolve/main/onnx/model.onnx"
OLLAMA_MODEL="${SKY_DIVE_OLLAMA_MODEL:-qwen3.5:4b}"

usage() {
  cat <<'EOF'
Usage: ./setup.sh [options]

  --dry-run       Show what would be done
  --skip-deps     Skip pip install of requirements.txt
  --skip-models   Skip ASR/VAD model downloads
  --skip-ollama   Skip Ollama checks
  -h, --help      Show this help
EOF
}

for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=1 ;;
    --skip-deps) SKIP_DEPS=1 ;;
    --skip-models) SKIP_MODELS=1 ;;
    --skip-ollama) SKIP_OLLAMA=1 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $arg" >&2; usage >&2; exit 2 ;;
  esac
done

if [ "$(uname -s)" != "Darwin" ]; then
  echo "setup.sh requires macOS. On Windows use setup.ps1 or setup.bat." >&2
  exit 1
fi

step() { printf '\n== %s ==\n' "$1"; }
info() { printf '  [info] %s\n' "$1"; }
note() { printf '  [note] %s\n' "$1"; }
ok() { printf '  [ok] %s\n' "$1"; }

fetch_file() {
  local url="$1" output="$2"
  local partial="${output}.part"
  rm -f "$partial"
  if curl -fL --http1.1 --retry 2 --retry-delay 2 --connect-timeout 15 --max-time 600 \
      -o "$partial" "$url"; then
    mv "$partial" "$output"
    return 0
  fi
  rm -f "$partial"
  return 1
}

find_python() {
  local candidate
  for candidate in python3.12 python3.13 python3.11 python3.10 python3; do
    if command -v "$candidate" >/dev/null 2>&1; then
      if "$candidate" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' >/dev/null 2>&1; then
        command -v "$candidate"
        return 0
      fi
    fi
  done
  return 1
}

PY="$(find_python || true)"
if [ -z "$PY" ] && [ "$DRY_RUN" -eq 0 ]; then
  if ! command -v uv >/dev/null 2>&1; then
    echo "Python 3.10+ was not found. Install it (https://www.python.org/downloads/) or uv, then rerun." >&2
    exit 1
  fi
fi

if [ "$DRY_RUN" -eq 1 ]; then
  echo "== sky-dive-dsh macOS setup (dry run) =="
  info "Would create $ROOT/.venv with ${PY:-Python 3.10+}"
  [ "$SKIP_DEPS" -eq 1 ] || info "Would install requirements.txt into .venv"
  [ "$SKIP_MODELS" -eq 1 ] || info "Would download Paraformer-small ASR + Silero VAD into models/"
  [ "$SKIP_OLLAMA" -eq 1 ] || info "Would check Ollama and model $OLLAMA_MODEL"
  exit 0
fi

step "1/4 Python environment"
if [ -x "$VENV_PY" ]; then
  ok ".venv already exists"
else
  if command -v uv >/dev/null 2>&1; then
    if [ -n "$PY" ]; then
      info "Creating .venv with uv + $PY"
      uv venv --seed --python "$PY" "$ROOT/.venv"
    else
      info "Creating .venv with uv + Python 3.12"
      uv venv --seed --python 3.12 "$ROOT/.venv"
    fi
  else
    info "Creating .venv with $PY"
    "$PY" -m venv "$ROOT/.venv"
  fi
fi

if [ "$SKIP_DEPS" -eq 0 ]; then
  step "2/4 Python dependencies"
  if command -v uv >/dev/null 2>&1; then
    uv pip install --python "$VENV_PY" -r "$ROOT/requirements.txt"
  else
    "$VENV_PY" -m pip install --upgrade pip
    "$VENV_PY" -m pip install -r "$ROOT/requirements.txt"
  fi
  ok "Python dependencies installed"
else
  step "2/4 Python dependencies (skipped)"
fi

step "3/4 Ear models (ASR / VAD)"
mkdir -p "$ROOT/models/asr" "$ROOT/models/vad"
if [ "$SKIP_MODELS" -eq 1 ]; then
  note "Model download skipped"
else
  TMPDIR_DL="$(mktemp -d "${TMPDIR:-/tmp}/sky-dive-dsh.XXXXXX")"
  cleanup() { rm -rf "$TMPDIR_DL"; }
  trap cleanup EXIT
  if [ -f "$ROOT/models/asr/model.int8.onnx" ] && [ -f "$ROOT/models/asr/tokens.txt" ]; then
    ok "ASR model already present"
  else
    info "Downloading Paraformer-small ASR model"
    if fetch_file "$ASR_MODEL_MIRROR" "$ROOT/models/asr/model.int8.onnx" \
        && fetch_file "$ASR_TOKENS_MIRROR" "$ROOT/models/asr/tokens.txt"; then
      :
    else
      note "HuggingFace mirror failed; trying the GitHub release archive"
      if fetch_file "$ASR_URL" "$TMPDIR_DL/asr.tar.bz2"; then
        tar -xjf "$TMPDIR_DL/asr.tar.bz2" -C "$TMPDIR_DL"
        ASR_DIR="$(find "$TMPDIR_DL" -type f -name 'model.int8.onnx' -exec dirname {} \; | head -1)"
        if [ -z "$ASR_DIR" ]; then
          echo "ASR archive did not contain model.int8.onnx" >&2
          exit 1
        fi
        cp "$ASR_DIR/model.int8.onnx" "$ROOT/models/asr/model.int8.onnx"
        cp "$ASR_DIR/tokens.txt" "$ROOT/models/asr/tokens.txt"
      else
        echo "ASR model download failed from all sources." >&2
        exit 1
      fi
    fi
    ok "ASR model installed"
  fi
  if [ -f "$ROOT/models/vad/silero_vad.onnx" ]; then
    ok "Silero VAD already present"
  else
    info "Downloading Silero VAD"
    if ! fetch_file "$VAD_MIRROR" "$ROOT/models/vad/silero_vad.onnx"; then
      note "HuggingFace mirror failed; trying the GitHub release asset"
      if ! fetch_file "$VAD_URL" "$ROOT/models/vad/silero_vad.onnx"; then
        echo "Silero VAD download failed from all sources." >&2
        exit 1
      fi
    fi
    ok "Silero VAD installed"
  fi
fi

step "4/4 Ollama (local cerebellum + vision)"
if [ "$SKIP_OLLAMA" -eq 1 ]; then
  note "Ollama check skipped"
else
  OLLAMA_BIN="$(command -v ollama || true)"
  if [ -z "$OLLAMA_BIN" ] && [ -x "/Applications/Ollama.app/Contents/Resources/ollama" ]; then
    OLLAMA_BIN="/Applications/Ollama.app/Contents/Resources/ollama"
  fi
  if curl -fsS --max-time 2 http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
    if curl -fsS --max-time 2 http://127.0.0.1:11434/api/tags | grep -q "$OLLAMA_MODEL"; then
      ok "Ollama is running and $OLLAMA_MODEL is installed"
    else
      note "Ollama is running but $OLLAMA_MODEL is missing. Run: ollama pull $OLLAMA_MODEL"
    fi
  elif [ -n "$OLLAMA_BIN" ]; then
    note "Ollama is installed but not running. Start it, then run: ollama pull $OLLAMA_MODEL"
  else
    note "Ollama is not installed. Install it from https://ollama.com/download, then run: ollama pull $OLLAMA_MODEL"
    note "The plugin still works without the local cerebellum by using your DSH model."
  fi
fi

cat <<EOF

Setup finished.

Next steps:
  1. Grant your terminal / DeepSeek Harness:
     System Settings -> Privacy & Security -> Screen Recording, Accessibility, Microphone
  2. In DSH: Plugins -> Add plugin -> Local directory -> choose:
     $ROOT/dsh-plugin
  3. If you install from Git instead, set the plugin's projectDir to:
     $ROOT
     (pythonExe defaults to .venv/bin/python)
  4. Verify the backend with:
     $VENV_PY -m voice_ring --dsh-mode --watch-stdin --dsh-port 8765
EOF
