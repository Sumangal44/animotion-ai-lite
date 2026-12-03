#!/usr/bin/env bash
set -euo pipefail

# AniMotion AI Lite — Setup & Launch Script for macOS Apple Silicon (M1 8GB)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

VENV_DIR="$SCRIPT_DIR/.venv"
MODELS_DIR="$SCRIPT_DIR/models"

export PYTORCH_ENABLE_MPS_FALLBACK=1

echo "==> Checking FFmpeg..."
if ! command -v ffmpeg >/dev/null 2>&1 || ! command -v ffprobe >/dev/null 2>&1; then
  if command -v brew >/dev/null 2>&1; then
    echo "Installing ffmpeg via Homebrew..."
    brew install ffmpeg
  else
    echo "Error: ffmpeg/ffprobe not found and Homebrew is not installed."
    echo "Install Homebrew (https://brew.sh) and run: brew install ffmpeg"
    exit 1
  fi
fi

echo "==> Setting up Python 3.11 virtual environment..."
if [ ! -d "$VENV_DIR" ]; then
  if command -v uv >/dev/null 2>&1; then
    uv python install 3.11
    uv venv --python 3.11 "$VENV_DIR"
  elif command -v python3.11 >/dev/null 2>&1; then
    python3.11 -m venv "$VENV_DIR"
  else
    echo "Error: Neither 'uv' nor 'python3.11' was found."
    echo "Install via Homebrew: brew install python@3.11"
    exit 1
  fi
fi

# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"

if ! python -c "import torch, cv2, gradio, psutil" >/dev/null 2>&1; then
  echo "==> Installing Python dependencies..."
  if command -v uv >/dev/null 2>&1; then
    uv pip install --python "$VENV_DIR/bin/python" -r "$SCRIPT_DIR/requirements.txt"
  else
    python -m pip install --upgrade pip
    pip install -r "$SCRIPT_DIR/requirements.txt"
  fi
fi

mkdir -p "$MODELS_DIR" "$SCRIPT_DIR/outputs" "$SCRIPT_DIR/uploads"

download_weight() {
  local filename="$1"
  local url="$2"
  local dest="$MODELS_DIR/$filename"
  if [ ! -f "$dest" ]; then
    echo "==> Downloading $filename..."
    curl -fL --progress-bar -o "${dest}.tmp" "$url"
    mv "${dest}.tmp" "$dest"
  fi
}

# Download default model automatically; pass --all-models to fetch all 4 styles upfront.
download_weight \
  "face_paint_512_v2.pt" \
  "https://github.com/bryandlee/animegan2-pytorch/raw/main/weights/face_paint_512_v2.pt"

if [ "${1:-}" = "--all-models" ]; then
  shift
  download_weight \
    "paprika.pt" \
    "https://github.com/bryandlee/animegan2-pytorch/raw/main/weights/paprika.pt"
  download_weight \
    "celeba_distill.pt" \
    "https://github.com/bryandlee/animegan2-pytorch/raw/main/weights/celeba_distill.pt"
  download_weight \
    "face_paint_512_v1.pt" \
    "https://github.com/bryandlee/animegan2-pytorch/raw/main/weights/face_paint_512_v1.pt"
fi

echo "==> Launching AniMotion AI Lite..."
exec python "$SCRIPT_DIR/app.py" "$@"
