#!/usr/bin/env bash
set -euo pipefail

export DEBIAN_FRONTEND=noninteractive

echo "[1/4] Installing system packages..."
apt-get update
apt-get install -y curl git build-essential python3-dev libgl1 libglib2.0-0

echo "[2/4] Installing uv..."
if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh
fi

echo "[3/4] Creating Python 3.11 venv at /opt/venv..."
uv python install 3.11
mkdir -p /opt/venv
chown -R trainer:trainer /opt/venv

su - trainer -c '
set -euo pipefail
uv venv /opt/venv --python 3.11
source /opt/venv/bin/activate
echo "[4/4] Installing PyTorch (CUDA 12.4) and ms-swift..."
uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
uv pip install "ms-swift[all]" bitsandbytes peft accelerate transformers qwen-vl-utils timm einops sentencepiece protobuf huggingface_hub
'

echo "Done! /opt/venv is ready."
