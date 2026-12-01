#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo "Usage: $0 <checkpoint_adapter_dir> [extra swift infer args...]"
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/common_gpu.sh"

ADAPTER_DIR="$1"
shift

swift infer \
    --adapters "$ADAPTER_DIR" \
    --use_hf "$USE_HF" \
    --torch_dtype float16 \
    --attn_impl sdpa \
    --stream true \
    "$@"
