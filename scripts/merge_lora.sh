#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo "Usage: $0 <checkpoint_adapter_dir> [output_dir] [extra swift export args...]"
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/common_gpu.sh"

ADAPTER_DIR="$1"
OUTPUT_DIR="${2:-${ADAPTER_DIR}-merged}"
shift $(( $# >= 2 ? 2 : 1 ))

swift export \
    --adapters "$ADAPTER_DIR" \
    --use_hf "$USE_HF" \
    --merge_lora true \
    --torch_dtype float16 \
    --output_dir "$OUTPUT_DIR" \
    "$@"
