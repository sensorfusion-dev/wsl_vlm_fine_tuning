#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/common_gpu.sh"

MODELS_DIR="${MODELS_DIR:-$PROJECT_ROOT/models}"
mkdir -p "$MODELS_DIR"

python - "$MODELS_DIR" <<'PY'
import os
import sys
from huggingface_hub import snapshot_download

models_dir = sys.argv[1]
targets = [
    ("Qwen/Qwen3-VL-8B-Instruct", os.path.join(models_dir, "Qwen3-VL-8B-Instruct")),
    ("OpenGVLab/InternVL3-8B", os.path.join(models_dir, "InternVL3-8B")),
]

for repo_id, local_dir in targets:
    print(f"[download] Downloading {repo_id} -> {local_dir} ...", flush=True)
    snapshot_download(
        repo_id=repo_id,
        local_dir=local_dir,
        resume_download=True,
    )
    print(f"[download] Completed {repo_id}", flush=True)
PY
