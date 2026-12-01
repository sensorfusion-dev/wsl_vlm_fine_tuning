#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/common_gpu.sh"

echo "[verify] user=$(whoami)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

python - "$PROJECT_ROOT/models" <<'PY'
import os
import sys
import torch
import bitsandbytes as bnb
import swift
from transformers import AutoConfig, AutoTokenizer, AutoProcessor

print("torch:", torch.__version__, "cuda_available:", torch.cuda.is_available())
print("device:", torch.cuda.get_device_name(0), "capability:", torch.cuda.get_device_capability(0))

layer = bnb.nn.Linear4bit(
    128, 128, bias=False, compute_dtype=torch.float16, quant_type="nf4"
).to("cuda")
x = torch.randn(2, 128, device="cuda", dtype=torch.float16)
y = layer(x)
print("bnb_4bit_out:", tuple(y.shape), y.dtype)
print("ms-swift:", swift.__version__)

models_dir = sys.argv[1]
qwen_dir = os.path.join(models_dir, "Qwen3-VL-8B-Instruct")
intern_dir = os.path.join(models_dir, "InternVL3-8B")

if os.path.isdir(qwen_dir):
    qc = AutoConfig.from_pretrained(qwen_dir, local_files_only=True)
    qp = AutoProcessor.from_pretrained(qwen_dir, local_files_only=True)
    print("offline_qwen3_vl:", qc.model_type, type(qp).__name__)

if os.path.isdir(intern_dir):
    ic = AutoConfig.from_pretrained(intern_dir, trust_remote_code=True, local_files_only=True)
    it = AutoTokenizer.from_pretrained(intern_dir, trust_remote_code=True, local_files_only=True)
    print("offline_internvl3:", ic.model_type, type(it).__name__)
PY

swift sft --help | head -n 5
echo "[verify] ALL CHECKS PASSED"
