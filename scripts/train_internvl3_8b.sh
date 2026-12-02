#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/common_gpu.sh"

LOCAL_MODEL_DIR="$PROJECT_ROOT/models/InternVL3-8B"
if [[ -z "${MODEL_ID:-}" ]]; then
    if [[ -d "$LOCAL_MODEL_DIR" ]]; then
        MODEL_ID="$LOCAL_MODEL_DIR"
    else
        MODEL_ID="OpenGVLab/InternVL3-8B"
    fi
fi

DATASET="${1:-${DATASET:-$PROJECT_ROOT/data/sample_multimodal.jsonl}}"
OUTPUT_DIR="${2:-${OUTPUT_DIR:-$PROJECT_ROOT/output/internvl3_8b_qlora}}"

# sm_75 fp16 fix: eager attention NaNs in the Qwen2 tower (layer 27 overflow).
# Patches the local remote-code to run the language tower with SDPA (idempotent).
"$SCRIPT_DIR/patch_internvl_sdpa.sh" "$LOCAL_MODEL_DIR" || true

# Turing (sm_75, RTX 2080 Ti 22GB) safe defaults:
# - float16 (no native bf16 tensor cores on sm_75)
# - sdpa attention (flash_attn v2 requires sm_80+)
# - 4-bit NF4 QLoRA + frozen ViT + gradient checkpointing
swift sft \
    --model "$MODEL_ID" \
    --use_hf "$USE_HF" \
    --tuner_type lora \
    --quant_method bnb \
    --quant_bits 4 \
    --bnb_4bit_quant_type nf4 \
    --bnb_4bit_use_double_quant true \
    --bnb_4bit_compute_dtype float16 \
    --torch_dtype float16 \
    --attn_impl eager \
    --freeze_vit true \
    --target_modules all-linear \
    --lora_rank "${LORA_RANK:-16}" \
    --lora_alpha "${LORA_ALPHA:-32}" \
    --lora_dropout "${LORA_DROPOUT:-0.05}" \
    --dataset "$DATASET" \
    --num_train_epochs "${NUM_EPOCHS:-1}" \
    --per_device_train_batch_size "${BATCH_SIZE:-1}" \
    --gradient_accumulation_steps "${GRAD_ACCUM:-8}" \
    --learning_rate "${LR:-1e-4}" \
    --max_length "${MAX_LENGTH:-2048}" \
    --gradient_checkpointing true \
    --logging_steps "${LOGGING_STEPS:-5}" \
    --save_steps "${SAVE_STEPS:-100}" \
    --output_dir "$OUTPUT_DIR" \
    "${@:3}"
