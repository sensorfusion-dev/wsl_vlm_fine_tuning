#!/usr/bin/env bash
# Idempotently patch InternVL3's remote modeling code for sm_75 (RTX 2080 Ti) safety:
# the inner Qwen2 language tower is switched to SDPA attention at model init, because
# fp16 eager attention overflows (NaN) at the known "magic" layer 27 on Turing GPUs.
# The remote wrapper (InternVLChatModel) rejects attn_implementation=sdpa globally,
# but the inner Qwen2ForCausalLM supports it fine.
#
# Usage: patch_internvl_sdpa.sh [model_dir]
# Safe to run repeatedly; no-op if the model dir is missing or already patched.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
MODEL_DIR="${1:-$PROJECT_ROOT/models/InternVL3-8B}"
TARGET="$MODEL_DIR/modeling_internvl_chat.py"

if [[ ! -f "$TARGET" ]]; then
    echo "[patch_sdpa] No local $TARGET (models not downloaded yet?) - skipping"
    exit 0
fi

if grep -q "PATCH: sm_75" "$TARGET"; then
    echo "[patch_sdpa] Already patched: $TARGET"
else
    python3 - "$TARGET" <<'PY'
import pathlib, sys
p = pathlib.Path(sys.argv[1])
s = p.read_text(encoding="utf-8")
anchor = """        self.system_message = self.conv_template.system_message
        self.post_init()"""
patched = """        self.system_message = self.conv_template.system_message
        # PATCH: sm_75 sdpa - Qwen2 tower layer-27 attention logits overflow eager
        # fp16 matmul on Turing; SDPA (fused, fp32 accumulation) works on the inner
        # Qwen2ForCausalLM even though the remote wrapper rejects it globally.
        try:
            if hasattr(self.language_model, "set_attn_implementation"):
                self.language_model.set_attn_implementation("sdpa")
        except Exception:
            pass
        self.post_init()"""
if anchor not in s:
    sys.exit("[patch_sdpa] ERROR: anchor not found in modeling_internvl_chat.py "
             "(upstream code changed? inspect manually)")
p.write_text(s.replace(anchor, patched, 1), encoding="utf-8")
print("[patch_sdpa] Patched:", p)
PY
fi

# Drop the HF trust_remote_code module cache for InternVL3 so transformers re-copies
# the patched file on next load (cache dirs are auto-regenerated).
CACHE_ROOT="$HOME/.cache/huggingface/modules/transformers_modules"
if [[ -d "$CACHE_ROOT" ]]; then
    find "$CACHE_ROOT" -maxdepth 1 -type d -iname '*internvl*' -exec rm -rf {} + 2>/dev/null || true
    echo "[patch_sdpa] Cleared InternVL trust_remote_code cache (will regenerate on next load)"
fi
