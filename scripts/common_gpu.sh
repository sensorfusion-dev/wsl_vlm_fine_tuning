# Portable environment & GPU auto-detection for 22GB RTX 2080 Ti (internal or eGPU)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

# Load optional .env overrides (e.g., HF_HOME, MODELSCOPE_CACHE, USE_HF, OFFLINE, HF_TOKEN)
if [[ -f "$PROJECT_ROOT/.env" ]]; then
    set -a
    # shellcheck disable=SC1091
    source "$PROJECT_ROOT/.env"
    set +a
fi

# Activate the self-contained WSL venv if not already active
if [[ -z "${VIRTUAL_ENV:-}" && -f "/opt/venv/bin/activate" ]]; then
    # shellcheck disable=SC1091
    source "/opt/venv/bin/activate"
fi

# Auto-select the 22GB RTX 2080 Ti (helpful on eGPU laptops that also have an internal dGPU)
if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    if command -v nvidia-smi >/dev/null 2>&1; then
        SELECTED_IDX="$(
            nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader,nounits 2>/dev/null \
            | awk -F',' '
                {
                    gsub(/^[ \t]+|[ \t]+$/, "", $1);
                    gsub(/^[ \t]+|[ \t]+$/, "", $2);
                    gsub(/^[ \t]+|[ \t]+$/, "", $3);
                    if ($2 ~ /2080 Ti/ || ($3 + 0) >= 20000) {
                        print $1;
                        exit;
                    }
                }'
        )"
        if [[ -n "$SELECTED_IDX" ]]; then
            export CUDA_VISIBLE_DEVICES="$SELECTED_IDX"
        else
            export CUDA_VISIBLE_DEVICES="0"
        fi
    else
        export CUDA_VISIBLE_DEVICES="0"
    fi
fi

# Default cache locations inside the portable Linux rootfs unless overridden in .env
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export MODELSCOPE_CACHE="${MODELSCOPE_CACHE:-$HOME/.cache/modelscope}"
export USE_HF="${USE_HF:-true}"

# Enable strict offline mode when OFFLINE=true (or 1)
if [[ "${OFFLINE:-false}" == "true" || "${OFFLINE:-0}" == "1" ]]; then
    export HF_HUB_OFFLINE=1
    export TRANSFORMERS_OFFLINE=1
fi

echo "[common_gpu] CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES | USE_HF=$USE_HF | OFFLINE=${OFFLINE:-false}"
