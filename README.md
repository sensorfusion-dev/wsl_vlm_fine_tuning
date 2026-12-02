# VLM QLoRA Fine-Tuning Pipeline (ModelScope SWIFT + Portable WSL2)

Portable WSL2 fine-tuning environment for **Qwen3-VL-8B-Instruct** and **InternVL3-8B** using **ModelScope SWIFT (`ms-swift`)** and 4-bit **QLoRA**, tuned for a **22 GB RTX 2080 Ti** (Turing `sm_75`, internal or eGPU).

## Hardware & Turing (`sm_75`) Defaults

- **4-bit NF4 QLoRA** (`bitsandbytes` double-quantization) + `--freeze_vit true` + `--gradient_checkpointing true`
- **FP16 (`--torch_dtype float16`)**: Turing `sm_75` does not have native hardware `bfloat16` Tensor Cores.
- **SDPA (`--attn_impl sdpa`)**: FlashAttention-2 requires Ampere (`sm_80+`).
- **Auto GPU Selection**: `scripts/common_gpu.sh` automatically selects the 22 GB RTX 2080 Ti (useful if your eGPU laptop also has an internal dGPU).
- **InternVL3 SDPA patch**: `scripts/train_internvl3_8b.sh` auto-runs `scripts/patch_internvl_sdpa.sh`, which patches the local remote-code so the inner Qwen2 language tower uses SDPA (fp16 `eager` attention NaNs at the Qwen2 "magic" layer 27 on Turing; the `InternVLChatModel` wrapper itself rejects SDPA, but the inner model supports it). Re-run the script any time after `download_models.sh`.

## Quick Start (Inside WSL2 `vlm-finetune`)

```bash
# Activate environment (also auto-activated by the wrapper scripts)
source /opt/venv/bin/activate

# Optional: configure Hugging Face vs ModelScope or cache paths
cp .env.example .env
```

### Fine-tune Qwen3-VL-8B-Instruct

```bash
./scripts/train_qwen3_vl_8b.sh data/your_dataset.jsonl output/qwen3_vl_8b_qlora
```

### Fine-tune InternVL3-8B

```bash
./scripts/train_internvl3_8b.sh data/your_dataset.jsonl output/internvl3_8b_qlora
```

### Inference & LoRA Merge

```bash
./scripts/infer.sh output/qwen3_vl_8b_qlora/vx-xxxxxxxx-xxxxxx/checkpoint-xxx
./scripts/merge_lora.sh output/qwen3_vl_8b_qlora/vx-xxxxxxxx-xxxxxx/checkpoint-xxx
```

## Moving This WSL2 Instance to Another Machine (eGPU)

1. **Export from this machine** (PowerShell):
   ```powershell
   .\scripts\export_wsl.ps1
   ```
   This creates `D:\wsl\vlm-finetune-export.vhdx`.
2. **Prepare the second Windows machine:**
   - Ensure Windows 11 + WSL2 (`wsl --update`) and a current NVIDIA Windows WDDM driver are installed.
   - **Plug in and authorize the RTX 2080 Ti eGPU *before* starting WSL2.** (If WSL2 was already running, run `wsl --shutdown` first.)
3. **Import on the second machine** (PowerShell):
   ```powershell
   .\scripts\import_wsl.ps1 -ApplyWslConfig
   ```
   Then verify GPU passthrough:
   ```powershell
   wsl -d vlm-finetune -- nvidia-smi
   ```
