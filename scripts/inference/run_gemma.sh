#!/usr/bin/env bash
set -euo pipefail

# === GPUs to use (edit if needed) ===
export CUDA_VISIBLE_DEVICES=2

# === Choose Gemma model (instruction-tuned recommended) ===
MODEL="google/gemma-3-270m"
# Alternative (base): MODEL="google/gemma-2-2b"

# If you see a ValidationError about max_model_len, reduce MAX_LEN (e.g., to 4096)
MAX_LEN=4096

mkdir -p results/gemma270m

#CommonsenseQA
python3 inference/gemma.py \
  --model $MODEL \
  --dataset prompt_data/commonsenseqa.jsonl \
  --save results/gemma270m/commonsenseqa.jsonl \
  --tp 1 \
  --gpu-mem-util 0.90 \
  --max-model-len $MAX_LEN \
  --max-tokens 512 \
  --temperature 0.0 \
  --top-p 0.95 \
  --extract-boxed \
  --save-prompts

