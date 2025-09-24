#!/usr/bin/env bash
set -euo pipefail

# Use GPUs 2 and 3
export CUDA_VISIBLE_DEVICES=2,3

# Choose Phi model here
MODEL="microsoft/Phi-3-mini-4k-instruct"
# Alternatives:
# MODEL="microsoft/Phi-3.5-mini-instruct"
# MODEL="microsoft/Phi-4-mini-instruct"

mkdir -p results/phi

# CommonsenseQA
# python3 inference/phi.py \
#   --model $MODEL \
#   --dataset prompt_data/commonsenseqa.jsonl \
#   --save results/phi/commonsenseqa.jsonl \
#   --tp 2 \
#   --gpu-mem-util 0.90 \
#   --max-model-len 4096 \
#   --max-tokens 512 \
#   --temperature 0.0 \
#   --top-p 0.95 \
#   --extract-boxed \
#   --save-prompts

# # GSM8K
# python3 inference/phi.py \
#   --model $MODEL \
#   --dataset prompt_data/gsm8k.jsonl \
#   --save results/phi/gsm8k.jsonl \
#   --tp 2 \
#   --gpu-mem-util 0.90 \
#   --max-model-len 4096 \
#   --max-tokens 512 \
#   --temperature 0.0 \
#   --top-p 0.95 \
#   --extract-boxed \
#   --save-prompts

# # LogiQA
# python3 inference/phi.py \
#   --model $MODEL \
#   --dataset prompt_data/logiqa.jsonl \
#   --save results/phi/logiqa.jsonl \
#   --tp 2 \
#   --gpu-mem-util 0.90 \
#   --max-model-len 4096 \
#   --max-tokens 512 \
#   --temperature 0.0 \
#   --top-p 0.95 \
#   --extract-boxed \
#   --save-prompts

# Game24 (needs longer generations)
python3 inference/phi.py \
  --model $MODEL \
  --dataset prompt_data/game24.jsonl \
  --save results/phi/game24.jsonl \
  --tp 2 \
  --gpu-mem-util 0.90 \
  --max-model-len 4096 \
  --max-tokens 2048 \
  --temperature 0.0 \
  --top-p 0.95 \
  --extract-boxed \
  --save-prompts

# AIME (needs longer generations)
python3 inference/phi.py \
  --model $MODEL \
  --dataset prompt_data/aime.jsonl \
  --save results/phi/aime.jsonl \
  --tp 2 \
  --gpu-mem-util 0.90 \
  --max-model-len 4096 \
  --max-tokens 2048 \
  --temperature 0.0 \
  --top-p 0.95 \
  --extract-boxed \
  --save-prompts
