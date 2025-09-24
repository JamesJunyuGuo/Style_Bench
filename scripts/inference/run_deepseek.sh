#!/usr/bin/env bash
set -euo pipefail

# Use GPUs 4 and 5
export CUDA_VISIBLE_DEVICES=4,5

# Pick your DeepSeek model here
MODEL="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
# Alternatives:
# MODEL="deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
# MODEL="deepseek-ai/DeepSeek-R1-Mini"   # if available on Hugging Face

mkdir -p results/deepseek

CommonsenseQA
python3 inference/deepseek.py \
  --model $MODEL \
  --dataset prompt_data/commonsenseqa.jsonl \
  --save results/deepseek/commonsenseqa.jsonl \
  --tp 2 \
  --gpu-mem-util 0.90 \
  --max-model-len 8192 \
  --max-tokens 512 \
  --temperature 0.0 \
  --top-p 0.95 \
  --extract-boxed \
  --save-prompts

# GSM8K
python3 inference/deepseek.py \
  --model $MODEL \
  --dataset prompt_data/gsm8k.jsonl \
  --save results/deepseek/gsm8k.jsonl \
  --tp 2 \
  --gpu-mem-util 0.90 \
  --max-model-len 8192 \
  --max-tokens 512 \
  --temperature 0.0 \
  --top-p 0.95 \
  --extract-boxed \
  --save-prompts

# LogiQA
python3 inference/deepseek.py \
  --model $MODEL \
  --dataset prompt_data/logiqa.jsonl \
  --save results/deepseek/logiqa.jsonl \
  --tp 2 \
  --gpu-mem-util 0.90 \
  --max-model-len 8192 \
  --max-tokens 512 \
  --temperature 0.0 \
  --top-p 0.95 \
  --extract-boxed \
  --save-prompts

Game24 (longer max tokens)
python3 inference/deepseek.py \
  --model $MODEL \
  --dataset prompt_data/game24.jsonl \
  --save results/deepseek/game24.jsonl \
  --tp 2 \
  --gpu-mem-util 0.90 \
  --max-model-len 8192 \
  --max-tokens 2048 \
  --temperature 0.0 \
  --top-p 0.95 \
  --extract-boxed \
  --save-prompts

# AIME (longer max tokens)
python3 inference/deepseek.py \
  --model $MODEL \
  --dataset prompt_data/aime.jsonl \
  --save results/deepseek/aime.jsonl \
  --tp 2 \
  --gpu-mem-util 0.90 \
  --max-model-len 8192 \
  --max-tokens 2048 \
  --temperature 0.0 \
  --top-p 0.95 \
  --extract-boxed \
  --save-prompts
