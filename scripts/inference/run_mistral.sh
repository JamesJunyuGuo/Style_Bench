CUDA_VISIBLE_DEVICES=2,3 python3 inference/mistral.py \
  --model mistralai/Mistral-7B-Instruct-v0.3 \
  --dataset prompt_data/gsm8k.jsonl \
  --save results/mistral7b/gsm8k.jsonl \
  --tp 1 \
  --gpu-mem-util 0.90 \
  --max-model-len 4096 \
  --max-tokens 512 \
  --temperature 0.0 \
  --top-p 0.95 \
  --extract-boxed \
  --save-prompts




