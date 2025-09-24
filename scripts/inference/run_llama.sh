CUDA_VISIBLE_DEVICES=4,5,6,7 python3 inference/llama.py \
  --model meta-llama/Meta-Llama-3-70B-Instruct \
  --dataset prompt_data/gsm8k.jsonl \
  --save results/llama70b/gsm8k.jsonl \
  --tp 4 \
  --gpu-mem-util 0.90 \
  --max-model-len 8192 \
  --max-tokens 512 \
  --temperature 0.0 \
  --top-p 0.95 \
  --extract-boxed \
  --save-prompts



