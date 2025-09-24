CUDA_VISIBLE_DEVICES=0,1 python3 inference/gpt.py \
  --model openai/gpt-oss-20b \
  --dataset prompt_data/gsm8k.jsonl \
  --save results/gptoss20b/gsm8k.jsonl \
  --tp 2 \
  --gpu-mem-util 0.90 \
  --max-model-len 4096 \
  --max-tokens 512 \
  --temperature 0.0 \
  --top-p 0.95 \
  --extract-boxed \
  --save-prompts


