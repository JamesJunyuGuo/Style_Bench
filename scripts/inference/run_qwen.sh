mkdir -p results/qwen0.5b

CUDA_VISIBLE_DEVICES=0,1 python3 inference/qwen.py \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --dataset prompt_data/commonsenseqa.jsonl \
  --save results/qwen0.5b/commonsenseqa.jsonl \
  --tp 2 \
  --gpu-mem-util 0.90 \
  --max-model-len 8192 \
  --max-tokens 512 \
  --temperature 0.0 \
  --top-p 0.95 \
  --extract-boxed \
  --save-prompts



  CUDA_VISIBLE_DEVICES=0,1 python3 inference/qwen.py \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --dataset prompt_data/gsm8k.jsonl \
  --save results/qwen0.5b/gsm8k.jsonl \
  --tp 2 \
  --gpu-mem-util 0.90 \
  --max-model-len 8192 \
  --max-tokens 512 \
  --temperature 0.0 \
  --top-p 0.95 \
  --extract-boxed \
  --save-prompts

  CUDA_VISIBLE_DEVICES=0,1 python3 inference/qwen.py \
  --model Qwen/Qwen2.5-0.5B-Instruct\
  --dataset prompt_data/logiqa.jsonl \
  --save results/qwen0.5b/logiqa.jsonl \
  --tp 2 \
  --gpu-mem-util 0.90 \
  --max-model-len 8192 \
  --max-tokens 512 \
  --temperature 0.0 \
  --top-p 0.95 \
  --extract-boxed \
  --save-prompts

  CUDA_VISIBLE_DEVICES=0,1 python3 inference/qwen.py \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --dataset prompt_data/game24.jsonl \
  --save results/qwen0.5b/game24.jsonl \
  --tp 2 \
  --gpu-mem-util 0.90 \
  --max-model-len 8192 \
  --max-tokens 2048 \
  --temperature 0.0 \
  --top-p 0.95 \
  --extract-boxed \
  --save-prompts

  CUDA_VISIBLE_DEVICES=0,1 python3 inference/qwen.py \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --dataset prompt_data/aime.jsonl \
  --save results/qwen0.5b/aime.jsonl \
  --tp 2 \
  --gpu-mem-util 0.90 \
  --max-model-len 8192 \
  --max-tokens 2048 \
  --temperature 0.0 \
  --top-p 0.95 \
  --extract-boxed \
  --save-prompts



