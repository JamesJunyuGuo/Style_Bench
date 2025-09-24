python3 inference/api.py \
  --provider deepseek \
  --model deepseek-chat \
  --dataset prompt_data/gsm8k.jsonl \
  --save results/deepseek/gsm8k.jsonl \
  --extract-boxed


python3 inference/api.py \
  --provider openai \
  --model gpt-4o \
  --dataset prompt_data/gsm8k.jsonl \
  --save results/openai/gpt4o_gsm8k.jsonl \
  --extract-boxed

python3 inference/api.py \
  --provider anthropic \
  --model claude-3-5-sonnet-20240620 \
  --dataset prompt_data/gsm8k.jsonl \
  --save results/claude/claude3.5sonnet_gsm8k.jsonl \
  --extract-boxed