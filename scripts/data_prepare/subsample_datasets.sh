for name in aime, logiqa, commonsenseqa, gsm8k, game24; do
  python3 dataset/subsample.py \
    --in prompt_data_final/${name}_prompts.jsonl \
    --out prompt_data/${name}.jsonl \
    --n 500
done

