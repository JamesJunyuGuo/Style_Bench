python3 dataset/config_dataset.py --in input_data/gsm8k_test.jsonl --out prompt_data_new/gsm8k_prompts.jsonl & \
python3 dataset/config_dataset.py --in input_data/logiqa.jsonl --out prompt_data_new/logiqa_prompts.jsonl & \
python3 dataset/config_dataset.py --in input_data/humaneval.jsonl --out prompt_data_new/humaneval_prompts.jsonl & \
python3 dataset/config_dataset.py --in input_data/mbpp.jsonl --out prompt_data_new/mbpp_prompts.jsonl & \
python3 dataset/config_dataset.py --in input_data/commonsenseqa.jsonl --out prompt_data_new/commonsenseqa_prompts.jsonl & \
python3 dataset/config_dataset.py --in input_data/aime.jsonl --out prompt_data_new/aime_prompts.jsonl & \
wait


python3 dataset/config_game24.py \
  --in ./dataset/game24.csv \
  --out ./prompt_data_new/game24_prompts.jsonl \
  --styles CoT,ToT,AoT,CoD,SoT