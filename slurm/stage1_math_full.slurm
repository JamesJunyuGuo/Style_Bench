#!/usr/bin/env bash
# Full MATH train, all levels. CPU/OpenRouter only; 25 shards, throttled to
# 8 concurrent array tasks x 4 workers = 32 max calls.
#SBATCH -A cis250190
#SBATCH -p shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --array=0-24%8
#SBATCH --job-name=stylebench-s1-math
#SBATCH --output=logs/stage1_math_%A_%a.out
#SBATCH --error=logs/stage1_math_%A_%a.err

set -euo pipefail

REPO_ROOT="/anvil/scratch/x-jguo7/agent_eval/stylebench"
MATH_SNAPSHOT="/anvil/scratch/x-jguo7/cache/huggingface/hub/datasets--DigitalLearningGmbH--MATH-lighteval/snapshots/0530c78699ea5e8eb5530600900e1f328b48acad"
TRAIN_PARQUET="$MATH_SNAPSHOT/data/train-00000-of-00001.parquet"
OUTPUT_DIR="$REPO_ROOT/data/stage1_math_full"

cd "$REPO_ROOT"
mkdir -p logs "$OUTPUT_DIR"

module load conda
conda activate "$CONDA_PATH""verl"
export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/verl"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

test -f "$TRAIN_PARQUET"
if [[ -z "${OPENROUTER_API_KEY:-}" ]]; then
    echo "OPENROUTER_API_KEY is not set" >&2
    exit 2
fi

python -u -m src.stage1_math \
    --train-parquet "$TRAIN_PARQUET" \
    --output-dir "$OUTPUT_DIR" \
    --workers 4 \
    --max-answer-attempts 4 \
    --max-tokens 1024 \
    --teacher-model qwen/qwen-2.5-72b-instruct \
    --student-tokenizer Qwen/Qwen2.5-3B-Instruct \
    --num-shards 25 \
    --shard-index "$SLURM_ARRAY_TASK_ID"
