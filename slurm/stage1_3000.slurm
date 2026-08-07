#!/usr/bin/env bash
#SBATCH -A cis250190
#SBATCH -p shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --array=0-9%4
#SBATCH --job-name=stylebench-s1-3000
#SBATCH --output=logs/stage1_3000_%A_%a.out
#SBATCH --error=logs/stage1_3000_%A_%a.err

set -euo pipefail

REPO_ROOT="/anvil/scratch/x-jguo7/agent_eval/stylebench"
cd "$REPO_ROOT"
mkdir -p logs data/stage1_3000_seed20260801

module load conda
conda activate "$CONDA_PATH""verl"

export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/verl"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

if [[ -z "${OPENROUTER_API_KEY:-}" ]]; then
    echo "OPENROUTER_API_KEY is not set" >&2
    exit 2
fi

python -u src/stage1_smoke.py \
    --limit 3000 \
    --seed 20260801 \
    --workers 2 \
    --max-answer-attempts 4 \
    --max-tokens 1024 \
    --teacher-model qwen/qwen-2.5-72b-instruct \
    --student-tokenizer Qwen/Qwen2.5-3B-Instruct \
    --output-dir data/stage1_3000_seed20260801 \
    --num-shards 10 \
    --shard-index "${SLURM_ARRAY_TASK_ID}"
