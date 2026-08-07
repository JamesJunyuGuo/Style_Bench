#!/usr/bin/env bash
# Addendum C: validate, consolidate, and prune 1.5B/MATH signal shards.
#SBATCH -A cis250190
#SBATCH -p shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:30:00
#SBATCH --job-name=stylebench-s1b-1p5b-math-merge
#SBATCH --output=logs/stage1b_signals_1p5b_math_merge_%j.out
#SBATCH --error=logs/stage1b_signals_1p5b_math_merge_%j.err

set -euo pipefail

REPO_ROOT="/anvil/scratch/x-jguo7/agent_eval/stylebench"
cd "$REPO_ROOT"
mkdir -p logs

module purge
module load conda
conda activate "$CONDA_PATH""verl"
export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/verl"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-/anvil/scratch/x-jguo7/cache/huggingface/hub}"

python -u -m src.stage1b_signals \
    --input data/stage1_math_full/retained_traces.jsonl \
    --output-dir data/stage1b_signals_qwen25_1p5b_math \
    --student-model-path checkpoints/setting_scan/base_1p5b_mean_initialized \
    --phase consolidate \
    --num-shards 24 \
    --max-length 4096 \
    --consolidated-filename signals_qwen25_1p5b_math.jsonl \
    --student-label 1p5b \
    --prune-shards-after-consolidate

test "$(wc -l < data/stage1b_signals_qwen25_1p5b_math/signals_qwen25_1p5b_math.jsonl)" -eq 6434
test -f data/stage1b_signals_qwen25_1p5b_math/summary.json
