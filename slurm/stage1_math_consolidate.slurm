#!/usr/bin/env bash
# Validate all MATH shards, consolidate answers, then remove validated shard files.
#SBATCH -A cis250190
#SBATCH -p shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --job-name=stylebench-s1-math-compact
#SBATCH --output=logs/stage1_math_compact_%j.out
#SBATCH --error=logs/stage1_math_compact_%j.err

set -euo pipefail

REPO_ROOT="/anvil/scratch/x-jguo7/agent_eval/stylebench"
cd "$REPO_ROOT"
mkdir -p logs

module load conda
conda activate "$CONDA_PATH""verl"
export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/verl"

python -u -m src.compact_stage1_math \
    --output-dir data/stage1_math_full \
    --expected-shards 25 \
    --remove-intermediates

test -f data/stage1_math_full/raw_attempts.jsonl
test -f data/stage1_math_full/retained_traces.jsonl
test -f data/stage1_math_full/failed_problems.jsonl
test -f data/stage1_math_full/summary.json
test ! -e data/stage1_math_full/shards
test ! -e data/stage1_math_full/cache
