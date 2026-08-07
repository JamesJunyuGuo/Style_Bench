#!/usr/bin/env bash
# Addendum B.2: CPU-only materialization of the complete MATH-500 test split.
#SBATCH -A cis250190
#SBATCH -p shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --job-name=stylebench-math500-data
#SBATCH --output=logs/prepare_math500_%j.out
#SBATCH --error=logs/prepare_math500_%j.err

set -euo pipefail

REPO_ROOT="/anvil/scratch/x-jguo7/agent_eval/stylebench"
CACHE_ROOT="/anvil/scratch/x-jguo7/cache/huggingface"

cd "$REPO_ROOT"
mkdir -p logs data/setting_scan_math500 "$CACHE_ROOT"

module purge
module load conda
conda activate "$CONDA_PATH""verl"
export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/verl"

python -u -m src.prepare_math500_eval \
    --output-dir data/setting_scan_math500 \
    --cache-dir "$CACHE_ROOT" \
    --revision main

test "$(wc -l < data/setting_scan_math500/test_math500_500.jsonl)" -eq 500
test -f data/setting_scan_math500/manifest.json
