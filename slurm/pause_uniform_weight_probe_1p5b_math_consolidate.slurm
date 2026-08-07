#!/usr/bin/env bash
# Addendum C: validate and compact all 1.5B/MATH pause-probe results.
#SBATCH -A cis250190
#SBATCH -p shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --job-name=stylebench-probe-1p5b-math-merge
#SBATCH --output=logs/pause_probe_1p5b_math_merge_%j.out
#SBATCH --error=logs/pause_probe_1p5b_math_merge_%j.err

set -euo pipefail

REPO_ROOT="/anvil/scratch/x-jguo7/agent_eval/stylebench"
cd "$REPO_ROOT"
mkdir -p logs results/pause_probe_1p5b_math

module purge
module load conda
conda activate "$CONDA_PATH""verl"
export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/verl"

python -u -m src.aggregate_pause_probe_multiseed \
    --results-dir results/pause_probe_1p5b_math \
    --manifest data/pause_probe_1p5b_math/manifest.json \
    --prune-run-results

test "$(wc -l < results/pause_probe_1p5b_math/all_generations.jsonl)" -eq 960
test -f results/pause_probe_1p5b_math/summary.json
