#!/usr/bin/env bash
# Validate and compact the corrected LR=2e-5, true-3-seed probe outputs.
#SBATCH -A cis250190
#SBATCH -p shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --job-name=stylebench-probe-seedfix-merge
#SBATCH --output=logs/pause_probe_seedfix_merge_%j.out
#SBATCH --error=logs/pause_probe_seedfix_merge_%j.err

set -euo pipefail

REPO_ROOT="/anvil/scratch/x-jguo7/agent_eval/stylebench"
RESULTS_DIR="$REPO_ROOT/results/pause_probe_1p5b_math_seedfix_lr2e5"

cd "$REPO_ROOT"
mkdir -p logs "$RESULTS_DIR"
module purge
module load conda
conda activate "$CONDA_PATH""verl"
export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/verl"

python -u -m src.aggregate_pause_probe_multiseed \
    --results-dir "$RESULTS_DIR" \
    --manifest data/pause_probe_1p5b_math/manifest.json \
    --prune-run-results

test "$(wc -l < "$RESULTS_DIR/all_generations.jsonl")" -eq 960
test -f "$RESULTS_DIR/summary.json"
