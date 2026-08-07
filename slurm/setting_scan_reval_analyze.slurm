#!/usr/bin/env bash
# Addendum B.1 CPU-only strict gate and inode-safe consolidation.
#SBATCH -A cis250190
#SBATCH -p shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --job-name=stylebench-reval-gate
#SBATCH --output=logs/setting_scan_reval_gate_%j.out
#SBATCH --error=logs/setting_scan_reval_gate_%j.err

set -euo pipefail

REPO_ROOT="/anvil/scratch/x-jguo7/agent_eval/stylebench"
source "$REPO_ROOT/configs/eval_common.sh"
RESULT_ROOT="$REPO_ROOT/results/setting_scan_reval_mt${MAX_NEW_TOKENS}"
REPORT_ROOT="$REPO_ROOT/results"

cd "$REPO_ROOT"
mkdir -p logs "$RESULT_ROOT"

module purge
module load conda
conda activate "$CONDA_PATH""verl"
export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/verl"

python -u -m src.analyze_eval_truncation \
    --result-root "$RESULT_ROOT" \
    --output-json "$REPORT_ROOT/setting_scan_reval_mt${MAX_NEW_TOKENS}_truncation.json" \
    --output-markdown "$REPORT_ROOT/setting_scan_reval_mt${MAX_NEW_TOKENS}_truncation.md" \
    --all-generations "$RESULT_ROOT/all_generations.jsonl" \
    --expected-rows-per-run 1200 \
    --prune-run-generations

