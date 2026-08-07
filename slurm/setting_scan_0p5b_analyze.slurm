#!/usr/bin/env bash
# Addendum B.3 CPU analysis and inode-safe consolidation.
#SBATCH -A cis250190
#SBATCH -p shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --job-name=stylebench-set-05b-gate
#SBATCH --output=logs/setting_scan_0p5b_gate_%j.out
#SBATCH --error=logs/setting_scan_0p5b_gate_%j.err

set -euo pipefail

REPO_ROOT="/anvil/scratch/x-jguo7/agent_eval/stylebench"
RESULT_ROOT="$REPO_ROOT/results/setting_scan_0p5b"

cd "$REPO_ROOT"
mkdir -p logs "$RESULT_ROOT"
module purge
module load conda
conda activate "$CONDA_PATH""verl"
export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/verl"

python -u -m src.analyze_0p5b_extension \
    --repo "$REPO_ROOT" \
    --result-root "$RESULT_ROOT" \
    --output-json "$REPO_ROOT/results/setting_scan_0p5b_extension.json" \
    --output-report "$REPO_ROOT/results/setting_scan_0p5b_extension_report.md" \
    --all-generations "$RESULT_ROOT/all_generations.jsonl" \
    --prune-run-generations

