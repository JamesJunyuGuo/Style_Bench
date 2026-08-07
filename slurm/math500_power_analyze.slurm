#!/usr/bin/env bash
# Addendum B.2: CPU-only powered-cell analysis and single-file consolidation.
#SBATCH -A cis250190
#SBATCH -p shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --job-name=stylebench-m500-gate
#SBATCH --output=logs/math500_power_gate_%j.out
#SBATCH --error=logs/math500_power_gate_%j.err

set -euo pipefail

REPO_ROOT="/anvil/scratch/x-jguo7/agent_eval/stylebench"
RESULT_ROOT="$REPO_ROOT/results/setting_scan_math500_power"

cd "$REPO_ROOT"
mkdir -p logs "$RESULT_ROOT"

module purge
module load conda
conda activate "$CONDA_PATH""verl"
export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/verl"

python -u -m src.analyze_math500_power \
    --repo "$REPO_ROOT" \
    --result-root "$RESULT_ROOT" \
    --output-json "$REPO_ROOT/results/math500_power_1p5b.json" \
    --output-report "$REPO_ROOT/results/math500_power_1p5b_report.md" \
    --all-generations "$RESULT_ROOT/all_generations.jsonl" \
    --prune-run-generations

