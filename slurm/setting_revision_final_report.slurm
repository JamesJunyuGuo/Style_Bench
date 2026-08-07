#!/usr/bin/env bash
# Addendum B final CPU-only consolidated decision report. Never starts Phase A.
#SBATCH -A cis250190
#SBATCH -p shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --job-name=stylebench-set-final
#SBATCH --output=logs/setting_revision_final_%j.out
#SBATCH --error=logs/setting_revision_final_%j.err

set -euo pipefail

REPO_ROOT="/anvil/scratch/x-jguo7/agent_eval/stylebench"
cd "$REPO_ROOT"
mkdir -p logs results
module purge
module load conda
conda activate "$CONDA_PATH""verl"
export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/verl"

python -u -m src.build_setting_revision_report \
    --repo "$REPO_ROOT" \
    --output-json "$REPO_ROOT/results/setting_qualification_addendum_b.json" \
    --output-report "$REPO_ROOT/results/setting_qualification_addendum_b_report.md"

test -f results/setting_qualification_addendum_b.json
test -f results/setting_qualification_addendum_b_report.md
