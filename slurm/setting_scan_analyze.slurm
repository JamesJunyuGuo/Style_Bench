#!/usr/bin/env bash
# CPU-only Addendum-A six-criterion analysis after every base/standard result exists.
#SBATCH -A cis250190
#SBATCH -p shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --job-name=stylebench-set-analyze
#SBATCH --output=logs/setting_scan_analyze_%j.out
#SBATCH --error=logs/setting_scan_analyze_%j.err

set -euo pipefail

REPO_ROOT="/anvil/scratch/x-jguo7/agent_eval/stylebench"
cd "$REPO_ROOT"
mkdir -p logs results
module load conda
conda activate "$CONDA_PATH""verl"
export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/verl"

python -u -m src.analyze_setting_scan \
    --repo "$REPO_ROOT" \
    --output-json results/setting_scan_addendum_a.json \
    --output-report results/setting_scan_addendum_a_report.md

test -f results/setting_scan_addendum_a.json
test -f results/setting_scan_addendum_a_report.md
