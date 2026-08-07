#!/usr/bin/env bash
# Gate the corrected multi-seed probe on the LR-only diagnostic's emission result.
#SBATCH -A cis250190
#SBATCH -p shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --job-name=stylebench-pause-lr-gate
#SBATCH --output=logs/gate_pause_lr_diagnostic_%j.out
#SBATCH --error=logs/gate_pause_lr_diagnostic_%j.err

set -euo pipefail

REPO_ROOT="/anvil/scratch/x-jguo7/agent_eval/stylebench"
SUMMARY="${PAUSE_GATE_SUMMARY:-$REPO_ROOT/results/diagnostics/pause_probe_1p5b_math_lr2e5_wp1_seed20260802/summary.json}"
GATE_MODE="${PAUSE_GATE_MODE:-formal}"

cd "$REPO_ROOT"
mkdir -p logs
module purge
module load conda
conda activate "$CONDA_PATH""verl"
export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/verl"

test -f "$SUMMARY"
python -u -m src.check_pause_emission_gate --summary "$SUMMARY" --mode "$GATE_MODE"
