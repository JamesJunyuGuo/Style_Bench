#!/usr/bin/env bash
# Addendum C: derive C/LR compensation and rerun weighted-SFT sanity checks.
#SBATCH -A cis250190
#SBATCH -p shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --job-name=stylebench-calibrate-1p5b-math
#SBATCH --output=logs/calibrate_phase_a_1p5b_math_%j.out
#SBATCH --error=logs/calibrate_phase_a_1p5b_math_%j.err

set -euo pipefail

REPO_ROOT="/anvil/scratch/x-jguo7/agent_eval/stylebench"
cd "$REPO_ROOT"
mkdir -p logs results/phase_a_1p5b_math

module purge
module load conda
conda activate "$CONDA_PATH""verl"
export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/verl"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

python -u -m src.run_phase_a_math_calibration \
    --repo "$REPO_ROOT" \
    --probe-summary results/pause_probe_1p5b_math/summary.json \
    --length-audit results/phase_a_1p5b_math/length_and_dev.json \
    --probe-config configs/pause_probe_1p5b_math.yaml \
    --model checkpoints/setting_scan/base_1p5b_mean_initialized \
    --output-json results/phase_a_1p5b_math/calibration.json \
    --output-report results/phase_a_1p5b_math/calibration.md

test -f results/phase_a_1p5b_math/calibration.json
test -f results/phase_a_1p5b_math/calibration.md
