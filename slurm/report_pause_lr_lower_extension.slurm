#!/usr/bin/env bash
# CPU-only reporting of all four pause LR candidates; does not release B sweep.
#SBATCH -A cis250190
#SBATCH -p shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --job-name=stylebench-report-pause-lr
#SBATCH --output=logs/report_pause_lr_lower_extension_%j.out
#SBATCH --error=logs/report_pause_lr_lower_extension_%j.err

set -euo pipefail
readonly REPO_ROOT="/anvil/scratch/x-jguo7/agent_eval/stylebench"
cd "$REPO_ROOT"
mkdir -p logs results/phase_a_1p5b_math
module purge
module load conda
conda activate "$CONDA_PATH""verl"
export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/verl"
export MPLCONFIGDIR="/tmp/stylebench_mpl_${SLURM_JOB_ID}"
mkdir -p "$MPLCONFIGDIR"
python -u -m src.report_pause_lr_lower_extension
test -f results/phase_a_1p5b_math/pause_lr_lower_extension.json
test -f results/phase_a_1p5b_math/pause_lr_lower_extension.md
test -f results/phase_a_1p5b_math/pause_lr_lower_training_curves.png
