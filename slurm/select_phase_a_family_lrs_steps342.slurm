#!/usr/bin/env bash
# CPU-only fail-closed consolidation of standard and pause family LR grids.
#SBATCH -A cis250190
#SBATCH -p shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --job-name=stylebench-select-family-lr
#SBATCH --output=logs/select_phase_a_family_lrs_steps342_%j.out
#SBATCH --error=logs/select_phase_a_family_lrs_steps342_%j.err

set -euo pipefail

readonly REPO_ROOT="/anvil/scratch/x-jguo7/agent_eval/stylebench"
cd "$REPO_ROOT"
mkdir -p logs results/phase_a_1p5b_math
module purge
module load conda
conda activate "$CONDA_PATH""verl"
export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/verl"

python -u -m src.select_phase_a_family_lrs
test -f results/phase_a_1p5b_math/family_lr_selection_steps342.json
test -f results/phase_a_1p5b_math/family_lr_selection_steps342.md
