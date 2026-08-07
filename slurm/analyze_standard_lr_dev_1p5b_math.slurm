#!/usr/bin/env bash
# Validate/select the Addendum-D standard-family LR after both AI arrays pass.
#SBATCH -A cis250190
#SBATCH -p shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --job-name=stylebench-std-lr-dev-analysis
#SBATCH --output=logs/analyze_standard_lr_dev_1p5b_math_%j.out
#SBATCH --error=logs/analyze_standard_lr_dev_1p5b_math_%j.err

set -euo pipefail

readonly REPO_ROOT="/anvil/scratch/x-jguo7/agent_eval/stylebench"
cd "$REPO_ROOT"
mkdir -p logs results/phase_a_1p5b_math

module purge
module load conda
conda activate "$CONDA_PATH""verl"
export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/verl"

python -u -m src.analyze_standard_lr_dev_1p5b_math

test -f results/phase_a_1p5b_math/standard_lr_dev_selection.json
test -f results/phase_a_1p5b_math/standard_lr_dev_selection.md
