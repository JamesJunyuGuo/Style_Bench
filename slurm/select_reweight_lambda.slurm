#!/usr/bin/env bash
# CPU-only reweight lambda selector.
#SBATCH -A cis250190
#SBATCH -p shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --job-name=stylebench-select-reweight-lambda
#SBATCH --output=logs/select_reweight_lambda_%j.out
#SBATCH --error=logs/select_reweight_lambda_%j.err
set -euo pipefail
readonly REPO_ROOT="/anvil/scratch/x-jguo7/agent_eval/stylebench"
cd "$REPO_ROOT"
mkdir -p logs results/phase_a_1p5b_math
module purge
module load conda
conda activate "$CONDA_PATH""verl"
export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/verl"
python -u -m src.select_reweight_lambda
test -f results/phase_a_1p5b_math/reweight_lambda_selection.json
