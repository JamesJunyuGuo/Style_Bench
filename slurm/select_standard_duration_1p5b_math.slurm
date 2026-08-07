#!/usr/bin/env bash
# Fail-closed CPU selector after all three standard duration cells succeed.
#SBATCH -A cis250190
#SBATCH -p shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --job-name=stylebench-select-std-duration
#SBATCH --output=logs/select_standard_duration_1p5b_math_%j.out
#SBATCH --error=logs/select_standard_duration_1p5b_math_%j.err

set -euo pipefail
readonly REPO_ROOT="/anvil/scratch/x-jguo7/agent_eval/stylebench"
cd "$REPO_ROOT"
mkdir -p logs results/phase_a_1p5b_math
module purge
module load conda
conda activate "$CONDA_PATH""verl"
export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/verl"
/anvil/projects/x-cis250190/software/envs/verl/bin/python -u \
    -m src.select_standard_duration_1p5b_math
test -f results/phase_a_1p5b_math/selected_standard_duration.json
