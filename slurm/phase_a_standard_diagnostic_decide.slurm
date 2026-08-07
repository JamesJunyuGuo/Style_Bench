#!/usr/bin/env bash
# CPU-only diagnostic decision after all base/standard dev tasks succeed.
#SBATCH -A cis250190
#SBATCH -p shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --job-name=stylebench-a-stddecide
#SBATCH --output=logs/phase_a_stddecide_%j.out
#SBATCH --error=logs/phase_a_stddecide_%j.err

set -euo pipefail

REPO_ROOT="/anvil/scratch/x-jguo7/agent_eval/stylebench"
cd "$REPO_ROOT"
mkdir -p logs results/phase_a

module load conda
conda activate "$CONDA_PATH""verl"
export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/verl"

python -u -m src.analyze_standard_diagnostic \
    --root results/phase_a/standard_diagnostic \
    --output results/phase_a/standard_diagnostic_decision.json
