#!/usr/bin/env bash
# CPU-only shared-k and lambda selection after all dev sweep tasks succeed.
#SBATCH -A cis250190
#SBATCH -p shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --job-name=stylebench-a-select
#SBATCH --output=logs/phase_a_select_%j.out
#SBATCH --error=logs/phase_a_select_%j.err

set -euo pipefail

REPO_ROOT="/anvil/scratch/x-jguo7/agent_eval/stylebench"
cd "$REPO_ROOT"
mkdir -p logs results/phase_a

module load conda
conda activate "$CONDA_PATH""verl"
export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/verl"

python -u -m src.select_phase_a_hparams \
    --root results/phase_a/dev_sweeps \
    --output results/phase_a/selected_hparams.json
