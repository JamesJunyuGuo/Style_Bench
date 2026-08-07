#!/usr/bin/env bash
# Validate and compact the 15 pause-emission probe runs after the GPU array.
#SBATCH -A cis250190
#SBATCH -p shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --job-name=stylebench-pause-ms-merge
#SBATCH --output=logs/pause_probe_ms_merge_%j.out
#SBATCH --error=logs/pause_probe_ms_merge_%j.err

set -euo pipefail

REPO_ROOT="/anvil/scratch/x-jguo7/agent_eval/stylebench"
cd "$REPO_ROOT"
mkdir -p logs results/pause_probe_multiseed

module purge
module load conda
conda activate "$CONDA_PATH""verl"
export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/verl"

python -u -m src.aggregate_pause_probe_multiseed \
    --results-dir results/pause_probe_multiseed \
    --manifest data/pause_probe/manifest.json \
    --prune-run-results
