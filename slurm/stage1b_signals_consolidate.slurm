#!/usr/bin/env bash
# Submit with --dependency=afterok:<stage1b-array-job-id>.
# This CPU-only validation writes one final JSONL and prunes the 48 resumable shard files.
#SBATCH -A cis250190
#SBATCH -p shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --job-name=stylebench-s1b-merge
#SBATCH --output=logs/stage1b_signals_merge_%j.out
#SBATCH --error=logs/stage1b_signals_merge_%j.err

set -euo pipefail

REPO_ROOT="/anvil/scratch/x-jguo7/agent_eval/stylebench"
cd "$REPO_ROOT"
mkdir -p logs

module load conda
conda activate "$CONDA_PATH""verl"

export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/verl"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-/anvil/scratch/x-jguo7/cache/huggingface/hub}"

python -u -m src.stage1b_signals \
    --input data/stage1_3000_seed20260801/retained_traces.jsonl \
    --output-dir data/stage1b_signals_qwen25_3b \
    --student-model-path checkpoints/pause_probe/base_mean_initialized \
    --phase consolidate \
    --num-shards 16 \
    --max-length 2048 \
    --prune-shards-after-consolidate
