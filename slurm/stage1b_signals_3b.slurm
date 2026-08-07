#!/usr/bin/env bash
# Stage 1b local forward passes: Qwen2.5-3B signals plus Qwen2.5-14B reference NLL.
# AI portal / H100 only. This file is intentionally not submitted automatically.
#SBATCH -A cis250190-ai
#SBATCH -p ai
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=100G
#SBATCH --time=06:00:00
#SBATCH --array=0-15%8
#SBATCH --job-name=stylebench-s1b-3b
#SBATCH --output=logs/stage1b_signals_3b_%A_%a.out
#SBATCH --error=logs/stage1b_signals_3b_%A_%a.err

set -euo pipefail

REPO_ROOT="/anvil/scratch/x-jguo7/agent_eval/stylebench"
cd "$REPO_ROOT"
mkdir -p logs data/stage1b_signals_qwen25_3b

module purge
module load modtree/gpu
module load conda
conda activate "$CONDA_PATH""verl"

unset ROCR_VISIBLE_DEVICES
unset HIP_VISIBLE_DEVICES
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/verl"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-/anvil/scratch/x-jguo7/cache/huggingface/hub}"

python -u -m src.stage1b_signals \
    --input data/stage1_3000_seed20260801/retained_traces.jsonl \
    --output-dir data/stage1b_signals_qwen25_3b \
    --student-model-path checkpoints/pause_probe/base_mean_initialized \
    --phase all \
    --num-shards 16 \
    --shard-index "${SLURM_ARRAY_TASK_ID}" \
    --max-length 2048 \
    --projection-chunk-size 64
