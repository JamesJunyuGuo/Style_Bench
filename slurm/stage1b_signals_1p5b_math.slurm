#!/usr/bin/env bash
# Addendum C: recompute 1.5B/MATH signals with local 14B-Instruct reference.
#SBATCH -A cis250190-ai
#SBATCH -p ai
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=100G
#SBATCH --time=00:15:00
#SBATCH --array=0-23%12
#SBATCH --job-name=stylebench-s1b-1p5b-math
#SBATCH --output=logs/stage1b_signals_1p5b_math_%A_%a.out
#SBATCH --error=logs/stage1b_signals_1p5b_math_%A_%a.err

set -euo pipefail

REPO_ROOT="/anvil/scratch/x-jguo7/agent_eval/stylebench"
cd "$REPO_ROOT"
mkdir -p logs data/stage1b_signals_qwen25_1p5b_math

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
    --input data/stage1_math_full/retained_traces.jsonl \
    --output-dir data/stage1b_signals_qwen25_1p5b_math \
    --student-model-path checkpoints/setting_scan/base_1p5b_mean_initialized \
    --phase all \
    --num-shards 24 \
    --shard-index "${SLURM_ARRAY_TASK_ID}" \
    --max-length 4096 \
    --projection-chunk-size 64 \
    --consolidated-filename signals_qwen25_1p5b_math.jsonl \
    --student-label 1p5b
