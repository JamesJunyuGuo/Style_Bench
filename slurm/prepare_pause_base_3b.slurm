#!/usr/bin/env bash
# Prepare the one shared mean-initialized <pause> base used by every 3B arm and Stage 1b.
#SBATCH -A cis250190-ai
#SBATCH -p ai
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=80G
#SBATCH --time=00:30:00
#SBATCH --job-name=stylebench-pause-base
#SBATCH --output=logs/prepare_pause_base_3b_%j.out
#SBATCH --error=logs/prepare_pause_base_3b_%j.err

set -euo pipefail

REPO_ROOT="/anvil/scratch/x-jguo7/agent_eval/stylebench"
MODEL_SOURCE="/anvil/scratch/x-jguo7/cache/huggingface/hub/models--Qwen--Qwen2.5-3B-Instruct/snapshots/aa8e72537993ba99e69dfaafa59ed015b17504d1"
OUTPUT_DIR="$REPO_ROOT/checkpoints/pause_probe/base_mean_initialized"
cd "$REPO_ROOT"
mkdir -p logs checkpoints/pause_probe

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

if [[ -f "$OUTPUT_DIR/pause_initialization.json" && -f "$OUTPUT_DIR/model.safetensors.index.json" ]]; then
    echo "Verified existing mean-initialized pause base: $OUTPUT_DIR"
    exit 0
fi

python -u -m src.prepare_pause_model \
    --model "$MODEL_SOURCE" \
    --output-dir "$OUTPUT_DIR" \
    --pause-token '<pause>'

test -f "$OUTPUT_DIR/pause_initialization.json"
test -f "$OUTPUT_DIR/model.safetensors.index.json"
echo "Prepared mean-initialized pause base: $OUTPUT_DIR"
