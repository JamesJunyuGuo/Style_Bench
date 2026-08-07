#!/usr/bin/env bash
# Prepare the shared mean-initialized <pause> Qwen2.5-0.5B-Instruct base.
# GPU work is intentionally restricted to the Anvil AI portal.
#SBATCH -A cis250190-ai
#SBATCH -p ai
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=00:15:00
#SBATCH --job-name=stylebench-pause-base-05b
#SBATCH --output=logs/prepare_pause_base_0p5b_%j.out
#SBATCH --error=logs/prepare_pause_base_0p5b_%j.err

set -euo pipefail

REPO_ROOT="/anvil/scratch/x-jguo7/agent_eval/stylebench"
MODEL_SOURCE="/anvil/scratch/x-jguo7/cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775"
OUTPUT_DIR="$REPO_ROOT/checkpoints/setting_scan/base_0p5b_mean_initialized"

cd "$REPO_ROOT"
mkdir -p logs checkpoints/setting_scan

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

if [[ -f "$OUTPUT_DIR/pause_initialization.json" ]] && \
    { [[ -f "$OUTPUT_DIR/model.safetensors" ]] || [[ -f "$OUTPUT_DIR/model.safetensors.index.json" ]]; }; then
    echo "Verified existing mean-initialized 0.5B pause base: $OUTPUT_DIR"
    exit 0
fi

test -f "$MODEL_SOURCE/model.safetensors"
python -u -m src.prepare_pause_model \
    --model "$MODEL_SOURCE" \
    --output-dir "$OUTPUT_DIR" \
    --pause-token '<pause>'

test -f "$OUTPUT_DIR/pause_initialization.json"
test -f "$OUTPUT_DIR/model.safetensors" || test -f "$OUTPUT_DIR/model.safetensors.index.json"

