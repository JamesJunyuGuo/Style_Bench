#!/usr/bin/env bash
# Addendum I: paired causal scan of extra semantic deliberation on the 1.5B base.
# One H100 is sufficient; vLLM batches every boundary and all three paired seeds.
# Historical HF evaluation took 26-43 minutes for 1.5k-2.5k generations. This
# job makes 13,968 generations with a much faster vLLM backend and is resumable
# at each seed/stage, so 50 minutes is a deliberately tight first request.
#SBATCH -A cis250190-ai
#SBATCH -p ai
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=80G
#SBATCH --time=00:50:00
#SBATCH --job-name=stylebench-extra-delib
#SBATCH --output=logs/extra_deliberation_scan_%j.out
#SBATCH --error=logs/extra_deliberation_scan_%j.err

set -euo pipefail

REPO_ROOT="/anvil/scratch/x-jguo7/agent_eval/stylebench"
MODEL_PATH="$REPO_ROOT/checkpoints/setting_scan/base_1p5b_mean_initialized"
DATA_ROOT="$REPO_ROOT/data/extra_deliberation_scan_1p5b_math"
MANIFEST="$DATA_ROOT/anchors.jsonl"
MANIFEST_META="$DATA_ROOT/manifest.json"
OUTPUT_DIR="$REPO_ROOT/results/extra_deliberation_scan_1p5b_math/raw"

cd "$REPO_ROOT"
mkdir -p logs "$OUTPUT_DIR"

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
export RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1
export RAY_EXPERIMENTAL_NOSET_ROCR_VISIBLE_DEVICES=1
export RAY_EXPERIMENTAL_NOSET_HIP_VISIBLE_DEVICES=1
export VLLM_EXECUTOR_BACKEND=ray
export VLLM_USE_RAY_WORKER_GPU_IDS=1
export RAY_DISABLE_DASHBOARD=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export RAY_TMPDIR="/tmp/stylebench_extra_delib_${USER}_${SLURM_JOB_ID}"
export RAY_LOCAL_DIRS="${RAY_TMPDIR}/local"
mkdir -p "$RAY_TMPDIR" "$RAY_LOCAL_DIRS"
trap 'rm -rf "$RAY_TMPDIR"' EXIT

test -f "$MODEL_PATH/model.safetensors"
test -f "$MODEL_PATH/pause_initialization.json"
test -f "$MANIFEST"
test -f "$MANIFEST_META"
test "$(wc -l < "$MANIFEST")" -eq 80
test "$(sha256sum "$MANIFEST" | cut -d' ' -f1)" = "$(jq -r .output_sha256 "$MANIFEST_META")"
test "$(jq -r .request_count_per_seed "$MANIFEST_META")" -eq 1552

python -u -m src.extra_deliberation_scan run \
    --model-path "$MODEL_PATH" \
    --manifest "$MANIFEST" \
    --output-dir "$OUTPUT_DIR" \
    --seeds 20260802,20260803,20260804 \
    --temperature 0.7 \
    --top-p 1.0 \
    --review-max-tokens 64 \
    --continuation-max-tokens 4096 \
    --max-model-len 8192 \
    --gpu-memory-utilization 0.9

for seed in 20260802 20260803 20260804; do
    test "$(wc -l < "$OUTPUT_DIR/reviews_seed_${seed}.jsonl")" -eq 1552
    test "$(wc -l < "$OUTPUT_DIR/control_seed_${seed}.jsonl")" -eq 1552
    test "$(wc -l < "$OUTPUT_DIR/treatment_seed_${seed}.jsonl")" -eq 1552
done
