#!/usr/bin/env bash
# Addendum K: binding local-1.5B treatment-only rerun with 512-token reviews.
# The prior three-stage 64-token vLLM run took 9m27s. This rerun generates only
# review+treatment, so 20 minutes allows the larger review budget without an
# inflated AI-portal request.
#SBATCH -A cis250190-ai
#SBATCH -p ai
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=80G
#SBATCH --time=00:20:00
#SBATCH --job-name=stylebench-delib512
#SBATCH --output=logs/adequate_delib512_%j.out
#SBATCH --error=logs/adequate_delib512_%j.err

set -euo pipefail

REPO_ROOT="/anvil/scratch/x-jguo7/agent_eval/stylebench"
MODEL_PATH="$REPO_ROOT/checkpoints/setting_scan/base_1p5b_mean_initialized"
MANIFEST="$REPO_ROOT/data/extra_deliberation_scan_1p5b_math/anchors.jsonl"
CONTROL_DIR="$REPO_ROOT/results/extra_deliberation_scan_1p5b_math/raw"
OUTPUT_DIR="$REPO_ROOT/results/extra_deliberation_scan_1p5b_math_512/raw"
EXPECTED_MANIFEST_SHA="ec85da5a1b77bc29626503e7ceff6115ef8e21ce2eba9c20d02f6036deb14427"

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
export RAY_TMPDIR="/tmp/stylebench_delib512_${USER}_${SLURM_JOB_ID}"
export RAY_LOCAL_DIRS="${RAY_TMPDIR}/local"
mkdir -p "$RAY_TMPDIR" "$RAY_LOCAL_DIRS"
trap 'rm -rf "$RAY_TMPDIR"' EXIT

test -f "$MODEL_PATH/model.safetensors"
test -f "$MODEL_PATH/pause_initialization.json"
test -f "$MANIFEST"
test "$(wc -l < "$MANIFEST")" -eq 80
test "$(sha256sum "$MANIFEST" | cut -d' ' -f1)" = "$EXPECTED_MANIFEST_SHA"
for seed in 20260802 20260803 20260804; do
    test "$(wc -l < "$CONTROL_DIR/control_seed_${seed}.jsonl")" -eq 1552
done

python -u -m src.adequate_deliberation_scan generate \
    --model-path "$MODEL_PATH" \
    --manifest "$MANIFEST" \
    --control-dir "$CONTROL_DIR" \
    --output-dir "$OUTPUT_DIR" \
    --seeds 20260802,20260803,20260804 \
    --temperature 0.7 \
    --top-p 1.0 \
    --review-max-tokens 512 \
    --continuation-max-tokens 4096 \
    --max-model-len 12288 \
    --gpu-memory-utilization 0.9

for seed in 20260802 20260803 20260804; do
    test "$(wc -l < "$OUTPUT_DIR/reviews_seed_${seed}.jsonl")" -eq 1552
    test "$(wc -l < "$OUTPUT_DIR/treatment_seed_${seed}.jsonl")" -eq 1552
done
