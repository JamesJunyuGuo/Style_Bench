#!/usr/bin/env bash
# Addendum B.1: eval-only shared-length rerun of all four base/standard cells.
# GPU work is intentionally restricted to the Anvil AI portal.
#SBATCH -A cis250190-ai
#SBATCH -p ai
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=80G
#SBATCH --time=01:00:00
#SBATCH --array=0-15%8
#SBATCH --job-name=stylebench-reval-len
#SBATCH --output=logs/setting_scan_reval_%A_%a.out
#SBATCH --error=logs/setting_scan_reval_%A_%a.err

set -euo pipefail

REPO_ROOT="/anvil/scratch/x-jguo7/agent_eval/stylebench"
source "$REPO_ROOT/configs/eval_common.sh"
RUN_SEEDS=(20260802 20260803)
CELL_INDEX=$((SLURM_ARRAY_TASK_ID / 4))
LOCAL_TASK=$((SLURM_ARRAY_TASK_ID % 4))

if (( LOCAL_TASK < 2 )); then
    ARM="base"
    SEED_INDEX="$LOCAL_TASK"
else
    ARM="standard"
    SEED_INDEX=$((LOCAL_TASK - 2))
fi
RUN_SEED="${RUN_SEEDS[$SEED_INDEX]}"

case "$CELL_INDEX" in
    0)
        CELL="qwen25_1p5b_gsm8k"
        BENCHMARK="gsm8k"
        EVAL_DATA="$REPO_ROOT/data/phase_a/test_gsm8k_400.jsonl"
        BASE_MODEL="$REPO_ROOT/checkpoints/setting_scan/base_1p5b_mean_initialized"
        STANDARD_MODEL="$REPO_ROOT/checkpoints/setting_scan/qwen25_1p5b_gsm8k/standard/seed_${RUN_SEED}/global_step_114/huggingface"
        ;;
    1)
        CELL="qwen25_3b_gsm8k"
        BENCHMARK="gsm8k"
        EVAL_DATA="$REPO_ROOT/data/phase_a/test_gsm8k_400.jsonl"
        BASE_MODEL="$REPO_ROOT/checkpoints/pause_probe/base_mean_initialized"
        STANDARD_MODEL="$REPO_ROOT/checkpoints/phase_a/standard_diagnostic/lr2em6_steps114/seed_${RUN_SEED}/global_step_114/huggingface"
        ;;
    2)
        CELL="qwen25_1p5b_math_full"
        BENCHMARK="math"
        EVAL_DATA="$REPO_ROOT/data/setting_scan/test_math_full_400.jsonl"
        BASE_MODEL="$REPO_ROOT/checkpoints/setting_scan/base_1p5b_mean_initialized"
        STANDARD_MODEL="$REPO_ROOT/checkpoints/setting_scan/qwen25_1p5b_math_full/standard/seed_${RUN_SEED}/global_step_114/huggingface"
        ;;
    3)
        CELL="qwen25_3b_math_full"
        BENCHMARK="math"
        EVAL_DATA="$REPO_ROOT/data/setting_scan/test_math_full_400.jsonl"
        BASE_MODEL="$REPO_ROOT/checkpoints/pause_probe/base_mean_initialized"
        STANDARD_MODEL="$REPO_ROOT/checkpoints/setting_scan/qwen25_3b_math_full/standard/seed_${RUN_SEED}/global_step_114/huggingface"
        ;;
    *)
        echo "invalid CELL_INDEX=$CELL_INDEX" >&2
        exit 2
        ;;
esac

if [[ "$ARM" == "base" ]]; then
    MODEL_PATH="$BASE_MODEL"
else
    MODEL_PATH="$STANDARD_MODEL"
fi
RESULT_ROOT="$REPO_ROOT/results/setting_scan_reval_mt${MAX_NEW_TOKENS}"
RESULT_DIR="$RESULT_ROOT/$CELL/$ARM/seed_${RUN_SEED}"

cd "$REPO_ROOT"
mkdir -p logs "$RESULT_DIR"

module purge
module load modtree/gpu
module load conda
conda activate "$CONDA_PATH""verl"

unset ROCR_VISIBLE_DEVICES
unset HIP_VISIBLE_DEVICES
export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/verl"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

has_model() {
    [[ -f "$1/model.safetensors" || -f "$1/model.safetensors.index.json" ]]
}

test -f "$MODEL_PATH/pause_initialization.json"
has_model "$MODEL_PATH"
test -f "$EVAL_DATA"

if [[ ! -f "$RESULT_DIR/summary.json" || ! -f "$RESULT_DIR/generations.jsonl" ]]; then
    EXTRA_ARGS=()
    if [[ "$BENCHMARK" == "math" ]]; then
        EXTRA_ARGS+=(--grade-workers 8)
    fi
    python -u -m src.evaluate_setting_scan \
        --model-path "$MODEL_PATH" \
        --input "$EVAL_DATA" \
        --output-dir "$RESULT_DIR" \
        --cell "$CELL" \
        --arm "$ARM" \
        --benchmark "$BENCHMARK" \
        --run-seed "$RUN_SEED" \
        --samples-per-problem 3 \
        --temperature 0.7 \
        --batch-size 16 \
        --max-new-tokens "$MAX_NEW_TOKENS" \
        "${EXTRA_ARGS[@]}"
fi

test -f "$RESULT_DIR/summary.json"
test -f "$RESULT_DIR/generations.jsonl"
