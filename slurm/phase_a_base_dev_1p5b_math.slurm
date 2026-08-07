#!/usr/bin/env bash
# Common base reference for Addendum-D family LR selection on frozen MATH dev.
# Two evaluation seeds; no training occurs in this job.
#SBATCH -A cis250190-ai
#SBATCH -p ai
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=80G
#SBATCH --time=01:00:00
#SBATCH --array=0-1%2
#SBATCH --job-name=stylebench-base-dev-1p5b-math
#SBATCH --output=logs/phase_a_base_dev_1p5b_math_%A_%a.out
#SBATCH --error=logs/phase_a_base_dev_1p5b_math_%A_%a.err

set -euo pipefail

readonly REPO_ROOT="/anvil/scratch/x-jguo7/agent_eval/stylebench"
readonly BASE_MODEL="$REPO_ROOT/checkpoints/setting_scan/base_1p5b_mean_initialized"
readonly EVAL_DATA="$REPO_ROOT/data/phase_a_1p5b_math/dev_math_500.jsonl"
readonly RESULT_ROOT="$REPO_ROOT/results/phase_a_1p5b_math/family_lr"
readonly RUN_SEEDS=(20260802 20260803)
readonly RUN_SEED="${RUN_SEEDS[$SLURM_ARRAY_TASK_ID]}"

cd "$REPO_ROOT"
mkdir -p logs "$RESULT_ROOT"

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
export PYTHONHASHSEED="$RUN_SEED"

has_model() {
    [[ -f "$1/model.safetensors" || -f "$1/model.safetensors.index.json" ]]
}

test "$SLURM_ARRAY_TASK_ID" -ge 0
test "$SLURM_ARRAY_TASK_ID" -le 1
test "$(wc -l < "$EVAL_DATA")" -eq 500
has_model "$BASE_MODEL"
test -f "$BASE_MODEL/pause_initialization.json"

readonly RESULT_DIR="$RESULT_ROOT/base/seed_${RUN_SEED}"
mkdir -p "$RESULT_DIR"
if [[ ! -f "$RESULT_DIR/summary.json" || ! -f "$RESULT_DIR/generations.jsonl" ]]; then
    python -u -m src.evaluate_setting_scan \
        --model-path "$BASE_MODEL" \
        --input "$EVAL_DATA" \
        --output-dir "$RESULT_DIR" \
        --cell qwen25_1p5b_math_dev500 \
        --arm base \
        --benchmark math \
        --run-seed "$RUN_SEED" \
        --samples-per-problem 3 \
        --temperature 0.7 \
        --batch-size 16 \
        --max-new-tokens 4096 \
        --grade-workers 8
fi

test -f "$RESULT_DIR/summary.json"
test -f "$RESULT_DIR/generations.jsonl"
