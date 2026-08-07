#!/usr/bin/env bash
# Evaluate the dev-selected standard diagnostic checkpoint on the untouched test set.
# Submit only after standard_diagnostic_decision.json classifies an artifact.
# GPU work is intentionally on the AI portal (H100), not the GPU portal.
#SBATCH -A cis250190-ai
#SBATCH -p ai
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=100G
#SBATCH --time=01:00:00
#SBATCH --array=0-1
#SBATCH --job-name=stylebench-a-stdtest
#SBATCH --output=logs/phase_a_stdtest_%A_%a.out
#SBATCH --error=logs/phase_a_stdtest_%A_%a.err

set -euo pipefail

REPO_ROOT="/anvil/scratch/x-jguo7/agent_eval/stylebench"
DECISION="$REPO_ROOT/results/phase_a/standard_diagnostic_decision.json"
EVAL_DATA="$REPO_ROOT/data/phase_a/test_gsm8k_400.jsonl"
RUN_SEEDS=(20260802 20260803)
RUN_SEED="${RUN_SEEDS[$SLURM_ARRAY_TASK_ID]}"

cd "$REPO_ROOT"
mkdir -p logs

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

test -f "$DECISION"
test -f "$EVAL_DATA"
DIAGNOSIS="$(jq -r '.diagnosis' "$DECISION")"
TAG="$(jq -r '.selected_configuration.tag' "$DECISION")"
TOTAL_STEPS="$(jq -r '.selected_configuration.steps' "$DECISION")"
test "$DIAGNOSIS" = "hyperparameter_artifact"
test -n "$TAG"
test -n "$TOTAL_STEPS"

MODEL_PATH="$REPO_ROOT/checkpoints/phase_a/standard_diagnostic/${TAG}/seed_${RUN_SEED}/global_step_${TOTAL_STEPS}/huggingface"
RESULT_DIR="$REPO_ROOT/results/phase_a/standard_diagnostic_test/${TAG}/seed_${RUN_SEED}"
test -f "$MODEL_PATH/model.safetensors.index.json"
mkdir -p "$RESULT_DIR"

if [[ ! -f "$RESULT_DIR/summary.json" || ! -f "$RESULT_DIR/generations.jsonl" ]]; then
    python -u -m src.evaluate_phase_a_gsm8k \
        --model-path "$MODEL_PATH" \
        --input "$EVAL_DATA" \
        --output-dir "$RESULT_DIR" \
        --arm "standard_diagnostic_selected_${TAG}" \
        --run-seed "$RUN_SEED" \
        --samples-per-problem 3 \
        --temperature 0.7 \
        --batch-size 16 \
        --max-new-tokens 1024
fi

test -f "$RESULT_DIR/summary.json"
test -f "$RESULT_DIR/generations.jsonl"
