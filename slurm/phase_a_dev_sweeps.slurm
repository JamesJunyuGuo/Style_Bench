#!/usr/bin/env bash
# Two-seed neutral-k and reweight-lambda dev sweeps. Submit only after gate 1 passes.
# GPU work is intentionally on the AI portal (H100), not the GPU portal.
#SBATCH -A cis250190-ai
#SBATCH -p ai
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=100G
#SBATCH --time=02:30:00
#SBATCH --array=0-11%8
#SBATCH --job-name=stylebench-a-dev
#SBATCH --output=logs/phase_a_dev_%A_%a.out
#SBATCH --error=logs/phase_a_dev_%A_%a.err

set -euo pipefail

REPO_ROOT="/anvil/scratch/x-jguo7/agent_eval/stylebench"
BASE_MODEL="$REPO_ROOT/checkpoints/pause_probe/base_mean_initialized"
EVAL_DATA="$REPO_ROOT/data/phase_a/dev_gsm8k_500.jsonl"
DIAGNOSTIC_DECISION="$REPO_ROOT/results/phase_a/standard_diagnostic_decision.json"
TEST_GATE="$REPO_ROOT/results/phase_a/standard_diagnostic_test_gate.json"
VALUES=(2 4 8)
RUN_SEEDS=(20260802 20260803)

if (( SLURM_ARRAY_TASK_ID < 6 )); then
    ARM="pause_uniform"
    LOCAL_TASK=$SLURM_ARRAY_TASK_ID
    VALUE="${VALUES[$((LOCAL_TASK / 2))]}"
    RUN_SEED="${RUN_SEEDS[$((LOCAL_TASK % 2))]}"
    PARAM_TAG="k_${VALUE}"
    TRAIN_DATA="$REPO_ROOT/data/phase_a/train_pause_uniform_k${VALUE}.parquet"
    EXTRA_OVERRIDES=(
        +data.apply_pause_gradient_correction=true
        +data.pause_total_weight=16.4
        "+data.pause_token='<pause>'"
    )
else
    ARM="reweight_nll"
    LOCAL_TASK=$((SLURM_ARRAY_TASK_ID - 6))
    VALUE="${VALUES[$((LOCAL_TASK / 2))]}"
    RUN_SEED="${RUN_SEEDS[$((LOCAL_TASK % 2))]}"
    PARAM_TAG="lambda_${VALUE}"
    TRAIN_DATA="$REPO_ROOT/data/phase_a/train_reweight_nll_lambda_${VALUE}.parquet"
    EXTRA_OVERRIDES=()
fi

test -f "$DIAGNOSTIC_DECISION"
test "$(jq -r '.diagnosis' "$DIAGNOSTIC_DECISION")" = "hyperparameter_artifact"
test -f "$TEST_GATE"
test "$(jq -r '.standard_significantly_better' "$TEST_GATE")" = "true"
ADOPTED_LR="$(jq -r '.selected_configuration.lr' "$DIAGNOSTIC_DECISION")"
ADOPTED_STEPS="$(jq -r '.selected_configuration.steps' "$DIAGNOSTIC_DECISION")"

TRAIN_DIR="$REPO_ROOT/checkpoints/phase_a/dev_sweeps/${ARM}/${PARAM_TAG}/seed_${RUN_SEED}"
MODEL_PATH="$TRAIN_DIR/global_step_${ADOPTED_STEPS}/huggingface"
RESULT_DIR="$REPO_ROOT/results/phase_a/dev_sweeps/${ARM}/${PARAM_TAG}/seed_${RUN_SEED}"

cd "$REPO_ROOT"
mkdir -p logs "$TRAIN_DIR" "$RESULT_DIR"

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

test -f "$BASE_MODEL/pause_initialization.json"
test -f "$TRAIN_DATA"
test -f "$EVAL_DATA"

if [[ ! -f "$MODEL_PATH/model.safetensors.index.json" ]]; then
    torchrun --standalone --nnodes=1 --nproc_per_node=1 \
        -m verl.trainer.sft_trainer \
        data.train_files="$TRAIN_DATA" \
        data.val_files=null \
        data.messages_key=messages \
        data.train_batch_size=64 \
        data.micro_batch_size_per_gpu=2 \
        data.use_dynamic_bsz=true \
        data.max_token_len_per_gpu=4096 \
        data.max_length=2048 \
        data.truncation=error \
        data.pad_mode=no_padding \
        data.num_workers=0 \
        data.custom_cls.path="$REPO_ROOT/src/data/weighted_sft_dataset.py" \
        data.custom_cls.name=WeightedSFTDataset \
        model.path="$BASE_MODEL" \
        model.use_remove_padding=true \
        model.enable_gradient_checkpointing=true \
        engine=fsdp \
        engine.use_torch_compile=false \
        engine.dtype=bfloat16 \
        optim.lr="$ADOPTED_LR" \
        optim.lr_scheduler_type=constant \
        optim.lr_warmup_steps_ratio=0.0 \
        trainer.total_epochs=3 \
        trainer.total_training_steps="$ADOPTED_STEPS" \
        trainer.seed="$RUN_SEED" \
        trainer.logger='["console"]' \
        trainer.project_name=stylebench \
        trainer.experiment_name="phase_a_${ARM}_${PARAM_TAG}_seed_${RUN_SEED}" \
        trainer.default_local_dir="$TRAIN_DIR" \
        trainer.resume_mode=disable \
        trainer.save_freq=-1 \
        trainer.test_freq=-1 \
        trainer.max_ckpt_to_keep=1 \
        checkpoint.save_contents='["hf_model"]' \
        checkpoint.load_contents='[]' \
        "${EXTRA_OVERRIDES[@]}"
    test -f "$MODEL_PATH/model.safetensors.index.json"
    cp "$BASE_MODEL/pause_initialization.json" "$MODEL_PATH/pause_initialization.json"
fi

if [[ ! -f "$RESULT_DIR/summary.json" || ! -f "$RESULT_DIR/generations.jsonl" ]]; then
    python -u -m src.evaluate_phase_a_gsm8k \
        --model-path "$MODEL_PATH" \
        --input "$EVAL_DATA" \
        --output-dir "$RESULT_DIR" \
        --arm "$ARM" \
        --run-seed "$RUN_SEED" \
        --samples-per-problem 3 \
        --temperature 0.7 \
        --batch-size 16 \
        --max-new-tokens 1024
fi

test -f "$RESULT_DIR/summary.json"
test -f "$RESULT_DIR/generations.jsonl"
