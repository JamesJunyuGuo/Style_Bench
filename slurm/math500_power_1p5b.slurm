#!/usr/bin/env bash
# Addendum B.2: powered 1.5B/MATH evaluation on all 500 MATH-500 problems.
# GPU work is intentionally restricted to the Anvil AI portal.
#SBATCH -A cis250190-ai
#SBATCH -p ai
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=80G
#SBATCH --time=01:00:00
#SBATCH --array=0-5%6
#SBATCH --job-name=stylebench-m500-power
#SBATCH --output=logs/math500_power_%A_%a.out
#SBATCH --error=logs/math500_power_%A_%a.err

set -euo pipefail

REPO_ROOT="/anvil/scratch/x-jguo7/agent_eval/stylebench"
source "$REPO_ROOT/configs/eval_common.sh"
BASE_MODEL="$REPO_ROOT/checkpoints/setting_scan/base_1p5b_mean_initialized"
TRAIN_DATA="$REPO_ROOT/data/setting_scan/train_math_standard.parquet"
EVAL_DATA="$REPO_ROOT/data/setting_scan_math500/test_math500_500.jsonl"
RUN_SEEDS=(20260802 20260803 20260804)

if (( SLURM_ARRAY_TASK_ID < 3 )); then
    ARM="base"
    SEED_INDEX="$SLURM_ARRAY_TASK_ID"
    MODEL_PATH="$BASE_MODEL"
else
    ARM="standard"
    SEED_INDEX=$((SLURM_ARRAY_TASK_ID - 3))
fi
RUN_SEED="${RUN_SEEDS[$SEED_INDEX]}"
TRAIN_DIR="$REPO_ROOT/checkpoints/setting_scan/qwen25_1p5b_math_full/standard/seed_${RUN_SEED}"
if [[ "$ARM" == "standard" ]]; then
    MODEL_PATH="$TRAIN_DIR/global_step_114/huggingface"
fi
RESULT_ROOT="$REPO_ROOT/results/setting_scan_math500_power"
RESULT_DIR="$RESULT_ROOT/qwen25_1p5b_math500/$ARM/seed_${RUN_SEED}"

cd "$REPO_ROOT"
mkdir -p logs "$RESULT_DIR"
if [[ "$ARM" == "standard" ]]; then
    mkdir -p "$TRAIN_DIR"
fi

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

test -f "$BASE_MODEL/pause_initialization.json"
has_model "$BASE_MODEL"
test -f "$TRAIN_DATA"
test "$(wc -l < "$EVAL_DATA")" -eq 500

if [[ "$ARM" == "standard" ]] && ! has_model "$MODEL_PATH"; then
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
        optim.lr=2e-6 \
        optim.lr_scheduler_type=constant \
        optim.lr_warmup_steps_ratio=0.0 \
        trainer.total_epochs=3 \
        trainer.total_training_steps=114 \
        trainer.seed="$RUN_SEED" \
        trainer.logger='["console"]' \
        trainer.project_name=stylebench \
        trainer.experiment_name="setting_scan_qwen25_1p5b_math_full_standard_seed_${RUN_SEED}" \
        trainer.default_local_dir="$TRAIN_DIR" \
        trainer.resume_mode=disable \
        trainer.save_freq=-1 \
        trainer.test_freq=-1 \
        trainer.max_ckpt_to_keep=1 \
        checkpoint.save_contents='["hf_model"]' \
        checkpoint.load_contents='[]'
    has_model "$MODEL_PATH"
    cp "$BASE_MODEL/pause_initialization.json" "$MODEL_PATH/pause_initialization.json"
fi

has_model "$MODEL_PATH"
test -f "$MODEL_PATH/pause_initialization.json"
if [[ ! -f "$RESULT_DIR/summary.json" || ! -f "$RESULT_DIR/generations.jsonl" ]]; then
    python -u -m src.evaluate_setting_scan \
        --model-path "$MODEL_PATH" \
        --input "$EVAL_DATA" \
        --output-dir "$RESULT_DIR" \
        --cell qwen25_1p5b_math500 \
        --arm "$ARM" \
        --benchmark math \
        --run-seed "$RUN_SEED" \
        --samples-per-problem 5 \
        --temperature 0.7 \
        --batch-size 16 \
        --max-new-tokens "$MAX_NEW_TOKENS" \
        --grade-workers 8
fi

test -f "$RESULT_DIR/summary.json"
test -f "$RESULT_DIR/generations.jsonl"
