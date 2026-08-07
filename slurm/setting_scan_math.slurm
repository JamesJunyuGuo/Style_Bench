#!/usr/bin/env bash
# Addendum A: {Qwen2.5-1.5B,3B}-Instruct x full-level MATH.
# Two seeds for base and standard; setting qualification only, no pause arms.
# GPU work is intentionally restricted to the Anvil AI portal.
#SBATCH -A cis250190-ai
#SBATCH -p ai
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=100G
#SBATCH --time=02:00:00
#SBATCH --array=0-7%4
#SBATCH --job-name=stylebench-set-math
#SBATCH --output=logs/setting_scan_math_%A_%a.out
#SBATCH --error=logs/setting_scan_math_%A_%a.err

set -euo pipefail

REPO_ROOT="/anvil/scratch/x-jguo7/agent_eval/stylebench"
TRAIN_DATA="$REPO_ROOT/data/setting_scan/train_math_standard.parquet"
EVAL_DATA="$REPO_ROOT/data/setting_scan/test_math_full_400.jsonl"
RUN_SEEDS=(20260802 20260803)
MODEL_INDEX=$((SLURM_ARRAY_TASK_ID / 4))
LOCAL_TASK=$((SLURM_ARRAY_TASK_ID % 4))

if (( MODEL_INDEX == 0 )); then
    SIZE="1p5b"
    BASE_MODEL="$REPO_ROOT/checkpoints/setting_scan/base_1p5b_mean_initialized"
else
    SIZE="3b"
    BASE_MODEL="$REPO_ROOT/checkpoints/pause_probe/base_mean_initialized"
fi
if (( LOCAL_TASK < 2 )); then
    ARM="base"
    SEED_INDEX="$LOCAL_TASK"
    MODEL_PATH="$BASE_MODEL"
else
    ARM="standard"
    SEED_INDEX=$((LOCAL_TASK - 2))
fi
RUN_SEED="${RUN_SEEDS[$SEED_INDEX]}"
TRAIN_DIR="$REPO_ROOT/checkpoints/setting_scan/qwen25_${SIZE}_math_full/standard/seed_${RUN_SEED}"
if [[ "$ARM" == "standard" ]]; then
    MODEL_PATH="$TRAIN_DIR/global_step_114/huggingface"
fi
RESULT_DIR="$REPO_ROOT/results/setting_scan/qwen25_${SIZE}_math_full/${ARM}/seed_${RUN_SEED}"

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
test -f "$EVAL_DATA"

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
        trainer.experiment_name="setting_scan_qwen25_${SIZE}_math_full_standard_seed_${RUN_SEED}" \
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
if [[ ! -f "$RESULT_DIR/summary.json" || ! -f "$RESULT_DIR/generations.jsonl" ]]; then
    python -u -m src.evaluate_setting_scan \
        --model-path "$MODEL_PATH" \
        --input "$EVAL_DATA" \
        --output-dir "$RESULT_DIR" \
        --cell "qwen25_${SIZE}_math_full" \
        --arm "$ARM" \
        --benchmark math \
        --run-seed "$RUN_SEED" \
        --samples-per-problem 3 \
        --temperature 0.7 \
        --batch-size 16 \
        --max-new-tokens 1024 \
        --grade-workers 12
fi

test -f "$RESULT_DIR/summary.json"
test -f "$RESULT_DIR/generations.jsonl"
