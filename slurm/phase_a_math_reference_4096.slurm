#!/usr/bin/env bash
# Addendum C: train/evaluate the 4096-token reference for selected 1.5B/MATH.
# One array task trains standard and evaluates both arms for one seed.
#SBATCH -A cis250190-ai
#SBATCH -p ai
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=80G
#SBATCH --time=04:00:00
#SBATCH --array=0-2%3
#SBATCH --job-name=stylebench-1p5b-math-ref4096
#SBATCH --output=logs/phase_a_math_reference_4096_%A_%a.out
#SBATCH --error=logs/phase_a_math_reference_4096_%A_%a.err

set -euo pipefail

REPO_ROOT="/anvil/scratch/x-jguo7/agent_eval/stylebench"
source "$REPO_ROOT/configs/eval_common.sh"
RUN_SEEDS=(20260802 20260803 20260804)
RUN_SEED="${RUN_SEEDS[$SLURM_ARRAY_TASK_ID]}"
BASE_MODEL="$REPO_ROOT/checkpoints/setting_scan/base_1p5b_mean_initialized"
TRAIN_DATA="$REPO_ROOT/data/phase_a_1p5b_math/train_standard_4096.parquet"
TRAIN_DIR="$REPO_ROOT/checkpoints/phase_a_1p5b_math/reference_standard_mt4096/seed_${RUN_SEED}"
STANDARD_MODEL="$TRAIN_DIR/global_step_114/huggingface"
EVAL_DATA="$REPO_ROOT/data/setting_scan_math500/test_math500_500.jsonl"
RESULT_ROOT="$REPO_ROOT/results/phase_a_1p5b_math/reference_mt4096"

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

has_model() {
    [[ -f "$1/model.safetensors" || -f "$1/model.safetensors.index.json" ]]
}

test "$MAX_NEW_TOKENS" -eq 4096
test "$(wc -l < "$EVAL_DATA")" -eq 500
test -f "$TRAIN_DATA"
test -f "$BASE_MODEL/pause_initialization.json"
has_model "$BASE_MODEL"

mkdir -p "$TRAIN_DIR"
if ! has_model "$STANDARD_MODEL"; then
    torchrun --standalone --nnodes=1 --nproc_per_node=1 \
        -m verl.trainer.sft_trainer \
        data.train_files="$TRAIN_DATA" \
        data.val_files=null \
        data.messages_key=messages \
        data.train_batch_size=64 \
        data.micro_batch_size_per_gpu=2 \
        data.use_dynamic_bsz=true \
        data.max_token_len_per_gpu=4096 \
        data.max_length=4096 \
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
        trainer.experiment_name="phase_a_1p5b_math_reference_standard_mt4096_seed_${RUN_SEED}" \
        trainer.default_local_dir="$TRAIN_DIR" \
        trainer.resume_mode=disable \
        trainer.save_freq=-1 \
        trainer.test_freq=-1 \
        trainer.max_ckpt_to_keep=1 \
        checkpoint.save_contents='["hf_model"]' \
        checkpoint.load_contents='[]'
    has_model "$STANDARD_MODEL"
    cp "$BASE_MODEL/pause_initialization.json" "$STANDARD_MODEL/pause_initialization.json"
fi

for ARM in base standard; do
    if [[ "$ARM" == "base" ]]; then
        MODEL_PATH="$BASE_MODEL"
    else
        MODEL_PATH="$STANDARD_MODEL"
    fi
    RESULT_DIR="$RESULT_ROOT/qwen25_1p5b_math500/$ARM/seed_${RUN_SEED}"
    mkdir -p "$RESULT_DIR"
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
done
