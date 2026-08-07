#!/usr/bin/env bash
# Addendum-D equal-budget standard-family LR scan on frozen MATH dev.
# Candidate grid: {2e-7, 2e-6}; two true training/evaluation seeds each.
# No standard@2e-5 cell and no pause/reweight arm is included.
#SBATCH -A cis250190-ai
#SBATCH -p ai
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=80G
#SBATCH --time=01:30:00
#SBATCH --array=0-3%4
#SBATCH --job-name=stylebench-std-lr-dev-1p5b-math
#SBATCH --output=logs/phase_a_standard_lr_dev_1p5b_math_%A_%a.out
#SBATCH --error=logs/phase_a_standard_lr_dev_1p5b_math_%A_%a.err

set -euo pipefail

readonly REPO_ROOT="/anvil/scratch/x-jguo7/agent_eval/stylebench"
readonly BASE_MODEL="$REPO_ROOT/checkpoints/setting_scan/base_1p5b_mean_initialized"
readonly TRAIN_DATA="$REPO_ROOT/data/phase_a_1p5b_math/train_standard_4096.parquet"
readonly EVAL_DATA="$REPO_ROOT/data/phase_a_1p5b_math/dev_math_500.jsonl"
readonly CHECKPOINT_ROOT="$REPO_ROOT/checkpoints/phase_a_1p5b_math/family_lr/standard"
readonly RESULT_ROOT="$REPO_ROOT/results/phase_a_1p5b_math/family_lr/standard"
readonly LR_TAGS=(lr2em7 lr2em6)
readonly LRS=(2e-7 2e-6)
readonly RUN_SEEDS=(20260802 20260803)
readonly LR_INDEX=$((SLURM_ARRAY_TASK_ID / 2))
readonly SEED_INDEX=$((SLURM_ARRAY_TASK_ID % 2))
readonly LR_TAG="${LR_TAGS[$LR_INDEX]}"
readonly LR="${LRS[$LR_INDEX]}"
readonly RUN_SEED="${RUN_SEEDS[$SEED_INDEX]}"
readonly TRAIN_DIR="$CHECKPOINT_ROOT/$LR_TAG/seed_${RUN_SEED}"
readonly STANDARD_MODEL="$TRAIN_DIR/global_step_114/huggingface"
readonly RESULT_DIR="$RESULT_ROOT/$LR_TAG/seed_${RUN_SEED}"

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
export PYTHONHASHSEED="$RUN_SEED"

has_model() {
    [[ -f "$1/model.safetensors" || -f "$1/model.safetensors.index.json" ]]
}

test "$SLURM_ARRAY_TASK_ID" -ge 0
test "$SLURM_ARRAY_TASK_ID" -le 3
test "$(wc -l < "$EVAL_DATA")" -eq 500
test -f "$TRAIN_DATA"
has_model "$BASE_MODEL"
test -f "$BASE_MODEL/pause_initialization.json"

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
        +data.dataset_order_seed="$RUN_SEED" \
        model.path="$BASE_MODEL" \
        model.use_remove_padding=true \
        model.enable_gradient_checkpointing=true \
        engine=fsdp \
        engine.use_torch_compile=false \
        engine.dtype=bfloat16 \
        engine.seed="$RUN_SEED" \
        engine.full_determinism=true \
        optim.lr="$LR" \
        optim.lr_scheduler_type=constant \
        optim.lr_warmup_steps_ratio=0.0 \
        trainer.total_epochs=3 \
        trainer.total_training_steps=114 \
        trainer.seed="$RUN_SEED" \
        trainer.logger='["console"]' \
        trainer.project_name=stylebench \
        trainer.experiment_name="phase_a_1p5b_math_standard_${LR_TAG}_seed_${RUN_SEED}" \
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

test -f "$STANDARD_MODEL/pause_initialization.json"
if [[ ! -f "$RESULT_DIR/summary.json" || ! -f "$RESULT_DIR/generations.jsonl" ]]; then
    python -u -m src.evaluate_setting_scan \
        --model-path "$STANDARD_MODEL" \
        --input "$EVAL_DATA" \
        --output-dir "$RESULT_DIR" \
        --cell qwen25_1p5b_math_dev500 \
        --arm standard \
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
