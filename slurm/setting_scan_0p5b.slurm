#!/usr/bin/env bash
# Addendum B.3: 0.5B x {GSM8K,MATH-500}, three seeds, base+standard per task.
# GPU work is intentionally restricted to the Anvil AI portal.
#SBATCH -A cis250190-ai
#SBATCH -p ai
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=80G
#SBATCH --time=02:00:00
#SBATCH --array=0-5%6
#SBATCH --job-name=stylebench-set-05b
#SBATCH --output=logs/setting_scan_0p5b_%A_%a.out
#SBATCH --error=logs/setting_scan_0p5b_%A_%a.err

set -euo pipefail

REPO_ROOT="/anvil/scratch/x-jguo7/agent_eval/stylebench"
source "$REPO_ROOT/configs/eval_common.sh"
BASE_MODEL="$REPO_ROOT/checkpoints/setting_scan/base_0p5b_mean_initialized"
RUN_SEEDS=(20260802 20260803 20260804)
CELL_INDEX=$((SLURM_ARRAY_TASK_ID / 3))
SEED_INDEX=$((SLURM_ARRAY_TASK_ID % 3))
RUN_SEED="${RUN_SEEDS[$SEED_INDEX]}"

if (( CELL_INDEX == 0 )); then
    CELL="qwen25_0p5b_gsm8k"
    BENCHMARK="gsm8k"
    TRAIN_DATA="$REPO_ROOT/data/phase_a/train_standard.parquet"
    EVAL_DATA="$REPO_ROOT/data/phase_a/test_gsm8k_400.jsonl"
else
    CELL="qwen25_0p5b_math500"
    BENCHMARK="math"
    TRAIN_DATA="$REPO_ROOT/data/setting_scan/train_math_standard.parquet"
    EVAL_DATA="$REPO_ROOT/data/setting_scan_math500/test_math500_500.jsonl"
fi
TRAIN_DIR="$REPO_ROOT/checkpoints/setting_scan/$CELL/standard/seed_${RUN_SEED}"
STANDARD_MODEL="$TRAIN_DIR/global_step_114/huggingface"
RESULT_ROOT="$REPO_ROOT/results/setting_scan_0p5b"

cd "$REPO_ROOT"
mkdir -p logs "$TRAIN_DIR"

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
if [[ "$BENCHMARK" == "gsm8k" ]]; then
    test "$(wc -l < "$EVAL_DATA")" -eq 400
else
    test "$(wc -l < "$EVAL_DATA")" -eq 500
fi

if ! has_model "$STANDARD_MODEL"; then
    torchrun --standalone --nnodes=1 --nproc_per_node=1 \
        -m verl.trainer.sft_trainer \
        data.train_files="$TRAIN_DATA" \
        data.val_files=null \
        data.messages_key=messages \
        data.train_batch_size=64 \
        data.micro_batch_size_per_gpu=4 \
        data.use_dynamic_bsz=true \
        data.max_token_len_per_gpu=8192 \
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
        trainer.experiment_name="setting_scan_${CELL}_standard_seed_${RUN_SEED}" \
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
    RESULT_DIR="$RESULT_ROOT/$CELL/$ARM/seed_${RUN_SEED}"
    mkdir -p "$RESULT_DIR"
    has_model "$MODEL_PATH"
    test -f "$MODEL_PATH/pause_initialization.json"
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
            --samples-per-problem 5 \
            --temperature 0.7 \
            --batch-size 16 \
            --max-new-tokens "$MAX_NEW_TOKENS" \
            "${EXTRA_ARGS[@]}"
    fi
    test -f "$RESULT_DIR/summary.json"
    test -f "$RESULT_DIR/generations.jsonl"
done
