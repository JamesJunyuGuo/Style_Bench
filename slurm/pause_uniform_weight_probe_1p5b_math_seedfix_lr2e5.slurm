#!/usr/bin/env bash
# Corrected 3-seed 1.5B/MATH pause probe, admitted only by the LR diagnostic gate.
#SBATCH -A cis250190-ai
#SBATCH -p ai
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=20
#SBATCH --mem=80G
#SBATCH --time=00:20:00
#SBATCH --array=0-14%10
#SBATCH --job-name=stylebench-probe-seedfix
#SBATCH --output=logs/pause_probe_seedfix_lr2e5_%A_%a.out
#SBATCH --error=logs/pause_probe_seedfix_lr2e5_%A_%a.err

set -euo pipefail

REPO_ROOT="/anvil/scratch/x-jguo7/agent_eval/stylebench"
BASE_MODEL="$REPO_ROOT/checkpoints/setting_scan/base_1p5b_mean_initialized"
WEIGHTS=(0.01 0.05 0.2 0.5 1.0)
TRAINING_SEEDS=(20260802 20260803 20260804)
WEIGHT_INDEX=$((SLURM_ARRAY_TASK_ID % 5))
SEED_INDEX=$((SLURM_ARRAY_TASK_ID / 5))
WP="${WEIGHTS[$WEIGHT_INDEX]}"
TRAIN_SEED="${TRAINING_SEEDS[$SEED_INDEX]}"
TAG="${WP/./p}"
TRAIN_DIR="$REPO_ROOT/checkpoints/pause_probe_1p5b_math_seedfix_lr2e5/seed_${TRAIN_SEED}/wp_${TAG}"
RESULT_DIR="$REPO_ROOT/results/pause_probe_1p5b_math_seedfix_lr2e5/runs/seed_${TRAIN_SEED}/wp_${TAG}"
HF_CHECKPOINT="$TRAIN_DIR/global_step_100/huggingface"

cd "$REPO_ROOT"
mkdir -p logs "$TRAIN_DIR" "$RESULT_DIR"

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
export PYTHONHASHSEED="$TRAIN_SEED"

test -f "$BASE_MODEL/pause_initialization.json"
test -f "$REPO_ROOT/data/pause_probe_1p5b_math/manifest.json"
if [[ -f "$RESULT_DIR/summary.json" && -f "$RESULT_DIR/generations.jsonl" ]]; then
    exit 0
fi

if [[ ! -f "$HF_CHECKPOINT/model.safetensors.index.json" && ! -f "$HF_CHECKPOINT/model.safetensors" ]]; then
    torchrun --standalone --nnodes=1 --nproc_per_node=1 \
        -m verl.trainer.sft_trainer \
        data.train_files="$REPO_ROOT/data/pause_probe_1p5b_math/train_pause_uniform_k8.parquet" \
        data.val_files=null \
        data.messages_key=messages \
        data.train_batch_size=16 \
        data.micro_batch_size_per_gpu=2 \
        data.use_dynamic_bsz=true \
        data.max_token_len_per_gpu=4096 \
        data.max_length=4096 \
        data.truncation=error \
        data.pad_mode=no_padding \
        data.num_workers=0 \
        data.custom_cls.path="$REPO_ROOT/src/data/weighted_sft_dataset.py" \
        data.custom_cls.name=WeightedSFTDataset \
        +data.dataset_order_seed="$TRAIN_SEED" \
        +data.pause_token_weight="$WP" \
        "+data.pause_token='<pause>'" \
        model.path="$BASE_MODEL" \
        model.use_remove_padding=true \
        model.enable_gradient_checkpointing=true \
        engine=fsdp \
        engine.use_torch_compile=false \
        engine.dtype=bfloat16 \
        engine.seed="$TRAIN_SEED" \
        engine.full_determinism=true \
        optim.lr=2e-5 \
        optim.lr_scheduler_type=constant \
        optim.lr_warmup_steps_ratio=0.0 \
        trainer.total_epochs=7 \
        trainer.total_training_steps=100 \
        trainer.seed="$TRAIN_SEED" \
        trainer.logger='["console"]' \
        trainer.project_name=stylebench \
        trainer.experiment_name="pause_probe_1p5b_math_seedfix_lr2e5_seed_${TRAIN_SEED}_wp_${TAG}" \
        trainer.default_local_dir="$TRAIN_DIR" \
        trainer.resume_mode=disable \
        trainer.save_freq=-1 \
        trainer.test_freq=-1 \
        trainer.max_ckpt_to_keep=1 \
        checkpoint.save_contents='["hf_model"]' \
        checkpoint.load_contents='[]'
fi

test -f "$HF_CHECKPOINT/config.json"
python -u -m src.evaluate_pause_emission \
    --model-path "$HF_CHECKPOINT" \
    --input "$REPO_ROOT/data/pause_probe_1p5b_math/emission_eval.jsonl" \
    --output-dir "$RESULT_DIR" \
    --pause-token-weight "$WP" \
    --training-k 8 \
    --batch-size 8 \
    --max-new-tokens 4096 \
    --training-seed "$TRAIN_SEED" \
    --data-split-seed 20260802

test -f "$RESULT_DIR/summary.json"
test -f "$RESULT_DIR/generations.jsonl"
