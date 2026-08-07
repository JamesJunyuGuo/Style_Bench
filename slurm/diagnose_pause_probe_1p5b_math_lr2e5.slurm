#!/usr/bin/env bash
# Diagnostic only: isolate the 10x learning-rate difference from the failed 1.5B/MATH probe.
# This is not a Phase-A arm and does not select any experimental hyperparameter.
#SBATCH -A cis250190-ai
#SBATCH -p ai
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=20
#SBATCH --mem=80G
#SBATCH --time=01:00:00
#SBATCH --job-name=stylebench-probe-lrdiag
#SBATCH --output=logs/diagnose_pause_probe_1p5b_math_lr2e5_%j.out
#SBATCH --error=logs/diagnose_pause_probe_1p5b_math_lr2e5_%j.err

set -euo pipefail

REPO_ROOT="/anvil/scratch/x-jguo7/agent_eval/stylebench"
BASE_MODEL="$REPO_ROOT/checkpoints/setting_scan/base_1p5b_mean_initialized"
TRAIN_DIR="$REPO_ROOT/checkpoints/diagnostics/pause_probe_1p5b_math_lr2e5_wp1_seed20260802"
RESULT_DIR="$REPO_ROOT/results/diagnostics/pause_probe_1p5b_math_lr2e5_wp1_seed20260802"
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

test -f "$BASE_MODEL/pause_initialization.json"
test -f "$REPO_ROOT/data/pause_probe_1p5b_math/train_pause_uniform_k8.parquet"
test -f "$REPO_ROOT/data/pause_probe_1p5b_math/emission_eval.jsonl"

if [[ ! -f "$HF_CHECKPOINT/model.safetensors.index.json" ]]; then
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
        +data.pause_token_weight=1.0 \
        "+data.pause_token='<pause>'" \
        model.path="$BASE_MODEL" \
        model.use_remove_padding=true \
        model.enable_gradient_checkpointing=true \
        engine=fsdp \
        engine.use_torch_compile=false \
        engine.dtype=bfloat16 \
        optim.lr=2e-5 \
        optim.lr_scheduler_type=constant \
        optim.lr_warmup_steps_ratio=0.0 \
        trainer.total_epochs=7 \
        trainer.total_training_steps=100 \
        trainer.seed=20260802 \
        trainer.logger='["console"]' \
        trainer.project_name=stylebench \
        trainer.experiment_name=pause_probe_1p5b_math_lr2e5_wp1_seed20260802 \
        trainer.default_local_dir="$TRAIN_DIR" \
        trainer.resume_mode=disable \
        trainer.save_freq=-1 \
        trainer.test_freq=-1 \
        trainer.max_ckpt_to_keep=1 \
        checkpoint.save_contents='["hf_model"]' \
        checkpoint.load_contents='[]'
fi

test -f "$HF_CHECKPOINT/model.safetensors.index.json"
python -u -m src.evaluate_pause_emission \
    --model-path "$HF_CHECKPOINT" \
    --input "$REPO_ROOT/data/pause_probe_1p5b_math/emission_eval.jsonl" \
    --output-dir "$RESULT_DIR" \
    --pause-token-weight 1.0 \
    --training-k 8 \
    --batch-size 8 \
    --max-new-tokens 4096 \
    --training-seed 20260802 \
    --data-split-seed 20260802

test -f "$RESULT_DIR/summary.json"
test -f "$RESULT_DIR/generations.jsonl"
