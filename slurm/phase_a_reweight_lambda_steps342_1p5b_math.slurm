#!/usr/bin/env bash
# Reweight lambda=2/8 at the selected reweight-family LR; lambda=4 is reused.
#SBATCH -A cis250190-ai
#SBATCH -p ai
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=80G
#SBATCH --time=01:10:00
#SBATCH --array=0-3%4
#SBATCH --job-name=stylebench-reweight-lambda
#SBATCH --output=logs/phase_a_reweight_lambda_steps342_%A_%a.out
#SBATCH --error=logs/phase_a_reweight_lambda_steps342_%A_%a.err

set -euo pipefail
readonly REPO_ROOT="/anvil/scratch/x-jguo7/agent_eval/stylebench"
readonly STEPS=342
readonly LAMBDAS=(2 2 8 8)
readonly RUN_SEEDS=(20260802 20260803 20260802 20260803)
readonly LAMBDA="${LAMBDAS[$SLURM_ARRAY_TASK_ID]}"
readonly RUN_SEED="${RUN_SEEDS[$SLURM_ARRAY_TASK_ID]}"
readonly LR_SELECTION="$REPO_ROOT/results/phase_a_1p5b_math/reweight_lr_selection.json"
readonly LR="$(jq -r '.selected.lr' "$LR_SELECTION")"
readonly LR_TAG="$(jq -r '.selected.tag' "$LR_SELECTION")"
readonly BASE_MODEL="$REPO_ROOT/checkpoints/setting_scan/base_1p5b_mean_initialized"
readonly DATA_DIR="$REPO_ROOT/data/phase_a_1p5b_math/reweight"
readonly TRAIN_DATA="$DATA_DIR/train_reweight_nll_lambda_${LAMBDA}.parquet"
readonly EVAL_DATA="$REPO_ROOT/data/phase_a_1p5b_math/dev_math_500.jsonl"
readonly TRAIN_DIR="$REPO_ROOT/checkpoints/phase_a_1p5b_math/reweight_lambda/${LR_TAG}/lambda_${LAMBDA}/seed_${RUN_SEED}"
readonly MODEL_PATH="$TRAIN_DIR/global_step_${STEPS}/huggingface"
readonly RESULT_DIR="$REPO_ROOT/results/phase_a_1p5b_math/reweight_lambda/${LR_TAG}/lambda_${LAMBDA}/seed_${RUN_SEED}"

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

has_model() { [[ -f "$1/model.safetensors" || -f "$1/model.safetensors.index.json" ]]; }
test "$(wc -l < "$EVAL_DATA")" -eq 500
has_model "$BASE_MODEL"
test -f "$TRAIN_DATA"

if ! has_model "$MODEL_PATH"; then
    torchrun --standalone --nnodes=1 --nproc_per_node=1 -m verl.trainer.sft_trainer \
        data.train_files="$TRAIN_DATA" data.val_files=null data.messages_key=messages \
        data.train_batch_size=64 data.micro_batch_size_per_gpu=2 \
        data.use_dynamic_bsz=true data.max_token_len_per_gpu=4096 \
        data.max_length=4096 data.truncation=error data.pad_mode=no_padding \
        data.num_workers=0 +data.loss_weights_key=loss_weights \
        data.custom_cls.path="$REPO_ROOT/src/data/weighted_sft_dataset.py" \
        data.custom_cls.name=WeightedSFTDataset +data.dataset_order_seed="$RUN_SEED" \
        model.path="$BASE_MODEL" model.use_remove_padding=true \
        model.enable_gradient_checkpointing=true engine=fsdp \
        engine.use_torch_compile=false engine.dtype=bfloat16 \
        engine.seed="$RUN_SEED" engine.full_determinism=true \
        optim.lr="$LR" optim.lr_scheduler_type=constant optim.lr_warmup_steps_ratio=0.0 \
        trainer.total_epochs=4 trainer.total_training_steps="$STEPS" trainer.seed="$RUN_SEED" \
        trainer.logger='["console"]' trainer.project_name=stylebench \
        trainer.experiment_name="phase_a_1p5b_math_reweight_${LR_TAG}_lambda${LAMBDA}_steps342_seed_${RUN_SEED}" \
        trainer.default_local_dir="$TRAIN_DIR" trainer.resume_mode=disable \
        trainer.save_freq=-1 trainer.test_freq=-1 trainer.max_ckpt_to_keep=1 \
        checkpoint.save_contents='["hf_model"]' checkpoint.load_contents='[]'
    has_model "$MODEL_PATH"
    cp "$BASE_MODEL/pause_initialization.json" "$MODEL_PATH/pause_initialization.json"
fi
if [[ ! -f "$RESULT_DIR/summary.json" || ! -f "$RESULT_DIR/generations.jsonl" ]]; then
    python -u -m src.evaluate_setting_scan \
        --model-path "$MODEL_PATH" --input "$EVAL_DATA" --output-dir "$RESULT_DIR" \
        --cell qwen25_1p5b_math_dev500 --arm reweight_nll --benchmark math \
        --run-seed "$RUN_SEED" --samples-per-problem 3 --temperature 0.7 \
        --batch-size 16 --max-new-tokens 4096 --grade-workers 8
fi
test -f "$RESULT_DIR/summary.json"
test -f "$RESULT_DIR/generations.jsonl"
