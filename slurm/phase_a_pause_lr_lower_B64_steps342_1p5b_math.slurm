#!/usr/bin/env bash
# Addendum-F pause-family lower-LR extension on pause_uniform, exact B=64.
#SBATCH -A cis250190-ai
#SBATCH -p ai
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=80G
#SBATCH --time=01:15:00
#SBATCH --array=0-3%4
#SBATCH --job-name=stylebench-pause-lr-low
#SBATCH --output=logs/phase_a_pause_lr_lower_B64_steps342_%A_%a.out
#SBATCH --error=logs/phase_a_pause_lr_lower_B64_steps342_%A_%a.err

set -euo pipefail

readonly REPO_ROOT="/anvil/scratch/x-jguo7/agent_eval/stylebench"
readonly STEPS=342
readonly BUDGET=64
readonly LR_VALUES=(2e-6 2e-6 4e-6 4e-6)
readonly LR_TAGS=(lr2em6 lr2em6 lr4em6 lr4em6)
readonly RUN_SEEDS=(20260802 20260803 20260802 20260803)
readonly LR="${LR_VALUES[$SLURM_ARRAY_TASK_ID]}"
readonly LR_TAG="${LR_TAGS[$SLURM_ARRAY_TASK_ID]}"
readonly RUN_SEED="${RUN_SEEDS[$SLURM_ARRAY_TASK_ID]}"
readonly BASE_MODEL="$REPO_ROOT/checkpoints/setting_scan/base_1p5b_mean_initialized"
readonly MANIFEST="$REPO_ROOT/data/phase_a_1p5b_math/fixed_b/fixed_b_manifest.json"
readonly TRAIN_DATA="$REPO_ROOT/data/phase_a_1p5b_math/fixed_b/train_pause_uniform_B64.parquet"
readonly EVAL_DATA="$REPO_ROOT/data/phase_a_1p5b_math/dev_math_500.jsonl"
readonly TRAIN_DIR="$REPO_ROOT/checkpoints/phase_a_1p5b_math/family_lr/pause_uniform_B64/${LR_TAG}_steps342/seed_${RUN_SEED}"
readonly MODEL_PATH="$TRAIN_DIR/global_step_${STEPS}/huggingface"
readonly RESULT_DIR="$REPO_ROOT/results/phase_a_1p5b_math/family_lr/pause_uniform_B64/${LR_TAG}_steps342/seed_${RUN_SEED}"
readonly CURVE_ATTEMPT="$RESULT_DIR/training_position_nll_${SLURM_JOB_ID}.jsonl"
readonly CURVE_FINAL="$RESULT_DIR/training_position_nll.jsonl"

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
export PAUSE_CURVE_PATH="$CURVE_ATTEMPT"

has_model() { [[ -f "$1/model.safetensors" || -f "$1/model.safetensors.index.json" ]]; }
test "$(wc -l < "$EVAL_DATA")" -eq 500
test -f "$TRAIN_DATA"
has_model "$BASE_MODEL"
test -f "$BASE_MODEL/pause_initialization.json"
jq -e '.spec_addendum == "E" and .trace_count == 6434 and .pause_weight == 1 and
       .max_length == 4096 and .truncation == "error" and .pad_mode == "no_padding"' \
    "$MANIFEST" >/dev/null

if ! has_model "$MODEL_PATH"; then
    torchrun --standalone --nnodes=1 --nproc_per_node=1 -m src.pause_diagnostic_sft_trainer \
        data.train_files="$TRAIN_DATA" data.val_files=null data.messages_key=messages \
        data.train_batch_size=64 data.micro_batch_size_per_gpu=2 \
        data.use_dynamic_bsz=true data.max_token_len_per_gpu=4096 \
        data.max_length=4096 data.truncation=error data.pad_mode=no_padding \
        data.num_workers=0 \
        data.custom_cls.path="$REPO_ROOT/src/data/weighted_sft_dataset.py" \
        data.custom_cls.name=WeightedSFTDataset +data.dataset_order_seed="$RUN_SEED" \
        model.path="$BASE_MODEL" model.use_remove_padding=true \
        model.enable_gradient_checkpointing=true engine=fsdp \
        engine.use_torch_compile=false engine.dtype=bfloat16 \
        engine.seed="$RUN_SEED" engine.full_determinism=true \
        optim.lr="$LR" optim.lr_scheduler_type=constant optim.lr_warmup_steps_ratio=0.0 \
        trainer.total_epochs=4 trainer.total_training_steps="$STEPS" trainer.seed="$RUN_SEED" \
        trainer.logger='["console"]' trainer.project_name=stylebench \
        trainer.experiment_name="phase_a_1p5b_math_pause_uniform_B64_${LR_TAG}_steps342_seed_${RUN_SEED}" \
        trainer.default_local_dir="$TRAIN_DIR" trainer.resume_mode=disable \
        trainer.save_freq=-1 trainer.test_freq=-1 trainer.max_ckpt_to_keep=1 \
        checkpoint.save_contents='["hf_model"]' checkpoint.load_contents='[]'
    has_model "$MODEL_PATH"
    test "$(wc -l < "$CURVE_ATTEMPT")" -eq "$STEPS"
    cp "$CURVE_ATTEMPT" "$CURVE_FINAL"
    cp "$BASE_MODEL/pause_initialization.json" "$MODEL_PATH/pause_initialization.json"
fi
test "$(wc -l < "$CURVE_FINAL")" -eq "$STEPS"

if [[ ! -f "$RESULT_DIR/pause_position_loss.json" ]]; then
    python -u -m src.diagnose_pause_position_loss \
        --model-path "$MODEL_PATH" --train-data "$TRAIN_DATA" \
        --output "$RESULT_DIR/pause_position_loss.json" --max-samples 64 \
        --sample-seed 20260802 --expected-pause-budget "$BUDGET"
fi
if [[ ! -f "$RESULT_DIR/summary.json" || ! -f "$RESULT_DIR/generations.jsonl" ]]; then
    python -u -m src.evaluate_setting_scan \
        --model-path "$MODEL_PATH" --input "$EVAL_DATA" --output-dir "$RESULT_DIR" \
        --cell qwen25_1p5b_math_dev500 --arm pause_uniform --benchmark math \
        --training-pause-budget "$BUDGET" --run-seed "$RUN_SEED" \
        --samples-per-problem 3 --temperature 0.7 --batch-size 16 \
        --max-new-tokens 4096 --grade-workers 8
fi
test -f "$RESULT_DIR/pause_position_loss.json"
test -f "$RESULT_DIR/summary.json"
test -f "$RESULT_DIR/generations.jsonl"
