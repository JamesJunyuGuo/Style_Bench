#!/usr/bin/env bash
# CPU-only construction and validation of MATH reweight_nll parquets.
#SBATCH -A cis250190
#SBATCH -p shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --job-name=stylebench-math-reweight-data
#SBATCH --output=logs/prepare_phase_a_math_reweight_data_%j.out
#SBATCH --error=logs/prepare_phase_a_math_reweight_data_%j.err

set -euo pipefail

readonly REPO_ROOT="/anvil/scratch/x-jguo7/agent_eval/stylebench"
readonly OUTPUT_DIR="$REPO_ROOT/data/phase_a_1p5b_math/reweight"
cd "$REPO_ROOT"
mkdir -p logs "$OUTPUT_DIR"
module purge
module load conda
conda activate "$CONDA_PATH""verl"
export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/verl"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

python -u -m src.prepare_phase_a_math_reweight_data
jq -e '.trace_count == 6434 and .lambdas == [2,4,8] and .max_length == 4096 and
       .truncation == "error" and .pad_mode == "no_padding" and
       .loss_mask_dtype == "torch.float32" and .maximum_sequence_length <= 4096' \
    "$OUTPUT_DIR/reweight_manifest.json" >/dev/null
test "$(find "$OUTPUT_DIR" -maxdepth 1 -name 'train_reweight_nll_lambda_*.parquet' | wc -l)" -eq 3
test "$(wc -l < "$OUTPUT_DIR/supervised_response_token_counts.jsonl")" -eq 6434
test -f results/phase_a_1p5b_math/pause_dilution_prediction.json
test -f results/phase_a_1p5b_math/pause_dilution_prediction.md
