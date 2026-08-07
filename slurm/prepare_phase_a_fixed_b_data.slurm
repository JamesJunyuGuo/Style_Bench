#!/usr/bin/env bash
# Addendum-E CPU-only construction of exact fixed-B pause datasets.
#SBATCH -A cis250190
#SBATCH -p shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --job-name=stylebench-fixed-b-data
#SBATCH --output=logs/prepare_phase_a_fixed_b_data_%j.out
#SBATCH --error=logs/prepare_phase_a_fixed_b_data_%j.err

set -euo pipefail

readonly REPO_ROOT="/anvil/scratch/x-jguo7/agent_eval/stylebench"
cd "$REPO_ROOT"
mkdir -p logs data/phase_a_1p5b_math/fixed_b

module purge
module load conda
conda activate "$CONDA_PATH""verl"
export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/verl"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

python -u -m src.prepare_phase_a_fixed_b_data

test -f data/phase_a_1p5b_math/fixed_b/fixed_b_manifest.json
test "$(jq -r '.trace_count' data/phase_a_1p5b_math/fixed_b/fixed_b_manifest.json)" -eq 6434
jq -e '.pause_weight == 1 and .trace_count == 6434' \
    data/phase_a_1p5b_math/fixed_b/fixed_b_manifest.json >/dev/null
test "$(find data/phase_a_1p5b_math/fixed_b -maxdepth 1 -name 'train_pause_*_B*.parquet' | wc -l)" -eq 15
