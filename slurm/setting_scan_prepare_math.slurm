#!/usr/bin/env bash
# Prepare Addendum-A MATH standard-SFT parquet after teacher compaction.
#SBATCH -A cis250190
#SBATCH -p shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --job-name=stylebench-set-math-data
#SBATCH --output=logs/setting_scan_math_data_%j.out
#SBATCH --error=logs/setting_scan_math_data_%j.err

set -euo pipefail

REPO_ROOT="/anvil/scratch/x-jguo7/agent_eval/stylebench"
MATH_SNAPSHOT="/anvil/scratch/x-jguo7/cache/huggingface/hub/datasets--DigitalLearningGmbH--MATH-lighteval/snapshots/0530c78699ea5e8eb5530600900e1f328b48acad"
TEST_PARQUET="$MATH_SNAPSHOT/data/test-00000-of-00001.parquet"

cd "$REPO_ROOT"
mkdir -p logs data/setting_scan
module load conda
conda activate "$CONDA_PATH""verl"
export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/verl"

test -f data/stage1_math_full/retained_traces.jsonl
test -f "$TEST_PARQUET"
python -u -m src.prepare_setting_scan_data \
    --test-parquet "$TEST_PARQUET" \
    --traces data/stage1_math_full/retained_traces.jsonl \
    --output-dir data/setting_scan \
    --eval-count 400 \
    --seed 20260802

test -f data/setting_scan/test_math_full_400.jsonl
test -f data/setting_scan/train_math_standard.parquet
test -f data/setting_scan/manifest.json
