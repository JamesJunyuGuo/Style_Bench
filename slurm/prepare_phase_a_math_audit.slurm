#!/usr/bin/env bash
# Addendum C: CPU-only 1.5B/MATH k=8 length audit and disjoint dev freeze.
#SBATCH -A cis250190
#SBATCH -p shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --job-name=stylebench-1p5b-math-audit
#SBATCH --output=logs/prepare_phase_a_math_audit_%j.out
#SBATCH --error=logs/prepare_phase_a_math_audit_%j.err

set -euo pipefail

REPO_ROOT="/anvil/scratch/x-jguo7/agent_eval/stylebench"
MATH_TEST_PARQUET="/anvil/scratch/x-jguo7/cache/huggingface/hub/datasets--DigitalLearningGmbH--MATH-lighteval/snapshots/0530c78699ea5e8eb5530600900e1f328b48acad/data/test-00000-of-00001.parquet"

cd "$REPO_ROOT"
mkdir -p logs data/phase_a_1p5b_math results/phase_a_1p5b_math

module purge
module load conda
conda activate "$CONDA_PATH""verl"
export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/verl"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

python -u -m src.prepare_phase_a_math \
    --traces data/stage1_math_full/retained_traces.jsonl \
    --math-test-parquet "$MATH_TEST_PARQUET" \
    --math500 data/setting_scan_math500/test_math500_500.jsonl \
    --model-path checkpoints/setting_scan/base_1p5b_mean_initialized \
    --output-dir data/phase_a_1p5b_math \
    --report-json results/phase_a_1p5b_math/length_and_dev.json \
    --report-markdown results/phase_a_1p5b_math/length_and_dev.md \
    --seed 20260802

test -f results/phase_a_1p5b_math/length_and_dev.json
test -f results/phase_a_1p5b_math/length_and_dev.md
test "$(wc -l < data/phase_a_1p5b_math/dev_math_500.jsonl)" -eq 500
test "$(wc -l < data/phase_a_1p5b_math/training_length_measurements.jsonl)" -eq 6434
