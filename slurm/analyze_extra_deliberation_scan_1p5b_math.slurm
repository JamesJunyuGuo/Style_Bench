#!/usr/bin/env bash
# CPU-only symbolic grading and problem-clustered analysis for Addendum I.
# 9,312 MATH continuations at 16 workers are expected to finish within 35 min.
#SBATCH -A cis250190
#SBATCH -p shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:35:00
#SBATCH --job-name=stylebench-analyze-delib
#SBATCH --output=logs/analyze_extra_deliberation_scan_%j.out
#SBATCH --error=logs/analyze_extra_deliberation_scan_%j.err

set -euo pipefail

REPO_ROOT="/anvil/scratch/x-jguo7/agent_eval/stylebench"
OUTPUT_DIR="$REPO_ROOT/results/extra_deliberation_scan_1p5b_math/raw"
REPORT_JSON="$REPO_ROOT/results/extra_deliberation_scan_1p5b_math/summary.json"
REPORT_MD="$REPO_ROOT/results/extra_deliberation_scan_1p5b_math/report.md"

cd "$REPO_ROOT"
mkdir -p logs "$(dirname "$REPORT_JSON")"

module purge
module load conda
conda activate "$CONDA_PATH""verl"
export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/verl"
export TOKENIZERS_PARALLELISM=false

for seed in 20260802 20260803 20260804; do
    test "$(wc -l < "$OUTPUT_DIR/reviews_seed_${seed}.jsonl")" -eq 1552
    test "$(wc -l < "$OUTPUT_DIR/control_seed_${seed}.jsonl")" -eq 1552
    test "$(wc -l < "$OUTPUT_DIR/treatment_seed_${seed}.jsonl")" -eq 1552
done

python -u -m src.extra_deliberation_scan analyze \
    --output-dir "$OUTPUT_DIR" \
    --seeds 20260802,20260803,20260804 \
    --report-json "$REPORT_JSON" \
    --report-md "$REPORT_MD" \
    --workers 16 \
    --bootstrap-replicates 5000 \
    --bootstrap-seed 20260807

test -f "$OUTPUT_DIR/graded_pairs.jsonl"
test -f "$REPORT_JSON"
test -f "$REPORT_MD"
