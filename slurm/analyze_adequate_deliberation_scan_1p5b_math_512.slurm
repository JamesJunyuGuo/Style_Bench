#!/usr/bin/env bash
# CPU grading and binding analysis for Addendum K. Submit with afterok on the
# H100 generation job; previous grading took 2m37s, so request 10 minutes.
#SBATCH -A cis250190
#SBATCH -p shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=00:10:00
#SBATCH --job-name=stylebench-grade512
#SBATCH --output=logs/analyze_adequate_delib512_%j.out
#SBATCH --error=logs/analyze_adequate_delib512_%j.err

set -euo pipefail

REPO_ROOT="/anvil/scratch/x-jguo7/agent_eval/stylebench"
CONTROL_DIR="$REPO_ROOT/results/extra_deliberation_scan_1p5b_math/raw"
OUTPUT_DIR="$REPO_ROOT/results/extra_deliberation_scan_1p5b_math_512/raw"
REPORT_JSON="$REPO_ROOT/results/extra_deliberation_scan_1p5b_math_512/summary.json"
REPORT_MD="$REPO_ROOT/results/extra_deliberation_scan_1p5b_math_512/report.md"
CONSOLIDATED="$REPO_ROOT/results/extra_deliberation_scan_1p5b_math_512/all_generations.jsonl"

cd "$REPO_ROOT"
mkdir -p logs "$OUTPUT_DIR"

module load conda
conda activate "$CONDA_PATH""verl"
export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/verl"
export TOKENIZERS_PARALLELISM=false

for seed in 20260802 20260803 20260804; do
    test "$(wc -l < "$CONTROL_DIR/control_seed_${seed}.jsonl")" -eq 1552
    test "$(wc -l < "$OUTPUT_DIR/reviews_seed_${seed}.jsonl")" -eq 1552
    test "$(wc -l < "$OUTPUT_DIR/treatment_seed_${seed}.jsonl")" -eq 1552
done

python -u -m src.adequate_deliberation_scan analyze \
    --output-dir "$OUTPUT_DIR" \
    --control-dir "$CONTROL_DIR" \
    --seeds 20260802,20260803,20260804 \
    --report-json "$REPORT_JSON" \
    --report-md "$REPORT_MD" \
    --consolidated "$CONSOLIDATED" \
    --workers 16 \
    --bootstrap-replicates 5000 \
    --bootstrap-seed 20260809

test "$(wc -l < "$CONSOLIDATED")" -eq 13968
test "$(jq -r .scope "$REPORT_JSON")" = "binding_local_1p5b_adequate_deliberation_diagnostic"
test "$(jq -r .pair_count "$REPORT_JSON")" -eq 4656
