#!/usr/bin/env bash
# Recovery-only finalizer after job 19751339 completed grading and failed in
# post-grading position statistics. Reuse the validated 4,656 graded pairs;
# do not repeat symbolic grading.
#SBATCH -A cis250190
#SBATCH -p shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:05:00
#SBATCH --job-name=stylebench-final512
#SBATCH --output=logs/finalize_adequate_delib512_%j.out
#SBATCH --error=logs/finalize_adequate_delib512_%j.err

set -euo pipefail

REPO_ROOT="/anvil/scratch/x-jguo7/agent_eval/stylebench"
CONTROL_DIR="$REPO_ROOT/results/extra_deliberation_scan_1p5b_math/raw"
OUTPUT_DIR="$REPO_ROOT/results/extra_deliberation_scan_1p5b_math_512/raw"
REPORT_JSON="$REPO_ROOT/results/extra_deliberation_scan_1p5b_math_512/summary.json"
REPORT_MD="$REPO_ROOT/results/extra_deliberation_scan_1p5b_math_512/report.md"
CONSOLIDATED="$REPO_ROOT/results/extra_deliberation_scan_1p5b_math_512/all_generations.jsonl"

cd "$REPO_ROOT"
mkdir -p logs

module load conda
conda activate "$CONDA_PATH""verl"
export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/verl"
export TOKENIZERS_PARALLELISM=false

test "$(wc -l < "$OUTPUT_DIR/graded_pairs.jsonl")" -eq 4656
test "$(jq -r .pair_count "$REPORT_JSON")" -eq 4656
test "$(jq -r '.review_quality == null' "$REPORT_JSON")" = "true"

python -u -m src.adequate_deliberation_scan analyze \
    --output-dir "$OUTPUT_DIR" \
    --control-dir "$CONTROL_DIR" \
    --seeds 20260802,20260803,20260804 \
    --report-json "$REPORT_JSON" \
    --report-md "$REPORT_MD" \
    --consolidated "$CONSOLIDATED" \
    --workers 4 \
    --bootstrap-replicates 5000 \
    --bootstrap-seed 20260809 \
    --reuse-base-analysis

test "$(wc -l < "$CONSOLIDATED")" -eq 13968
test "$(jq -r .scope "$REPORT_JSON")" = "binding_local_1p5b_adequate_deliberation_diagnostic"
test "$(jq -r .pair_count "$REPORT_JSON")" -eq 4656
