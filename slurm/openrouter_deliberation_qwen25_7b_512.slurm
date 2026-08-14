#!/usr/bin/env bash
# Addendum J: CPU/OpenRouter-only Qwen2.5-7B test-time deliberation diagnostic.
# The upper bound is 80 anchor calls plus 4 positions x 80 problems x 3 stages
# x 3 paired seeds = 2,960 calls. At 48 concurrent I/O workers, request 45 min;
# the single append-only raw JSONL makes any interrupted rerun resumable.
#SBATCH -A cis250190
#SBATCH -p shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --job-name=stylebench-or-delib7b
#SBATCH --output=logs/openrouter_delib7b_%j.out
#SBATCH --error=logs/openrouter_delib7b_%j.err

set -euo pipefail

REPO_ROOT="/anvil/scratch/x-jguo7/agent_eval/stylebench"
MANIFEST="$REPO_ROOT/data/extra_deliberation_scan_1p5b_math/anchors.jsonl"
OUTPUT_DIR="$REPO_ROOT/results/openrouter_deliberation_qwen25_7b_512"
RAW_RESPONSES="$OUTPUT_DIR/all_responses.jsonl"
REPORT_JSON="$OUTPUT_DIR/summary.json"
REPORT_MD="$OUTPUT_DIR/report.md"
GRADED_PAIRS="$OUTPUT_DIR/graded_pairs.jsonl"
EXPECTED_MANIFEST_SHA="ec85da5a1b77bc29626503e7ceff6115ef8e21ce2eba9c20d02f6036deb14427"

cd "$REPO_ROOT"
mkdir -p logs "$OUTPUT_DIR"

module load conda
conda activate "$CONDA_PATH""verl"
export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/verl"
export TOKENIZERS_PARALLELISM=false

test -n "${OPENROUTER_API_KEY:-}"
test -f "$MANIFEST"
test "$(wc -l < "$MANIFEST")" -eq 80
test "$(sha256sum "$MANIFEST" | cut -d' ' -f1)" = "$EXPECTED_MANIFEST_SHA"

python -u -m src.openrouter_deliberation_scan generate \
    --manifest "$MANIFEST" \
    --raw "$RAW_RESPONSES" \
    --model qwen/qwen-2.5-7b-instruct \
    --anchor-seed 20260802 \
    --paired-seeds 20260802,20260803,20260804 \
    --positions 4 \
    --review-max-tokens 512 \
    --continuation-max-tokens 4096 \
    --workers 48 \
    --attempts 8 \
    --temperature 0.7 \
    --top-p 1.0

python -u -m src.openrouter_deliberation_scan analyze \
    --raw "$RAW_RESPONSES" \
    --anchor-seed 20260802 \
    --paired-seeds 20260802,20260803,20260804 \
    --report-json "$REPORT_JSON" \
    --report-md "$REPORT_MD" \
    --graded-pairs "$GRADED_PAIRS" \
    --workers 16 \
    --bootstrap-replicates 5000 \
    --bootstrap-seed 20260809

test -s "$RAW_RESPONSES"
test -s "$GRADED_PAIRS"
test -s "$REPORT_JSON"
test -s "$REPORT_MD"
test "$(jq -r .scope "$REPORT_JSON")" = "non_binding_openrouter_qwen25_7b_test_time_diagnostic"
