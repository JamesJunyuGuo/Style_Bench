#!/usr/bin/env bash
# Rerun the original frozen-test standard > base significance gate.
#SBATCH -A cis250190
#SBATCH -p shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --job-name=stylebench-a-stdgate
#SBATCH --output=logs/phase_a_stdgate_%j.out
#SBATCH --error=logs/phase_a_stdgate_%j.err

set -euo pipefail

REPO_ROOT="/anvil/scratch/x-jguo7/agent_eval/stylebench"
DECISION="$REPO_ROOT/results/phase_a/standard_diagnostic_decision.json"
cd "$REPO_ROOT"
mkdir -p logs results/phase_a

module load conda
conda activate "$CONDA_PATH""verl"
export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/verl"

test -f "$DECISION"
test "$(jq -r '.diagnosis' "$DECISION")" = "hyperparameter_artifact"
TAG="$(jq -r '.selected_configuration.tag' "$DECISION")"

python -u -m src.analyze_phase_a_gate \
    --base \
        results/phase_a/precondition/base/seed_20260802/generations.jsonl \
        results/phase_a/precondition/base/seed_20260803/generations.jsonl \
    --standard \
        "results/phase_a/standard_diagnostic_test/${TAG}/seed_20260802/generations.jsonl" \
        "results/phase_a/standard_diagnostic_test/${TAG}/seed_20260803/generations.jsonl" \
    --output results/phase_a/standard_diagnostic_test_gate.json \
    --seed 20260802 \
    --replicates 10000
