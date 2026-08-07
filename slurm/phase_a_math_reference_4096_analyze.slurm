#!/usr/bin/env bash
# Addendum C: analyze/consolidate the 4096 1.5B/MATH reference runs.
#SBATCH -A cis250190
#SBATCH -p shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --job-name=stylebench-1p5b-math-ref4096-analysis
#SBATCH --output=logs/phase_a_math_reference_4096_analysis_%j.out
#SBATCH --error=logs/phase_a_math_reference_4096_analysis_%j.err

set -euo pipefail

REPO_ROOT="/anvil/scratch/x-jguo7/agent_eval/stylebench"
RESULT_ROOT="$REPO_ROOT/results/phase_a_1p5b_math/reference_mt4096"
cd "$REPO_ROOT"
mkdir -p logs "$RESULT_ROOT"

module purge
module load conda
conda activate "$CONDA_PATH""verl"
export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/verl"

python -u -m src.analyze_phase_a_math_reference \
    --repo "$REPO_ROOT" \
    --result-root "$RESULT_ROOT" \
    --output-json results/phase_a_1p5b_math/reference_mt4096.json \
    --output-report results/phase_a_1p5b_math/reference_mt4096.md \
    --all-generations "$RESULT_ROOT/all_generations.jsonl" \
    --prune-run-generations

test -f results/phase_a_1p5b_math/reference_mt4096.json
test -f results/phase_a_1p5b_math/reference_mt4096.md
