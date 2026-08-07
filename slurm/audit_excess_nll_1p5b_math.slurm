#!/usr/bin/env bash
# Addendum C: CPU audit of 1.5B-minus-14B excess NLL and boxed-answer effects.
#SBATCH -A cis250190
#SBATCH -p shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:45:00
#SBATCH --job-name=stylebench-excess-1p5b-math-audit
#SBATCH --output=logs/audit_excess_nll_1p5b_math_%j.out
#SBATCH --error=logs/audit_excess_nll_1p5b_math_%j.err

set -euo pipefail

REPO_ROOT="/anvil/scratch/x-jguo7/agent_eval/stylebench"
cd "$REPO_ROOT"
mkdir -p logs results/phase_a_1p5b_math

module purge
module load conda
conda activate "$CONDA_PATH""verl"
export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/verl"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

python -u -m src.audit_excess_nll_math \
    --traces data/stage1_math_full/retained_traces.jsonl \
    --signals data/stage1b_signals_qwen25_1p5b_math/signals_qwen25_1p5b_math.jsonl \
    --student-tokenizer checkpoints/setting_scan/base_1p5b_mean_initialized \
    --reference-tokenizer Qwen/Qwen2.5-14B-Instruct \
    --output-json results/phase_a_1p5b_math/excess_nll_sign_audit.json \
    --output-report results/phase_a_1p5b_math/excess_nll_sign_audit.md

test -f results/phase_a_1p5b_math/excess_nll_sign_audit.json
test -f results/phase_a_1p5b_math/excess_nll_sign_audit.md
