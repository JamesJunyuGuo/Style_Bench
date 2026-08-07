#!/usr/bin/env bash
# CPU-only paired bootstrap after all four precondition array tasks finish.
#SBATCH -A cis250190
#SBATCH -p shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --job-name=stylebench-a-gate1
#SBATCH --output=logs/phase_a_gate1_%j.out
#SBATCH --error=logs/phase_a_gate1_%j.err

set -euo pipefail

REPO_ROOT="/anvil/scratch/x-jguo7/agent_eval/stylebench"
cd "$REPO_ROOT"
mkdir -p logs results/phase_a

module load conda
conda activate "$CONDA_PATH""verl"
export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/verl"

python -u -m src.analyze_phase_a_gate \
    --base \
        results/phase_a/precondition/base/seed_20260802/generations.jsonl \
        results/phase_a/precondition/base/seed_20260803/generations.jsonl \
    --standard \
        results/phase_a/precondition/standard/seed_20260802/generations.jsonl \
        results/phase_a/precondition/standard/seed_20260803/generations.jsonl \
    --output results/phase_a/precondition_gate.json \
    --seed 20260802 \
    --replicates 10000
