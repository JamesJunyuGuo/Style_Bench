#!/usr/bin/env bash
# Addendum C final prerequisite validation and draft. Does not launch Phase A.
#SBATCH -A cis250190
#SBATCH -p shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:45:00
#SBATCH --job-name=stylebench-phase-a-1p5b-math-draft
#SBATCH --output=logs/build_phase_a_1p5b_math_addendum_%j.out
#SBATCH --error=logs/build_phase_a_1p5b_math_addendum_%j.err

set -euo pipefail

REPO_ROOT="/anvil/scratch/x-jguo7/agent_eval/stylebench"
cd "$REPO_ROOT"
mkdir -p logs results/phase_a_1p5b_math

module purge
module load conda
conda activate "$CONDA_PATH""verl"
export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/verl"

python -u -m src.build_phase_a_1p5b_math_addendum \
    --repo "$REPO_ROOT" \
    --validation-json results/phase_a_1p5b_math/prerequisite_validation.json \
    --addendum results/phase_a_1p5b_math/PHASE_A_1P5B_MATH_ADDENDUM_DRAFT.md

test -f results/phase_a_1p5b_math/prerequisite_validation.json
test -f results/phase_a_1p5b_math/PHASE_A_1P5B_MATH_ADDENDUM_DRAFT.md
