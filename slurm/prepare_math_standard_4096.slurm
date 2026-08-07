#!/usr/bin/env bash
# Addendum C: materialize standard-SFT data with all 6434 MATH teacher traces.
#SBATCH -A cis250190
#SBATCH -p shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:15:00
#SBATCH --job-name=stylebench-math-standard4096-data
#SBATCH --output=logs/prepare_math_standard_4096_%j.out
#SBATCH --error=logs/prepare_math_standard_4096_%j.err

set -euo pipefail

REPO_ROOT="/anvil/scratch/x-jguo7/agent_eval/stylebench"
cd "$REPO_ROOT"
mkdir -p logs data/phase_a_1p5b_math

module purge
module load conda
conda activate "$CONDA_PATH""verl"
export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/verl"

python -u -m src.prepare_math_standard_4096 \
    --traces data/stage1_math_full/retained_traces.jsonl \
    --output data/phase_a_1p5b_math/train_standard_4096.parquet \
    --manifest data/phase_a_1p5b_math/train_standard_4096_manifest.json

test -f data/phase_a_1p5b_math/train_standard_4096.parquet
test -f data/phase_a_1p5b_math/train_standard_4096_manifest.json
