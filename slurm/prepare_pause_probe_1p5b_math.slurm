#!/usr/bin/env bash
# Addendum C: CPU-only fixed 1.5B/MATH pause-emission probe split.
#SBATCH -A cis250190
#SBATCH -p shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:15:00
#SBATCH --job-name=stylebench-probe-1p5b-math-data
#SBATCH --output=logs/prepare_pause_probe_1p5b_math_%j.out
#SBATCH --error=logs/prepare_pause_probe_1p5b_math_%j.err

set -euo pipefail

REPO_ROOT="/anvil/scratch/x-jguo7/agent_eval/stylebench"
cd "$REPO_ROOT"
mkdir -p logs data/pause_probe_1p5b_math

module purge
module load conda
conda activate "$CONDA_PATH""verl"
export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/verl"

python -u -m src.prepare_pause_probe_data \
    --input data/stage1_math_full/retained_traces.jsonl \
    --output-dir data/pause_probe_1p5b_math \
    --train-count 256 \
    --eval-count 64 \
    --seed 20260802 \
    --training-k 8

test "$(wc -l < data/pause_probe_1p5b_math/emission_eval.jsonl)" -eq 64
test -f data/pause_probe_1p5b_math/train_pause_uniform_k8.parquet
test -f data/pause_probe_1p5b_math/manifest.json
