#!/usr/bin/env bash
# Non-scientific H100 smoke: 12 paired items, tokenizer/model load, greedy output,
# teacher-forced logprob, fallback wiring, and consolidated resume file.
#SBATCH -A cis250190-ai
#SBATCH -p ai
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=00:05:00
#SBATCH --job-name=controller-p0-smoke
#SBATCH --output=logs/controller_p0_smoke_%j.out
#SBATCH --error=logs/controller_p0_smoke_%j.err

set -euo pipefail

REPO_ROOT="/anvil/scratch/x-jguo7/agent_eval/stylebench"
MANIFEST="$REPO_ROOT/data/controller_probe_phase0/smoke_manifest.json"
MANIFEST_SHA="9b217e8089320f9ec7fd7016f0524d31891a7fb53b71a6d91171c9256ba2c9dd"
OUTPUT_DIR="$REPO_ROOT/results/controller_probe_phase0_smoke_v2"
MODEL_05="$REPO_ROOT/../../cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775"
MODEL_15="$REPO_ROOT/../../cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B-Instruct/snapshots/989aa7980e4cf806f80c7fef2b1adb7bc71aa306"

cd "$REPO_ROOT"
mkdir -p logs "$OUTPUT_DIR"

module purge
module load modtree/gpu
module load conda
conda activate "$CONDA_PATH""verl"

unset ROCR_VISIBLE_DEVICES
unset HIP_VISIBLE_DEVICES
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="$REPO_ROOT"
export PYTHONHASHSEED=20260813
export TOKENIZERS_PARALLELISM=false
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
export TMPDIR="/tmp/controller_p0_smoke_${USER}_${SLURM_JOB_ID}"
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT

test "$(sha256sum "$MANIFEST" | cut -d' ' -f1)" = "$MANIFEST_SHA"
test -f "$MODEL_05/config.json"
test -f "$MODEL_15/config.json"

START_SECONDS="$SECONDS"
python -u -m src.controller_probe gate0 \
  --manifest "$MANIFEST" \
  --manifest-sha "$MANIFEST_SHA" \
  --output-dir "$OUTPUT_DIR" \
  --primary-model-path "$MODEL_05" \
  --fallback-model-path "$MODEL_15" \
  --batch-size 16 \
  --bootstrap-draws 200
ELAPSED_SECONDS="$((SECONDS - START_SECONDS))"

test -f "$OUTPUT_DIR/gate0_summary.json"
test -f "$OUTPUT_DIR/rows.jsonl"
python - "$OUTPUT_DIR/gate0_summary.json" "$ELAPSED_SECONDS" <<'PY'
import json
import sys

summary = json.load(open(sys.argv[1], encoding="utf-8"))
print(json.dumps({
    "smoke_only": True,
    "elapsed_seconds": int(sys.argv[2]),
    "status": summary["status"],
    "models_loaded": list(summary["models"]),
}))
PY
