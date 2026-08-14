#!/usr/bin/env bash
# Formal Addendum-M Gate 0 only. Hidden-state work is a separate after-gate stage.
# Runtime basis: completed 7B/2,100-generation factual probe took roughly 10-15
# minutes; these models are smaller, while exact teacher-forced scoring adds one
# forward pass per request. Twenty minutes covers the worst-case 1.5B fallback.
#SBATCH -A cis250190-ai
#SBATCH -p ai
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:20:00
#SBATCH --job-name=controller-p0-gate0
#SBATCH --output=logs/controller_p0_gate0_%j.out
#SBATCH --error=logs/controller_p0_gate0_%j.err

set -euo pipefail

REPO_ROOT="/anvil/scratch/x-jguo7/agent_eval/stylebench"
MANIFEST="$REPO_ROOT/data/controller_probe_phase0/manifest.json"
MANIFEST_SHA="6585a30a3ed0081fb6eca88306ddaf3d31196c21ffe99f4c2d7bca436f0d1a44"
OUTPUT_DIR="$REPO_ROOT/results/controller_probe_phase0"
MODEL_05="/anvil/scratch/x-jguo7/cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775"
MODEL_15="/anvil/scratch/x-jguo7/cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B-Instruct/snapshots/989aa7980e4cf806f80c7fef2b1adb7bc71aa306"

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
export TMPDIR="/tmp/controller_p0_gate0_${USER}_${SLURM_JOB_ID}"
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT

test "$(sha256sum "$MANIFEST" | cut -d' ' -f1)" = "$MANIFEST_SHA"
test -f "$MODEL_05/config.json"
test -f "$MODEL_15/config.json"

python -u -m src.controller_probe gate0 \
  --manifest "$MANIFEST" \
  --manifest-sha "$MANIFEST_SHA" \
  --output-dir "$OUTPUT_DIR" \
  --primary-model-path "$MODEL_05" \
  --fallback-model-path "$MODEL_15" \
  --batch-size 32 \
  --bootstrap-draws 10000 \
  --defer-logprob

python - "$OUTPUT_DIR/gate0_summary.json" "$OUTPUT_DIR/rows.jsonl" <<'PY'
import json
import sys

summary = json.load(open(sys.argv[1], encoding="utf-8"))
rows = [json.loads(line) for line in open(sys.argv[2], encoding="utf-8") if line.strip()]
assert summary["manifest_sha256"] == "6585a30a3ed0081fb6eca88306ddaf3d31196c21ffe99f4c2d7bca436f0d1a44"
assert len({row["model_id"] for row in rows}) == len(summary["models"])
assert len({"|".join(str(row[key]) for key in ("model_id", "item_id", "side", "serialization", "demonstration_order", "stage", "intervention")) for row in rows}) == len(rows)
expected_rows = 3072 * len(summary["models"])
assert len(rows) == expected_rows, (len(rows), expected_rows)
print(json.dumps({
    "validated": True,
    "rows": len(rows),
    "status": summary["status"],
    "selected_model": summary["selected_model"],
    "hidden_analysis_authorized": summary["hidden_analysis_authorized"],
}))
PY
