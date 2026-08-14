#!/usr/bin/env bash
# Addendum-N formal Gate 0-R: 1,920 dev requests/model, three frozen models.
# Wall time basis: smoke 19897424 took 2m09s for 240 rows. Removing roughly 22s
# of model load and scaling the remaining throughput by 24 gives about 43m;
# 1.5x safety plus a small shutdown allowance gives the declared 1h10m limit.
#SBATCH -A cis250190-ai
#SBATCH -p ai
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:10:00
#SBATCH --job-name=controller-g0r-formal
#SBATCH --output=logs/controller_gate0r_formal_%j.out
#SBATCH --error=logs/controller_gate0r_formal_%j.err

set -euo pipefail

REPO_ROOT="/anvil/scratch/x-jguo7/agent_eval/stylebench"
MANIFEST="$REPO_ROOT/data/controller_probe_gate0r/manifest.json"
MANIFEST_SHA="eecc513e9f6f4956dc73d6bb6d93df46702ae6003f4a7a98af1c97c6ece9f515"
OUTPUT_DIR="$REPO_ROOT/results/controller_probe_gate0r"
MODEL_15="/anvil/scratch/x-jguo7/cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B-Instruct/snapshots/989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
MODEL_3="/anvil/scratch/x-jguo7/cache/huggingface/hub/models--Qwen--Qwen2.5-3B-Instruct/snapshots/aa8e72537993ba99e69dfaafa59ed015b17504d1"
MODEL_7="/anvil/scratch/x-jguo7/cache/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28"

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
export PYTHONHASHSEED=20260814
export TOKENIZERS_PARALLELISM=false
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
export TMPDIR="/tmp/controller_gate0r_formal_${USER}_${SLURM_JOB_ID}"
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT

test "$(sha256sum "$MANIFEST" | cut -d' ' -f1)" = "$MANIFEST_SHA"
for model in "$MODEL_15" "$MODEL_3" "$MODEL_7"; do
    test -f "$model/config.json"
    test -f "$model/tokenizer.json"
done
test -f "$MODEL_7/model.safetensors.index.json"
for shard in 1 2 3 4; do
    shard_name=$(printf 'model-%05d-of-00004.safetensors' "$shard")
    test -f "$MODEL_7/$shard_name"
done

python -u -m src.controller_probe_repair run \
    --manifest "$MANIFEST" \
    --manifest-sha "$MANIFEST_SHA" \
    --output-dir "$OUTPUT_DIR" \
    --model "Qwen/Qwen2.5-1.5B-Instruct=$MODEL_15" \
    --model "Qwen/Qwen2.5-3B-Instruct=$MODEL_3" \
    --model "Qwen/Qwen2.5-7B-Instruct=$MODEL_7" \
    --split dev \
    --batch-size 16 \
    --max-new-tokens 32 \
    --bootstrap-draws 10000 \
    --seed 20260814 \
    --expected-total 5760

python - "$OUTPUT_DIR/summary.json" "$OUTPUT_DIR/rows.jsonl" <<'PY'
import json
import sys

summary = json.load(open(sys.argv[1], encoding="utf-8"))
rows = [json.loads(line) for line in open(sys.argv[2], encoding="utf-8") if line.strip()]
assert summary["manifest_sha256"] == "eecc513e9f6f4956dc73d6bb6d93df46702ae6003f4a7a98af1c97c6ece9f515"
assert summary["n_rows"] == summary["expected_rows"] == 5760
assert summary["model_order"] == [
    "Qwen/Qwen2.5-1.5B-Instruct",
    "Qwen/Qwen2.5-3B-Instruct",
    "Qwen/Qwen2.5-7B-Instruct",
]
keys = {
    "|".join(str(row[field]) for field in (
        "model_id", "item_id", "side", "serialization",
        "demonstration_order", "stage", "intervention"
    ))
    for row in rows
}
assert len(rows) == len(keys) == 5760
assert all(row["assistant_prefix_token_ids"] for row in rows)
assert all(row["correct_logprob"] is not None for row in rows)
assert all(
    row["counterfactual_logprob"] is None
    if row["cell"] == "format_copy"
    else row["counterfactual_logprob"] is not None
    for row in rows
)
assert summary["hidden_analysis_authorized"] == (summary["selected_model"] is not None)
print({
    "validated": True,
    "rows": len(rows),
    "status": summary["status"],
    "selected_model": summary["selected_model"],
})
PY
