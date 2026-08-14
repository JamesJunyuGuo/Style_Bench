#!/usr/bin/env bash
# Addendum L repaired behavior-only probe: 2,100 short greedy generations.
# Expected H100 wall time is roughly 10-15 minutes including model download;
# 20 minutes leaves bounded startup/shutdown margin without inflating queue time.
#SBATCH -A cis250190-ai
#SBATCH -p ai
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=80G
#SBATCH --time=00:20:00
#SBATCH --job-name=stylebench-selfrag-factual
#SBATCH --output=logs/selfrag_factual_%j.out
#SBATCH --error=logs/selfrag_factual_%j.err

set -euo pipefail

REPO_ROOT="/anvil/scratch/x-jguo7/agent_eval/stylebench"
MANIFEST="$REPO_ROOT/data/selfrag_factual_probe/manifest.json"
MANIFEST_SHA="8b861786345db3adf891713d555d633fa6e6dcc1d01d2c4bba1d1d73d66a275d"
OUTPUT_DIR="$REPO_ROOT/results/selfrag_factual_probe"
GENERATIONS="$OUTPUT_DIR/all_generations.jsonl"
MODEL_CACHE="/anvil/scratch/x-jguo7/cache/selfrag"

cd "$REPO_ROOT"
mkdir -p logs "$OUTPUT_DIR" "$MODEL_CACHE"

module purge
module load modtree/gpu
module load conda
conda activate "$CONDA_PATH""verl"

unset ROCR_VISIBLE_DEVICES
unset HIP_VISIBLE_DEVICES
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/verl"
export PYTHONHASHSEED=20260809
export TOKENIZERS_PARALLELISM=false
export HF_HOME="$MODEL_CACHE/hf_home"
export HUGGINGFACE_HUB_CACHE="$MODEL_CACHE/hub"
export TRANSFORMERS_CACHE="$MODEL_CACHE/hub"
export VLLM_CACHE_DIR="$MODEL_CACHE/vllm"
export HF_HUB_DISABLE_TELEMETRY=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1
export RAY_EXPERIMENTAL_NOSET_ROCR_VISIBLE_DEVICES=1
export RAY_EXPERIMENTAL_NOSET_HIP_VISIBLE_DEVICES=1
export RAY_DISABLE_DASHBOARD=1
export TMPDIR="/tmp/stylebench_selfrag_factual_${USER}_${SLURM_JOB_ID}"
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT

test -f "$MANIFEST"
test "$(sha256sum "$MANIFEST" | cut -d' ' -f1)" = "$MANIFEST_SHA"

python -u -m src.selfrag_factual_probe generate \
    --manifest "$MANIFEST" \
    --output "$GENERATIONS" \
    --model-id selfrag/selfrag_llama2_7b \
    --download-dir "$MODEL_CACHE" \
    --max-tokens 100 \
    --batch-size 128 \
    --gpu-memory-utilization 0.85

test "$(wc -l < "$GENERATIONS")" -eq 2100

python -u -m src.selfrag_factual_probe analyze \
    --manifest "$MANIFEST" \
    --generations "$GENERATIONS" \
    --output-dir "$OUTPUT_DIR" \
    --bootstrap-draws 10000

python - <<'PY'
import json
from pathlib import Path

root = Path("results/selfrag_factual_probe")
summary = json.loads((root / "summary.json").read_text())
assert summary["n_generations"] == 2100
assert summary["manifest_expected_generations"] == 2100
assert set(summary["dataset_effects"]) == {"popqa", "pubhealth", "arc_challenge"}
assert all(summary["dataset_effects"][name]["n"] == 100 for name in summary["dataset_effects"])
assert isinstance(summary["popqa_behavioral_gate"]["pass"], bool)
assert summary["hidden_probe_authorized"] == summary["popqa_behavioral_gate"]["pass"]
print(json.dumps({
    "validated": True,
    "n_generations": summary["n_generations"],
    "popqa_gate_pass": summary["popqa_behavioral_gate"]["pass"],
    "hidden_probe_authorized": summary["hidden_probe_authorized"],
}))
PY
