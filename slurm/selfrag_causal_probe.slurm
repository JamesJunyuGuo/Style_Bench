#!/usr/bin/env bash
# Addendum L: official Self-RAG 7B inference-only causal-token reconnaissance.
# The workload is 750 short greedy generations plus a 32-item layerwise probe.
# Thirty minutes includes the one-time public-checkpoint download without an
# inflated AI-portal request; subsequent resumptions reuse both cache and JSONL.
#SBATCH -A cis250190-ai
#SBATCH -p ai
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=80G
#SBATCH --time=00:30:00
#SBATCH --job-name=stylebench-selfrag-causal
#SBATCH --output=logs/selfrag_causal_%j.out
#SBATCH --error=logs/selfrag_causal_%j.err

set -euo pipefail

echo "ERROR: superseded MMLU-only Addendum-L script; use the factual-probe job instead." >&2
exit 2

REPO_ROOT="/anvil/scratch/x-jguo7/agent_eval/stylebench"
MANIFEST="$REPO_ROOT/data/selfrag_causal_probe/manifest.json"
MANIFEST_SHA="b5a944b99554ce36f56c694615084c20245fa8f68f7511a2adbd401b9d0e0bcb"
OUTPUT_DIR="$REPO_ROOT/results/selfrag_causal_probe"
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
export TOKENIZERS_PARALLELISM=false
export HF_HOME="$MODEL_CACHE/hf_home"
export HUGGINGFACE_HUB_CACHE="$MODEL_CACHE/hub"
export TRANSFORMERS_CACHE="$MODEL_CACHE/hub"
export VLLM_CACHE_DIR="$MODEL_CACHE/vllm"
export HF_HUB_DISABLE_TELEMETRY=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export TMPDIR="/tmp/stylebench_selfrag_${USER}_${SLURM_JOB_ID}"
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT

test -f "$MANIFEST"
test "$(sha256sum "$MANIFEST" | cut -d' ' -f1)" = "$MANIFEST_SHA"

python -u -m src.selfrag_causal_probe generate \
    --manifest "$MANIFEST" \
    --output "$GENERATIONS" \
    --model-id selfrag/selfrag_llama2_7b \
    --download-dir "$MODEL_CACHE" \
    --max-tokens 64 \
    --batch-size 128 \
    --gpu-memory-utilization 0.85

test "$(wc -l < "$GENERATIONS")" -eq 750

python -u -m src.selfrag_causal_probe analyze \
    --manifest "$MANIFEST" \
    --generations "$GENERATIONS" \
    --output-dir "$OUTPUT_DIR" \
    --bootstrap-draws 10000

python -u -m src.selfrag_hidden_probe \
    --manifest "$MANIFEST" \
    --behavior-summary "$OUTPUT_DIR/summary.json" \
    --output "$OUTPUT_DIR/hidden_state_summary.json" \
    --model-id selfrag/selfrag_llama2_7b \
    --download-dir "$MODEL_CACHE" \
    --subset-size 32 \
    --batch-size 8

python - <<'PY'
import json
from pathlib import Path

root = Path("results/selfrag_causal_probe")
summary = json.loads((root / "summary.json").read_text())
hidden = json.loads((root / "hidden_state_summary.json").read_text())
assert summary["n_mmlu"] == 100
assert summary["n_generations"] == 750
assert isinstance(summary["behavioral_gate_pass"], bool)
assert hidden["subset_size"] == 32
assert hidden["behavioral_gate_pass"] == summary["behavioral_gate_pass"]
assert hidden["activation_patching_run"] == summary["behavioral_gate_pass"]
print(json.dumps({
    "validated": True,
    "behavioral_gate_pass": summary["behavioral_gate_pass"],
    "primary_contrast": summary["primary_behavioral_contrast"],
    "primary_ci95": summary["primary_bootstrap_ci95"],
    "activation_patching_run": hidden["activation_patching_run"],
}))
PY
