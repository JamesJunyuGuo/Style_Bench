#!/usr/bin/env bash
# Complete only the pinned Qwen2.5-7B-Instruct metadata in the existing cache.
# This is a lightweight shared-CPU preparation job, not model inference.
#SBATCH -A cis250190
#SBATCH -p shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --job-name=controller-g0r-7b-prep
#SBATCH --output=logs/controller_gate0r_7b_prep_%j.out
#SBATCH --error=logs/controller_gate0r_7b_prep_%j.err

set -euo pipefail

REPO_ROOT="/anvil/scratch/x-jguo7/agent_eval/stylebench"
CACHE_ROOT="/anvil/scratch/x-jguo7/cache/huggingface"
REVISION="a09a35458c702b33eeacc393d103063234e8bc28"
SNAPSHOT="$CACHE_ROOT/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/$REVISION"

cd "$REPO_ROOT"
mkdir -p logs

module purge
module load conda
conda activate "$CONDA_PATH""verl"

export HF_HOME="$CACHE_ROOT"
export HF_HUB_CACHE="$CACHE_ROOT/hub"
export TRANSFORMERS_CACHE="$CACHE_ROOT/hub"
export HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false
export TMPDIR="/tmp/controller_gate0r_7b_prep_${USER}_${SLURM_JOB_ID}"
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT

python -u - "$SNAPSHOT" "$REVISION" <<'PY'
import sys
from pathlib import Path

from huggingface_hub import snapshot_download
from transformers import AutoConfig, AutoTokenizer

snapshot = Path(sys.argv[1])
revision = sys.argv[2]
resolved = Path(
    snapshot_download(
        repo_id="Qwen/Qwen2.5-7B-Instruct",
        revision=revision,
        cache_dir="/anvil/scratch/x-jguo7/cache/huggingface/hub",
        allow_patterns=["*.json", "*.txt", "*.jinja"],
    )
).resolve()
assert resolved == snapshot.resolve(), (resolved, snapshot)
required = [
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "model.safetensors.index.json",
    "model-00001-of-00004.safetensors",
    "model-00002-of-00004.safetensors",
    "model-00003-of-00004.safetensors",
    "model-00004-of-00004.safetensors",
]
missing = [name for name in required if not (snapshot / name).is_file()]
assert not missing, missing
AutoConfig.from_pretrained(snapshot, local_files_only=True)
tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, use_fast=True)
assert all(len(tokenizer.encode(" " + symbol, add_special_tokens=False)) == 1 for symbol in "ABCDEFGH")
print({"validated": True, "snapshot": str(snapshot), "revision": revision, "required_files": len(required)})
PY
