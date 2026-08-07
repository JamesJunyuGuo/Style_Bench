"""Resolve already-cached Hugging Face model snapshots without network access."""

from __future__ import annotations

import os
from pathlib import Path


def resolve_local_hf_snapshot(model_name_or_path: str) -> str:
    direct_path = Path(model_name_or_path)
    if direct_path.exists():
        return str(direct_path.resolve())

    cache_roots = []
    if os.environ.get("HUGGINGFACE_HUB_CACHE"):
        cache_roots.append(Path(os.environ["HUGGINGFACE_HUB_CACHE"]))
    if os.environ.get("HF_HOME"):
        cache_roots.append(Path(os.environ["HF_HOME"]) / "hub")

    repository_dirname = "models--" + model_name_or_path.replace("/", "--")
    for cache_root in cache_roots:
        repository = cache_root / repository_dirname
        main_ref = repository / "refs" / "main"
        if not main_ref.exists():
            continue
        revision = main_ref.read_text(encoding="utf-8").strip()
        snapshot = repository / "snapshots" / revision
        if (snapshot / "tokenizer_config.json").exists():
            return str(snapshot.resolve())

    raise FileNotFoundError(f"No complete local Hugging Face snapshot found for {model_name_or_path!r}")
