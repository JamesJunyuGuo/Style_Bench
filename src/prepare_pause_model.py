#!/usr/bin/env python3
"""Create a local Qwen checkpoint with one mean-initialized <pause> token."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def initialize_pause_embedding_rows(model, *, pause_token_id: int, existing_vocab_size: int) -> None:
    """Set the new input/output row to the exact pre-extension matrix mean."""

    input_embedding = model.get_input_embeddings()
    output_embedding = model.get_output_embeddings()
    if not 0 <= pause_token_id < input_embedding.weight.shape[0]:
        raise ValueError("pause_token_id is outside the resized input embedding")
    if not 0 < existing_vocab_size <= input_embedding.weight.shape[0]:
        raise ValueError("existing_vocab_size is invalid")

    with torch.no_grad():
        input_mean = input_embedding.weight[:existing_vocab_size].float().mean(dim=0)
        input_embedding.weight[pause_token_id].copy_(input_mean.to(input_embedding.weight.dtype))
        if output_embedding is not input_embedding:
            if pause_token_id >= output_embedding.weight.shape[0]:
                raise ValueError("pause_token_id is outside the resized output embedding")
            output_mean = output_embedding.weight[:existing_vocab_size].float().mean(dim=0)
            output_embedding.weight[pause_token_id].copy_(output_mean.to(output_embedding.weight.dtype))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--pause-token", default="<pause>")
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        device_map={"": "cuda:0"},
    )
    existing_vocab_size = model.get_input_embeddings().weight.shape[0]
    added = tokenizer.add_special_tokens({"additional_special_tokens": [args.pause_token]})
    if added != 1:
        raise ValueError(f"Expected to add exactly one token, tokenizer reported {added}")
    target_vocab_size = max(existing_vocab_size, len(tokenizer))
    try:
        model.resize_token_embeddings(target_vocab_size, mean_resizing=False)
    except TypeError:
        model.resize_token_embeddings(target_vocab_size)
    pause_token_id = tokenizer.convert_tokens_to_ids(args.pause_token)
    initialize_pause_embedding_rows(
        model,
        pause_token_id=pause_token_id,
        existing_vocab_size=existing_vocab_size,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output_dir, safe_serialization=True, max_shard_size="4GB")
    tokenizer.save_pretrained(args.output_dir)
    (args.output_dir / "pause_initialization.json").write_text(
        json.dumps(
            {
                "source_model": args.model,
                "pause_token": args.pause_token,
                "pause_token_id": pause_token_id,
                "existing_vocab_size": existing_vocab_size,
                "saved_vocab_size": model.get_input_embeddings().weight.shape[0],
                "initialization": "exact mean of the pre-extension embedding matrix",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
