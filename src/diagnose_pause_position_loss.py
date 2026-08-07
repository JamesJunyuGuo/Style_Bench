#!/usr/bin/env python3
"""Split final-checkpoint teacher-forced NLL at pause and non-pause targets."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


def stable_sample(rows: list[dict[str, Any]], *, count: int, seed: int) -> list[dict[str, Any]]:
    if count <= 0:
        raise ValueError("count must be positive")
    if count > len(rows):
        raise ValueError(f"requested {count} rows from only {len(rows)}")
    return sorted(
        rows,
        key=lambda row: hashlib.sha256(
            f"{seed}:{row['problem_id']}".encode("utf-8")
        ).digest(),
    )[:count]


def assistant_targets(tokenizer, messages: list[dict[str, str]]) -> tuple[list[int], int]:
    if len(messages) != 2 or [row["role"] for row in messages] != ["user", "assistant"]:
        raise ValueError("expected exactly one user message followed by one assistant message")
    full_ids = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=False
    )
    prompt_ids = tokenizer.apply_chat_template(
        messages[:1], tokenize=True, add_generation_prompt=True
    )
    if full_ids[: len(prompt_ids)] != prompt_ids:
        raise ValueError("chat-template prompt is not an exact prefix of the training sequence")
    if len(full_ids) <= len(prompt_ids):
        raise ValueError("assistant response has no supervised targets")
    return full_ids, len(prompt_ids)


def diagnose(
    *,
    model_path: Path,
    train_data: Path,
    output: Path,
    max_samples: int,
    sample_seed: int,
    expected_pause_budget: int,
    logits_chunk_size: int,
) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("pause-position loss diagnosis requires CUDA")
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    pause_id = tokenizer.convert_tokens_to_ids("<pause>")
    if tokenizer("<pause>", add_special_tokens=False)["input_ids"] != [pause_id]:
        raise ValueError("<pause> must be exactly one token")

    dataframe = pd.read_parquet(train_data, columns=["problem_id", "messages", "pause_budget"])
    rows = dataframe.to_dict(orient="records")
    selected = stable_sample(rows, count=max_samples, seed=sample_seed)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
    ).to("cuda")
    model.eval()

    sums = {"pause": 0.0, "non_pause": 0.0}
    counts = {"pause": 0, "non_pause": 0}
    per_sample_pause_counts: list[int] = []
    with torch.inference_mode():
        for row in selected:
            if int(row["pause_budget"]) != expected_pause_budget:
                raise ValueError(
                    f"{row['problem_id']}: pause_budget={row['pause_budget']} "
                    f"!= {expected_pause_budget}"
                )
            messages = list(row["messages"])
            full_ids, target_start = assistant_targets(tokenizer, messages)
            input_ids = torch.tensor(full_ids, dtype=torch.long, device="cuda").unsqueeze(0)
            hidden = model.model(
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                use_cache=False,
                return_dict=True,
            ).last_hidden_state[0, target_start - 1 : -1]
            targets = input_ids[0, target_start:]
            if hidden.shape[0] != targets.shape[0]:
                raise AssertionError("shifted hidden-state and target lengths differ")
            pause_mask = targets.eq(pause_id)
            observed_pauses = int(pause_mask.sum().item())
            if observed_pauses != expected_pause_budget:
                raise ValueError(
                    f"{row['problem_id']}: supervised pause targets={observed_pauses} "
                    f"!= {expected_pause_budget}"
                )
            per_sample_pause_counts.append(observed_pauses)
            for start in range(0, targets.numel(), logits_chunk_size):
                end = min(start + logits_chunk_size, targets.numel())
                logits = model.lm_head(hidden[start:end]).float()
                losses = F.cross_entropy(logits, targets[start:end], reduction="none")
                chunk_pause = pause_mask[start:end]
                for name, mask in (("pause", chunk_pause), ("non_pause", ~chunk_pause)):
                    sums[name] += float(losses[mask].sum().item())
                    counts[name] += int(mask.sum().item())
            del input_ids, hidden, targets

    payload = {
        "schema_version": 1,
        "diagnostic": "final_checkpoint_teacher_forced_training_example_nll",
        "model_path": str(model_path.resolve()),
        "train_data": str(train_data.resolve()),
        "sample_seed": sample_seed,
        "sample_count": len(selected),
        "sample_problem_id_sha256": hashlib.sha256(
            "\n".join(row["problem_id"] for row in selected).encode("utf-8")
        ).hexdigest(),
        "expected_pause_budget": expected_pause_budget,
        "observed_pause_targets_per_sample_min": min(per_sample_pause_counts),
        "observed_pause_targets_per_sample_max": max(per_sample_pause_counts),
        "pause_target_count": counts["pause"],
        "non_pause_target_count": counts["non_pause"],
        "pause_mean_nll": sums["pause"] / counts["pause"],
        "non_pause_mean_nll": sums["non_pause"] / counts["non_pause"],
        "note": (
            "This is a final-checkpoint split on a deterministic sample of training examples; "
            "it is not an online per-step training-loss curve."
        ),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    os.replace(temporary, output)
    print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--train-data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-samples", type=int, default=64)
    parser.add_argument("--sample-seed", type=int, default=20260802)
    parser.add_argument("--expected-pause-budget", type=int, required=True)
    parser.add_argument("--logits-chunk-size", type=int, default=128)
    args = parser.parse_args()
    diagnose(
        model_path=args.model_path,
        train_data=args.train_data,
        output=args.output,
        max_samples=args.max_samples,
        sample_seed=args.sample_seed,
        expected_pause_budget=args.expected_pause_budget,
        logits_chunk_size=args.logits_chunk_size,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
