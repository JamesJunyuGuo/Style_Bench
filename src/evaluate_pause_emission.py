#!/usr/bin/env python3
"""Greedy emission-only evaluation for a trained pause probe."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessorList

from src.pause_probe import (
    ConsecutivePauseCapLogitsProcessor,
    compute_emission_metrics,
    is_reliable_emission,
)
from src.stage1_smoke import split_and_merge_steps


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _write_jsonl_atomic(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(temporary, path)


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def evaluate(
    *,
    model_path: Path,
    input_path: Path,
    output_dir: Path,
    pause_token_weight: float,
    training_k: int,
    batch_size: int,
    max_new_tokens: int,
    training_seed: int,
    data_split_seed: int,
) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("Pause emission evaluation requires a CUDA GPU")
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    pause_token_id = tokenizer.convert_tokens_to_ids("<pause>")
    if pause_token_id == tokenizer.unk_token_id or "<pause>" not in tokenizer.get_vocab():
        raise ValueError("Checkpoint tokenizer does not contain <pause>")
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
    ).to("cuda")
    model.eval()

    rows = _read_jsonl(input_path)
    records: list[dict[str, Any]] = []
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        prompts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": row["question"]}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for row in batch
        ]
        encoded = tokenizer(prompts, return_tensors="pt", padding=True).to("cuda")
        cap = ConsecutivePauseCapLogitsProcessor(pause_token_id=pause_token_id, max_consecutive=32)
        with torch.inference_mode():
            generated = model.generate(
                **encoded,
                do_sample=False,
                max_new_tokens=max_new_tokens,
                logits_processor=LogitsProcessorList([cap]),
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        continuation = generated[:, encoded["input_ids"].shape[1] :].cpu()
        if len(cap.cap_activated) != len(batch):
            raise RuntimeError("Pause cap did not record every generated sample")
        for row, token_ids, cap_activated in zip(batch, continuation, cap.cap_activated):
            ids = token_ids.tolist()
            if tokenizer.pad_token_id is not None:
                while ids and ids[-1] == tokenizer.pad_token_id:
                    ids.pop()
            pause_count = sum(token_id == pause_token_id for token_id in ids)
            non_pause_ids = [token_id for token_id in ids if token_id != pause_token_id]
            raw_text = tokenizer.decode(ids, skip_special_tokens=False)
            text_without_pauses = tokenizer.decode(non_pause_ids, skip_special_tokens=True).strip()
            steps, _, _, raw_step_count, merged_fragment_count = split_and_merge_steps(text_without_pauses)
            step_count = len(steps)
            records.append(
                {
                    "problem_id": row["problem_id"],
                    "question": row["question"],
                    "gold_answer": row.get("gold_answer"),
                    "pause_token_weight": pause_token_weight,
                    "training_k": training_k,
                    "training_seed": training_seed,
                    "data_split_seed": data_split_seed,
                    "raw_generation_text": raw_text,
                    "generation_without_pauses": text_without_pauses,
                    "generated_token_count": len(ids),
                    "pause_count": pause_count,
                    "step_count": step_count,
                    "pause_tokens_per_step": pause_count / step_count if step_count else None,
                    "raw_step_count": raw_step_count,
                    "merged_fragment_count": merged_fragment_count,
                    "generated_steps": steps,
                    "cap_activated": bool(cap_activated),
                }
            )

    metrics = compute_emission_metrics(records, training_k=training_k)
    reliable = is_reliable_emission(metrics)
    summary = {
        "model_path": str(model_path.resolve()),
        "input": str(input_path.resolve()),
        "pause_token_weight": pause_token_weight,
        "training_seed": training_seed,
        "data_split_seed": data_split_seed,
        "generation_mode": "greedy",
        **metrics,
        "reliability_thresholds": {
            "min_sample_emission_rate": 0.95,
            "mean_to_training_k_ratio_interval": [0.75, 1.25],
            "required_cap_activated_samples": 0,
        },
        "reliable_emission": reliable,
        "accuracy_computed": False,
        "generations_file": str((output_dir / "generations.jsonl").resolve()),
    }
    _write_jsonl_atomic(output_dir / "generations.jsonl", records)
    _write_json_atomic(output_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--pause-token-weight", type=float, required=True)
    parser.add_argument("--training-k", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--training-seed", type=int, default=20260802)
    parser.add_argument("--data-split-seed", type=int, default=20260802)
    args = parser.parse_args()
    evaluate(
        model_path=args.model_path,
        input_path=args.input,
        output_dir=args.output_dir,
        pause_token_weight=args.pause_token_weight,
        training_k=args.training_k,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        training_seed=args.training_seed,
        data_split_seed=args.data_split_seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
