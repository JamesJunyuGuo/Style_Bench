#!/usr/bin/env python3
"""Generate and score one Phase A checkpoint on a frozen GSM8K split."""

from __future__ import annotations

import argparse
import json
import os
import random
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessorList

from src.pause_probe import ConsecutivePauseCapLogitsProcessor
from src.stage1_smoke import extract_answer, gold_number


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
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    os.replace(temporary, path)


def classify_gsm8k_output(text: str, gold: str, *, truncated: bool) -> dict[str, Any]:
    raw, parsed, parse_method = extract_answer(text)
    expected = gold_number(gold)
    if truncated:
        outcome = "truncated"
    elif parsed is None:
        outcome = "unparseable"
    elif parsed == expected:
        outcome = "correct"
    else:
        outcome = "wrong"
    return {
        "outcome": outcome,
        "raw_extracted_answer": raw,
        "parsed_answer": parsed,
        "gold_number": expected,
        "parse_method": parse_method,
    }


def _json_safe(value: Any) -> Any:
    if isinstance(value, Decimal):
        return str(value)
    return value


def evaluate(
    *,
    model_path: Path,
    input_path: Path,
    output_dir: Path,
    arm: str,
    run_seed: int,
    samples_per_problem: int,
    temperature: float,
    batch_size: int,
    max_new_tokens: int,
) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("Phase A generation requires a CUDA GPU")
    if samples_per_problem < 1 or temperature <= 0 or batch_size < 1:
        raise ValueError("invalid generation configuration")
    random.seed(run_seed)
    np.random.seed(run_seed)
    torch.manual_seed(run_seed)
    torch.cuda.manual_seed_all(run_seed)

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    if "<pause>" not in tokenizer.get_vocab():
        raise ValueError("every Phase A tokenizer must contain <pause>")
    pause_token_id = tokenizer.convert_tokens_to_ids("<pause>")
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
        cap = ConsecutivePauseCapLogitsProcessor(pause_token_id, max_consecutive=32)
        with torch.inference_mode():
            generated = model.generate(
                **encoded,
                do_sample=True,
                temperature=temperature,
                top_p=1.0,
                num_return_sequences=samples_per_problem,
                max_new_tokens=max_new_tokens,
                logits_processor=LogitsProcessorList([cap]),
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        continuations = generated[:, encoded["input_ids"].shape[1] :].cpu()
        expanded = [row for row in batch for _ in range(samples_per_problem)]
        if len(cap.cap_activated) != len(expanded):
            raise RuntimeError("pause cap did not track all return sequences")
        for flat_index, (row, token_ids, cap_activated) in enumerate(
            zip(expanded, continuations, cap.cap_activated)
        ):
            ids_with_padding = token_ids.tolist()
            ended = tokenizer.eos_token_id in ids_with_padding
            ids = list(ids_with_padding)
            while ids and ids[-1] == tokenizer.pad_token_id:
                ids.pop()
            truncated = len(ids_with_padding) >= max_new_tokens and not ended
            pause_count = sum(token_id == pause_token_id for token_id in ids)
            non_pause_ids = [token_id for token_id in ids if token_id != pause_token_id]
            raw_text = tokenizer.decode(ids, skip_special_tokens=False)
            clean_text = tokenizer.decode(non_pause_ids, skip_special_tokens=True).strip()
            classification = classify_gsm8k_output(
                clean_text, row["gold_answer"], truncated=truncated
            )
            sample_index = flat_index % samples_per_problem
            records.append(
                {
                    "problem_id": row["problem_id"],
                    "arm": arm,
                    "run_seed": run_seed,
                    "sample_index": sample_index,
                    "question": row["question"],
                    "gold_answer": row["gold_answer"],
                    "raw_generation_text": raw_text,
                    "generation_without_pauses": clean_text,
                    "generated_token_count": len(ids),
                    "pause_count": pause_count,
                    "non_pause_token_count": len(non_pause_ids),
                    "cap_activated": bool(cap_activated),
                    **{key: _json_safe(value) for key, value in classification.items()},
                }
            )

    outcome_counts = {
        outcome: sum(record["outcome"] == outcome for record in records)
        for outcome in ("correct", "wrong", "unparseable", "truncated")
    }
    summary = {
        "schema_version": 1,
        "model_path": str(model_path.resolve()),
        "input": str(input_path.resolve()),
        "arm": arm,
        "run_seed": run_seed,
        "problem_count": len(rows),
        "samples_per_problem": samples_per_problem,
        "sample_count": len(records),
        "temperature": temperature,
        "top_p": 1.0,
        "max_new_tokens": max_new_tokens,
        "max_consecutive_pause": 32,
        "outcome_counts": outcome_counts,
        "accuracy": outcome_counts["correct"] / len(records),
        "cap_activated_samples": sum(record["cap_activated"] for record in records),
        "pause_emission_rate": sum(record["pause_count"] > 0 for record in records)
        / len(records),
        "mean_pause_count": sum(record["pause_count"] for record in records) / len(records),
        "generations_file": str((output_dir / "generations.jsonl").resolve()),
    }
    _write_jsonl_atomic(output_dir / "generations.jsonl", records)
    _write_json_atomic(output_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--run-seed", type=int, required=True)
    parser.add_argument("--samples-per-problem", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    args = parser.parse_args()
    evaluate(
        model_path=args.model_path,
        input_path=args.input,
        output_dir=args.output_dir,
        arm=args.arm,
        run_seed=args.run_seed,
        samples_per_problem=args.samples_per_problem,
        temperature=args.temperature,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
