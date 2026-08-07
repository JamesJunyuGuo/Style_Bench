#!/usr/bin/env python3
"""Evaluate Addendum-A base/standard checkpoints on frozen GSM8K or full-level MATH."""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import random
from concurrent.futures import ProcessPoolExecutor, as_completed
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessorList

from src.evaluate_phase_a_gsm8k import classify_gsm8k_output
from src.math_utils import grade_math_output_worker
from src.pause_probe import ConsecutivePauseCapLogitsProcessor


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl_atomic(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(temporary, path)


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    os.replace(temporary, path)


def classify_math_grade(grade: dict[str, Any] | None, *, truncated: bool) -> str:
    if truncated:
        return "truncated"
    assert grade is not None
    if grade["is_correct"]:
        return "correct"
    if not grade["parsed"]:
        return "unparseable"
    return "wrong"


def json_safe(value: Any) -> Any:
    return str(value) if isinstance(value, Decimal) else value


def grade_math_records(records: list[dict[str, Any]], workers: int) -> None:
    pending = [index for index, row in enumerate(records) if not row["truncated"]]
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as executor:
        futures = {
            executor.submit(
                grade_math_output_worker,
                records[index]["generation_without_pauses"],
                records[index]["gold_answer"],
            ): index
            for index in pending
        }
        for future in as_completed(futures):
            index = futures[future]
            grade = future.result(timeout=30)
            records[index].update(grade)
            records[index]["outcome"] = classify_math_grade(grade, truncated=False)
    for row in records:
        if row["truncated"]:
            row.update(
                {
                    "is_correct": False,
                    "parsed": False,
                    "extracted_answer_text": None,
                    "grade_status": "skipped_truncated",
                    "outcome": "truncated",
                }
            )


def evaluate(
    *,
    model_path: Path,
    input_path: Path,
    output_dir: Path,
    cell: str,
    arm: str,
    benchmark: str,
    run_seed: int,
    samples_per_problem: int,
    temperature: float,
    batch_size: int,
    max_new_tokens: int,
    grade_workers: int,
    training_pause_budget: int | None = None,
) -> dict[str, Any]:
    if benchmark not in {"gsm8k", "math"}:
        raise ValueError("benchmark must be gsm8k or math")
    if not torch.cuda.is_available():
        raise RuntimeError("setting-scan generation requires CUDA")
    random.seed(run_seed)
    np.random.seed(run_seed)
    torch.manual_seed(run_seed)
    torch.cuda.manual_seed_all(run_seed)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    if "<pause>" not in tokenizer.get_vocab():
        raise ValueError("setting-scan tokenizer must contain <pause>")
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

    rows = read_jsonl(input_path)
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
            raise RuntimeError("pause cap did not track every return sequence")
        for flat_index, (row, token_ids, cap_activated) in enumerate(
            zip(expanded, continuations, cap.cap_activated)
        ):
            padded_ids = token_ids.tolist()
            ended = tokenizer.eos_token_id in padded_ids
            ids = list(padded_ids)
            while ids and ids[-1] == tokenizer.pad_token_id:
                ids.pop()
            truncated = len(padded_ids) >= max_new_tokens and not ended
            pause_count = sum(token_id == pause_token_id for token_id in ids)
            non_pause_ids = [token_id for token_id in ids if token_id != pause_token_id]
            raw_text = tokenizer.decode(ids, skip_special_tokens=False)
            clean_text = tokenizer.decode(non_pause_ids, skip_special_tokens=True).strip()
            record = {
                "problem_id": row["problem_id"],
                "source_index": row.get("source_index"),
                "level": row.get("level"),
                "subject": row.get("subject"),
                "cell": cell,
                "arm": arm,
                "benchmark": benchmark,
                "run_seed": run_seed,
                "sample_index": flat_index % samples_per_problem,
                "question": row["question"],
                "gold_answer": row["gold_answer"],
                "raw_generation_text": raw_text,
                "generation_without_pauses": clean_text,
                "generated_token_count": len(ids),
                "pause_count": pause_count,
                "non_pause_token_count": len(non_pause_ids),
                "cap_activated": bool(cap_activated),
                "truncated": truncated,
            }
            if benchmark == "gsm8k":
                classification = classify_gsm8k_output(
                    clean_text, row["gold_answer"], truncated=truncated
                )
                record.update({key: json_safe(value) for key, value in classification.items()})
            records.append(record)
    if benchmark == "math":
        grade_math_records(records, grade_workers)

    outcome_counts = {
        outcome: sum(row["outcome"] == outcome for row in records)
        for outcome in ("correct", "wrong", "unparseable", "truncated")
    }
    levels = sorted({row["level"] for row in records if row["level"] is not None})
    by_level = {}
    for level in levels:
        level_rows = [row for row in records if row["level"] == level]
        counts = {
            outcome: sum(row["outcome"] == outcome for row in level_rows)
            for outcome in outcome_counts
        }
        by_level[level] = {
            "problem_count": len({row["problem_id"] for row in level_rows}),
            "sample_count": len(level_rows),
            "outcome_counts": counts,
            "accuracy": counts["correct"] / len(level_rows),
        }
    summary = {
        "schema_version": 1,
        "model_path": str(model_path.resolve()),
        "input": str(input_path.resolve()),
        "cell": cell,
        "arm": arm,
        "benchmark": benchmark,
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
        "unparseable_rate": outcome_counts["unparseable"] / len(records),
        "cap_activated_samples": sum(row["cap_activated"] for row in records),
        "pause_emission_rate": sum(row["pause_count"] > 0 for row in records) / len(records),
        "mean_pause_count": sum(row["pause_count"] for row in records) / len(records),
        "training_pause_budget": training_pause_budget,
        "by_level": by_level,
        "generations_file": str((output_dir / "generations.jsonl").resolve()),
    }
    write_jsonl_atomic(output_dir / "generations.jsonl", records)
    write_json_atomic(output_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cell", required=True)
    parser.add_argument(
        "--arm",
        choices=(
            "base",
            "standard",
            "reweight_nll",
            "pause_uniform",
            "pause_random",
            "pause_nll",
            "pause_excess",
            "pause_depth",
        ),
        required=True,
    )
    parser.add_argument("--benchmark", choices=("gsm8k", "math"), required=True)
    parser.add_argument("--run-seed", type=int, required=True)
    parser.add_argument("--samples-per-problem", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--grade-workers", type=int, default=8)
    parser.add_argument("--training-pause-budget", type=int)
    args = parser.parse_args()
    evaluate(
        model_path=args.model_path,
        input_path=args.input,
        output_dir=args.output_dir,
        cell=args.cell,
        arm=args.arm,
        benchmark=args.benchmark,
        run_seed=args.run_seed,
        samples_per_problem=args.samples_per_problem,
        temperature=args.temperature,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        grade_workers=args.grade_workers,
        training_pause_budget=args.training_pause_budget,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
