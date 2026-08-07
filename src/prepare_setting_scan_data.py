#!/usr/bin/env python3
"""Prepare fixed full-level MATH evaluation and standard-SFT data for Addendum A."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.math_utils import extract_last_boxed_answer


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


def proportional_level_counts(level_sizes: dict[str, int], *, total: int) -> dict[str, int]:
    population = sum(level_sizes.values())
    if total < len(level_sizes) or total > population:
        raise ValueError("sample size must cover every level and not exceed population")
    quotas = {level: total * size / population for level, size in level_sizes.items()}
    counts = {level: math.floor(quota) for level, quota in quotas.items()}
    for level in level_sizes:
        if counts[level] == 0:
            counts[level] = 1
    remaining = total - sum(counts.values())
    if remaining < 0:
        raise ValueError("sample too small after minimum-one allocation")
    order = sorted(level_sizes, key=lambda level: (quotas[level] - math.floor(quotas[level]), level), reverse=True)
    for level in order[:remaining]:
        counts[level] += 1
    if sum(counts.values()) != total:
        raise AssertionError("proportional allocation did not sum to requested total")
    return counts


def _digest(ids: list[str]) -> str:
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


def prepare_eval(test_parquet: Path, output_path: Path, *, count: int, seed: int) -> dict[str, Any]:
    frame = pd.read_parquet(test_parquet)
    level_sizes = {str(key): int(value) for key, value in frame["level"].value_counts().items()}
    allocations = proportional_level_counts(level_sizes, total=count)
    rng = np.random.default_rng(seed)
    selected_indices = []
    for level in sorted(allocations):
        candidates = frame.index[frame["level"] == level].to_numpy()
        selected_indices.extend(
            int(index)
            for index in rng.choice(candidates, size=allocations[level], replace=False)
        )
    selected_indices.sort()
    rows = []
    for index in selected_indices:
        item = frame.loc[index]
        rows.append(
            {
                "problem_id": f"math_test_{index:05d}",
                "source_index": index,
                "source": "DigitalLearningGmbH/MATH-lighteval:data:test",
                "level": str(item["level"]),
                "subject": str(item["type"]),
                "question": str(item["problem"]),
                "gold_answer": extract_last_boxed_answer(str(item["solution"])),
            }
        )
    write_jsonl_atomic(output_path, rows)
    return {
        "test_parquet": str(test_parquet.resolve()),
        "eval_file": str(output_path.resolve()),
        "eval_count": len(rows),
        "eval_seed": seed,
        "population_level_counts": dict(sorted(level_sizes.items())),
        "eval_level_counts": dict(sorted(allocations.items())),
        "eval_problem_id_sha256": _digest([row["problem_id"] for row in rows]),
    }


def prepare_train(
    traces_path: Path, output_path: Path, *, max_length: int = 2048
) -> dict[str, Any]:
    all_traces = read_jsonl(traces_path)
    overlength = [
        row for row in all_traces if int(row["sft_standard_token_length"]) > max_length
    ]
    traces = [
        row for row in all_traces if int(row["sft_standard_token_length"]) <= max_length
    ]
    ids = [row["problem_id"] for row in traces]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate MATH retained trace problem_id")
    rows = [
        {
            "problem_id": row["problem_id"],
            "level": row["level"],
            "subject": row["subject"],
            "arm": "standard",
            "messages": [
                {"role": "user", "content": row["question"]},
                {"role": "assistant", "content": row["trace_text"]},
            ],
        }
        for row in traces
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + f".tmp.{os.getpid()}")
    pd.DataFrame(rows).to_parquet(temporary, index=False)
    os.replace(temporary, output_path)
    return {
        "traces_file": str(traces_path.resolve()),
        "train_file": str(output_path.resolve()),
        "retained_trace_count_before_length_filter": len(all_traces),
        "train_count": len(rows),
        "max_length": max_length,
        "overlength_excluded_count": len(overlength),
        "overlength_excluded": [
            {
                "problem_id": row["problem_id"],
                "level": row["level"],
                "sft_standard_token_length": int(row["sft_standard_token_length"]),
            }
            for row in overlength
        ],
        "train_problem_id_sha256": _digest(ids),
        "train_level_counts": {
            level: sum(row["level"] == level for row in rows)
            for level in sorted({row["level"] for row in rows})
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-parquet", type=Path, required=True)
    parser.add_argument("--traces", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("data/setting_scan"))
    parser.add_argument("--eval-count", type=int, default=400)
    parser.add_argument("--seed", type=int, default=20260802)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "schema_version": 1,
        "benchmark": "MATH full difficulty",
        "selection_role": "Addendum A setting qualification only; no pause results",
        **prepare_eval(
            args.test_parquet,
            args.output_dir / "test_math_full_400.jsonl",
            count=args.eval_count,
            seed=args.seed,
        ),
    }
    if args.traces is not None:
        result.update(
            prepare_train(args.traces, args.output_dir / "train_math_standard.parquet")
        )
    manifest_path = args.output_dir / "manifest.json"
    temporary = manifest_path.with_suffix(f".json.tmp.{os.getpid()}")
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    os.replace(temporary, manifest_path)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
