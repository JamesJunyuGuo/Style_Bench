#!/usr/bin/env python3
"""Audit base error concentration and reference-solution difficulty on Phase A test."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from datasets import Dataset

from src.prepare_phase_a_data import DEFAULT_GSM8K_TEST_ARROW


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def summarize_correct_counts(
    counts: dict[str, int], *, samples_per_problem: int
) -> dict[str, Any]:
    distribution = Counter(counts.values())
    return {
        "exact_correct_count_distribution": {
            str(value): distribution.get(value, 0)
            for value in range(samples_per_problem + 1)
        },
        f"stable_hard_0_of_{samples_per_problem}": distribution.get(0, 0),
        f"ceiling_{samples_per_problem}_of_{samples_per_problem}": distribution.get(
            samples_per_problem, 0
        ),
        f"stochastic_1_to_{samples_per_problem - 1}_of_{samples_per_problem}": sum(
            count for value, count in distribution.items() if 0 < value < samples_per_problem
        ),
    }


def _accuracy(problem_ids: list[str], correct_counts: dict[str, int], denominator: int) -> float:
    return sum(correct_counts[problem_id] for problem_id in problem_ids) / (
        len(problem_ids) * denominator
    )


def analyze(
    generation_paths: list[Path], test_path: Path, arrow_path: Path
) -> dict[str, Any]:
    test_rows = _read_jsonl(test_path)
    test_by_id = {row["problem_id"]: row for row in test_rows}
    records = [row for path in generation_paths for row in _read_jsonl(path)]
    by_problem: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        by_problem[row["problem_id"]].append(row)
    if set(by_problem) != set(test_by_id):
        raise ValueError("generation and frozen-test problem sets differ")
    samples_per_problem = len(generation_paths) * 3
    if any(len(rows) != samples_per_problem for rows in by_problem.values()):
        raise ValueError("every problem must have two seeds x three samples")
    correct_counts = {
        problem_id: sum(row["outcome"] == "correct" for row in rows)
        for problem_id, rows in by_problem.items()
    }
    outcome_counts = Counter(row["outcome"] for row in records)
    count_summary = summarize_correct_counts(
        correct_counts, samples_per_problem=samples_per_problem
    )

    source = Dataset.from_file(str(arrow_path))
    difficulty = []
    for row in test_rows:
        official = source[int(row["source_index"])]["answer"]
        solution = official.rsplit("####", maxsplit=1)[0].strip()
        difficulty.append(
            {
                "problem_id": row["problem_id"],
                "source_index": row["source_index"],
                "solution_char_length": len(solution),
                "calculation_annotation_count": solution.count("<<"),
                "correct_count": correct_counts[row["problem_id"]],
                "accuracy": correct_counts[row["problem_id"]] / samples_per_problem,
            }
        )
    ranked = sorted(
        difficulty,
        key=lambda row: (row["solution_char_length"], row["source_index"]),
    )
    quartiles = []
    for quartile_index in range(4):
        quartile_rows = ranked[quartile_index * 100 : (quartile_index + 1) * 100]
        ids = [row["problem_id"] for row in quartile_rows]
        quartiles.append(
            {
                "quartile": quartile_index + 1,
                "problem_count": len(ids),
                "min_solution_char_length": min(
                    row["solution_char_length"] for row in quartile_rows
                ),
                "max_solution_char_length": max(
                    row["solution_char_length"] for row in quartile_rows
                ),
                "base_accuracy": _accuracy(ids, correct_counts, samples_per_problem),
                "stable_hard_count": sum(correct_counts[problem_id] == 0 for problem_id in ids),
            }
        )

    calculation_bins = []
    for label, predicate in (
        ("0_to_2", lambda value: value <= 2),
        ("3_to_4", lambda value: 3 <= value <= 4),
        ("5_plus", lambda value: value >= 5),
    ):
        subset = [row for row in difficulty if predicate(row["calculation_annotation_count"])]
        ids = [row["problem_id"] for row in subset]
        calculation_bins.append(
            {
                "calculation_bin": label,
                "problem_count": len(ids),
                "base_accuracy": _accuracy(ids, correct_counts, samples_per_problem),
                "stable_hard_count": sum(correct_counts[problem_id] == 0 for problem_id in ids),
            }
        )

    hard_ids = [problem_id for problem_id, count in correct_counts.items() if count == 0]
    result = {
        "schema_version": 1,
        "problem_count": len(test_rows),
        "run_seed_count": len(generation_paths),
        "samples_per_seed": 3,
        "samples_per_problem": samples_per_problem,
        "sample_count": len(records),
        "base_accuracy": outcome_counts["correct"] / len(records),
        "remaining_headroom_points": 1.0 - outcome_counts["correct"] / len(records),
        "outcome_counts": dict(outcome_counts),
        **count_summary,
        "reference_solution_length_quartiles": quartiles,
        "calculation_count_bins": calculation_bins,
        "stable_hard_problem_ids": sorted(hard_ids),
        "per_problem": sorted(difficulty, key=lambda row: row["source_index"]),
        "generation_files": [str(path.resolve()) for path in generation_paths],
        "test_file": str(test_path.resolve()),
        "gsm8k_arrow": str(arrow_path.resolve()),
    }
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--generations",
        type=Path,
        nargs=2,
        default=[
            Path("results/phase_a/precondition/base/seed_20260802/generations.jsonl"),
            Path("results/phase_a/precondition/base/seed_20260803/generations.jsonl"),
        ],
    )
    parser.add_argument(
        "--test", type=Path, default=Path("data/phase_a/test_gsm8k_400.jsonl")
    )
    parser.add_argument("--gsm8k-arrow", type=Path, default=DEFAULT_GSM8K_TEST_ARROW)
    parser.add_argument(
        "--output", type=Path, default=Path("results/phase_a/base_headroom.json")
    )
    args = parser.parse_args()
    result = analyze(args.generations, args.test, args.gsm8k_arrow)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, args.output)
    summary = {key: value for key, value in result.items() if key not in {"per_problem", "stable_hard_problem_ids"}}
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
