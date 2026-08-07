#!/usr/bin/env python3
"""Select the shared optimizer-step count from clean two-seed MATH dev runs."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any


SEEDS = (20260802, 20260803)
STEPS = (114, 228, 342)


def _load(path: Path, seed: int) -> dict[str, Any]:
    row = json.loads(path.read_text())
    expected = {
        "cell": "qwen25_1p5b_math_dev500",
        "arm": "standard",
        "benchmark": "math",
        "run_seed": seed,
        "problem_count": 500,
        "samples_per_problem": 3,
        "sample_count": 1500,
        "max_new_tokens": 4096,
    }
    for key, value in expected.items():
        if row.get(key) != value:
            raise ValueError(f"{path}: {key}={row.get(key)!r}, expected {value!r}")
    return row


def select(aggregates: list[dict[str, Any]]) -> dict[str, Any]:
    if {row["optimizer_steps"] for row in aggregates} != set(STEPS):
        raise ValueError("duration grid is incomplete")
    return max(aggregates, key=lambda row: (row["pooled_accuracy"], -row["optimizer_steps"]))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/phase_a_1p5b_math/selected_standard_duration.json"),
    )
    args = parser.parse_args()
    roots = {
        114: Path("results/phase_a_1p5b_math/family_lr/standard/lr2em6"),
        228: Path("results/phase_a_1p5b_math/standard_duration/steps_228"),
        342: Path("results/phase_a_1p5b_math/standard_duration/steps_342"),
    }
    aggregates = []
    for steps in STEPS:
        paths = [roots[steps] / f"seed_{seed}" / "summary.json" for seed in SEEDS]
        rows = [_load(path, seed) for path, seed in zip(paths, SEEDS)]
        correct = sum(int(row["outcome_counts"]["correct"]) for row in rows)
        total = sum(int(row["sample_count"]) for row in rows)
        aggregates.append(
            {
                "optimizer_steps": steps,
                "effective_epochs": steps * 64 / 6434,
                "seed_accuracies": [float(row["accuracy"]) for row in rows],
                "pooled_accuracy": correct / total,
                "correct": correct,
                "sample_count": total,
                "summary_files": [str(path.resolve()) for path in paths],
            }
        )
    selected = select(aggregates)
    payload = {
        "schema_version": 1,
        "selection_split": "frozen_math_dev_500",
        "selection_metric": "pooled exact-answer accuracy",
        "lr": 2e-6,
        "seeds": list(SEEDS),
        "samples_per_problem": 3,
        "tie_break": "fewer optimizer steps",
        "aggregates": aggregates,
        "selected_optimizer_steps": selected["optimizer_steps"],
        "selected": selected,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    os.replace(temporary, args.output)
    print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
