#!/usr/bin/env python3
"""Apply the preregistered paired bootstrap precondition for Phase A."""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def problem_accuracies(paths: list[Path]) -> dict[str, float]:
    values: dict[str, list[float]] = defaultdict(list)
    for path in paths:
        for row in _read_jsonl(path):
            values[row["problem_id"]].append(float(row["outcome"] == "correct"))
    if not values:
        raise ValueError("no generation rows")
    return {problem_id: float(np.mean(scores)) for problem_id, scores in values.items()}


def paired_problem_bootstrap(
    base: dict[str, float],
    standard: dict[str, float],
    *,
    seed: int,
    replicates: int,
) -> dict[str, Any]:
    if set(base) != set(standard):
        raise ValueError("base and standard problem sets differ")
    if replicates < 1:
        raise ValueError("replicates must be positive")
    problem_ids = sorted(base)
    differences = np.asarray([standard[key] - base[key] for key in problem_ids])
    rng = np.random.default_rng(seed)
    bootstrap = np.empty(replicates, dtype=np.float64)
    for index in range(replicates):
        sample = rng.integers(0, len(differences), size=len(differences))
        bootstrap[index] = differences[sample].mean()
    low, high = np.quantile(bootstrap, [0.025, 0.975]).tolist()
    point = float(differences.mean())
    return {
        "problem_count": len(problem_ids),
        "point_difference": point,
        "ci95_low": float(low),
        "ci95_high": float(high),
        "bootstrap_seed": seed,
        "bootstrap_replicates": replicates,
        "standard_significantly_better": bool(low > 0.0),
        "criterion": "paired problem-cluster bootstrap 95% CI lower bound > 0",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, nargs=2, required=True)
    parser.add_argument("--standard", type=Path, nargs=2, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260802)
    parser.add_argument("--replicates", type=int, default=10000)
    args = parser.parse_args()
    base = problem_accuracies(args.base)
    standard = problem_accuracies(args.standard)
    result = paired_problem_bootstrap(
        base, standard, seed=args.seed, replicates=args.replicates
    )
    result.update(
        {
            "base_accuracy": float(np.mean(list(base.values()))),
            "standard_accuracy": float(np.mean(list(standard.values()))),
            "base_files": [str(path.resolve()) for path in args.base],
            "standard_files": [str(path.resolve()) for path in args.standard],
        }
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, args.output)
    print(json.dumps(result, indent=2))
    return 0 if result["standard_significantly_better"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
