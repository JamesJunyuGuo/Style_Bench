#!/usr/bin/env python3
"""Select shared k and reweight lambda from two-seed dev summaries only."""

from __future__ import annotations

import argparse
import json
import os
import statistics
from pathlib import Path
from typing import Any, Iterable


RUN_SEEDS = (20260802, 20260803)
VALUES = (2, 4, 8)


def select_best(
    summaries: Iterable[dict[str, Any]],
    *,
    expected_values: tuple[int, ...],
    expected_seeds: tuple[int, ...],
) -> dict[str, Any]:
    rows = list(summaries)
    by_value: dict[int, list[dict[str, Any]]] = {value: [] for value in expected_values}
    for row in rows:
        value = int(row["value"])
        if value not in by_value:
            raise ValueError(f"unexpected hyperparameter value {value}")
        by_value[value].append(row)
    aggregates = []
    for value in expected_values:
        value_rows = sorted(by_value[value], key=lambda row: int(row["seed"]))
        seeds = tuple(int(row["seed"]) for row in value_rows)
        if seeds != expected_seeds:
            raise ValueError(f"value {value} has seeds {seeds}, expected {expected_seeds}")
        accuracies = [float(row["accuracy"]) for row in value_rows]
        aggregates.append(
            {
                "value": value,
                "mean_accuracy": statistics.fmean(accuracies),
                "min_accuracy": min(accuracies),
                "max_accuracy": max(accuracies),
                "range": max(accuracies) - min(accuracies),
                "per_seed": value_rows,
            }
        )
    selected = max(aggregates, key=lambda row: (row["mean_accuracy"], -row["value"]))
    return {
        "selected_value": selected["value"],
        "selection_rule": "highest mean dev accuracy; smaller value breaks exact ties",
        "aggregates": aggregates,
    }


def _load_summary(path: Path, *, value: int, seed: int) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload["problem_count"] != 500 or payload["samples_per_problem"] != 3:
        raise ValueError(f"{path}: expected 500 dev problems x 3 samples")
    if payload["run_seed"] != seed:
        raise ValueError(f"{path}: run seed mismatch")
    return {
        "value": value,
        "seed": seed,
        "accuracy": payload["accuracy"],
        "outcome_counts": payload["outcome_counts"],
        "cap_activated_samples": payload["cap_activated_samples"],
        "pause_emission_rate": payload["pause_emission_rate"],
        "mean_pause_count": payload["mean_pause_count"],
        "summary_file": str(path.resolve()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/phase_a/dev_sweeps"))
    parser.add_argument(
        "--output", type=Path, default=Path("results/phase_a/selected_hparams.json")
    )
    args = parser.parse_args()
    uniform = []
    reweight = []
    for value in VALUES:
        for seed in RUN_SEEDS:
            uniform.append(
                _load_summary(
                    args.root / "pause_uniform" / f"k_{value}" / f"seed_{seed}" / "summary.json",
                    value=value,
                    seed=seed,
                )
            )
            reweight.append(
                _load_summary(
                    args.root / "reweight_nll" / f"lambda_{value}" / f"seed_{seed}" / "summary.json",
                    value=value,
                    seed=seed,
                )
            )
    result = {
        "schema_version": 1,
        "selection_split": "held-out GSM8K train dev",
        "selection_problem_count": 500,
        "samples_per_problem": 3,
        "run_seeds": list(RUN_SEEDS),
        "shared_k": select_best(uniform, expected_values=VALUES, expected_seeds=RUN_SEEDS),
        "reweight_lambda": select_best(reweight, expected_values=VALUES, expected_seeds=RUN_SEEDS),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, args.output)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
