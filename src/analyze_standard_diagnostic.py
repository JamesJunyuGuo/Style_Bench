#!/usr/bin/env python3
"""Classify standard degradation from the frozen two-seed dev diagnostic."""

from __future__ import annotations

import argparse
import json
import os
import statistics
from pathlib import Path
from typing import Any


RUN_SEEDS = (20260802, 20260803)
CONFIGS = (
    {"tag": "lr2em5_steps38", "lr": 2e-5, "steps": 38},
    {"tag": "lr2em6_steps38", "lr": 2e-6, "steps": 38},
    {"tag": "lr2em6_steps114", "lr": 2e-6, "steps": 114},
    {"tag": "lr2em7_steps114", "lr": 2e-7, "steps": 114},
)


def decide(
    *, base_accuracies: list[float], configurations: list[dict[str, Any]]
) -> dict[str, Any]:
    if len(base_accuracies) != 2:
        raise ValueError("base requires exactly two run-seed accuracies")
    base_mean = statistics.fmean(base_accuracies)
    aggregates = []
    for config in configurations:
        accuracies = [float(value) for value in config["accuracies"]]
        if len(accuracies) != 2:
            raise ValueError(f"{config['tag']} requires exactly two seed accuracies")
        mean = statistics.fmean(accuracies)
        aggregates.append(
            {
                **config,
                "accuracies": accuracies,
                "mean_accuracy": mean,
                "difference_from_base": mean - base_mean,
                "reaches_or_beats_base": mean >= base_mean,
            }
        )
    selected = max(aggregates, key=lambda row: row["mean_accuracy"])
    artifact = any(row["reaches_or_beats_base"] for row in aggregates)
    if artifact:
        eligible = [row for row in aggregates if row["reaches_or_beats_base"]]
        selected = max(eligible, key=lambda row: row["mean_accuracy"])
        diagnosis = "hyperparameter_artifact"
        release_rule = "rerun original frozen-test standard > base significance gate"
    else:
        diagnosis = "real_degradation_across_reasonable_grid"
        release_rule = "change efficacy gate to pause_* > base"
    return {
        "base_accuracies": base_accuracies,
        "base_mean_accuracy": base_mean,
        "configurations": aggregates,
        "diagnosis": diagnosis,
        "selected_configuration": selected,
        "release_rule": release_rule,
        "pause_arms_released": not artifact,
        "decision_criterion": "pooled two-seed dev standard accuracy >= pooled base dev accuracy",
    }


def _load_summary(path: Path, expected_seed: int) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload["run_seed"] != expected_seed:
        raise ValueError(f"{path}: run seed mismatch")
    if payload["problem_count"] != 500 or payload["samples_per_problem"] != 3:
        raise ValueError(f"{path}: expected frozen 500-dev x3")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path("results/phase_a/standard_diagnostic")
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/phase_a/standard_diagnostic_decision.json"),
    )
    args = parser.parse_args()
    base_payloads = [
        _load_summary(args.root / "base" / f"seed_{seed}" / "summary.json", seed)
        for seed in RUN_SEEDS
    ]
    configurations = []
    for config in CONFIGS:
        payloads = [
            _load_summary(
                args.root / config["tag"] / f"seed_{seed}" / "summary.json", seed
            )
            for seed in RUN_SEEDS
        ]
        configurations.append(
            {
                **config,
                "accuracies": [payload["accuracy"] for payload in payloads],
                "outcome_counts": [payload["outcome_counts"] for payload in payloads],
                "summary_files": [
                    str(
                        (
                            args.root
                            / config["tag"]
                            / f"seed_{seed}"
                            / "summary.json"
                        ).resolve()
                    )
                    for seed in RUN_SEEDS
                ],
            }
        )
    result = {
        "schema_version": 1,
        "split": "frozen_500_dev",
        "run_seeds": list(RUN_SEEDS),
        "samples_per_problem": 3,
        **decide(
            base_accuracies=[payload["accuracy"] for payload in base_payloads],
            configurations=configurations,
        ),
        "base_summary_files": [
            str((args.root / "base" / f"seed_{seed}" / "summary.json").resolve())
            for seed in RUN_SEEDS
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, args.output)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
