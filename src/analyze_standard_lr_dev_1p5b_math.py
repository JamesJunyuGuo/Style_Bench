#!/usr/bin/env python3
"""Validate and select the Addendum-D standard-family LR on frozen MATH dev."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any


RUN_SEEDS = (20260802, 20260803)
LR_CANDIDATES = (
    {"tag": "lr2em7", "lr": 2e-7},
    {"tag": "lr2em6", "lr": 2e-6},
)
EXPECTED_PROBLEMS = 500
EXPECTED_SAMPLES_PER_PROBLEM = 3
EXPECTED_MAX_NEW_TOKENS = 4096


def _load_summary(path: Path, *, arm: str, seed: int) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    expected = {
        "cell": "qwen25_1p5b_math_dev500",
        "arm": arm,
        "benchmark": "math",
        "run_seed": seed,
        "problem_count": EXPECTED_PROBLEMS,
        "samples_per_problem": EXPECTED_SAMPLES_PER_PROBLEM,
        "sample_count": EXPECTED_PROBLEMS * EXPECTED_SAMPLES_PER_PROBLEM,
        "max_new_tokens": EXPECTED_MAX_NEW_TOKENS,
    }
    for key, value in expected.items():
        if payload.get(key) != value:
            raise ValueError(f"{path}: {key}={payload.get(key)!r}, expected {value!r}")
    counted = sum(int(value) for value in payload["outcome_counts"].values())
    if counted != payload["sample_count"]:
        raise ValueError(f"{path}: outcome counts sum to {counted}")
    return payload


def _pool(payloads: list[dict[str, Any]]) -> dict[str, Any]:
    correct = sum(int(row["outcome_counts"]["correct"]) for row in payloads)
    sample_count = sum(int(row["sample_count"]) for row in payloads)
    truncated = sum(int(row["outcome_counts"]["truncated"]) for row in payloads)
    return {
        "seed_accuracies": [float(row["accuracy"]) for row in payloads],
        "correct": correct,
        "sample_count": sample_count,
        "pooled_accuracy": correct / sample_count,
        "truncated": truncated,
        "truncation_rate": truncated / sample_count,
    }


def select_standard_lr(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    """Select pooled-dev optimum; an exact tie retains the 2e-6 anchor."""
    if {row["lr"] for row in candidates} != {2e-7, 2e-6}:
        raise ValueError("standard family must contain exactly the predeclared LR grid")
    return max(
        candidates,
        key=lambda row: (float(row["pooled_accuracy"]), row["lr"] == 2e-6),
    )


def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def _render(payload: dict[str, Any]) -> str:
    lines = [
        "# Standard-family LR selection: Qwen2.5-1.5B / MATH dev",
        "",
        "This is a dev-only Addendum-D tuning result. No pause or reweight arm was run.",
        "",
        "## Equal-budget declaration",
        "",
        "- Neutral family arm: `standard`.",
        "- Candidate LRs: `{2e-7, 2e-6}`; `standard@2e-5` was not run.",
        "- Seeds per candidate: `20260802`, `20260803`.",
        "- Budget: 2 candidates x 2 seeds = 4 trained dev-evaluated configurations.",
        "- Fixed anchor duration: 114 optimizer steps; 500 frozen MATH-dev problems x 3 samples.",
        "",
        "## Results",
        "",
        "| LR | Seed accuracies | Pooled accuracy | Delta vs common base | Truncation |",
        "|---:|---:|---:|---:|---:|",
    ]
    for row in payload["candidates"]:
        seeds = ", ".join(f"{100 * value:.2f}%" for value in row["seed_accuracies"])
        lines.append(
            f"| {row['lr']:.0e} | {seeds} | {100 * row['pooled_accuracy']:.2f}% | "
            f"{100 * row['delta_from_base']:+.2f} pp | {100 * row['truncation_rate']:.2f}% |"
        )
    selected = payload["selected"]
    lines.extend(
        [
            "",
            f"Selected standard-family LR: **{selected['lr']:.0e}**, with pooled-dev "
            f"delta **{100 * selected['delta_from_base']:+.2f} pp** versus the common base.",
            "",
            "This selects LR only. The subsequent standard duration sweep remains separate.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path("results/phase_a_1p5b_math/family_lr")
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("results/phase_a_1p5b_math/standard_lr_dev_selection.json"),
    )
    parser.add_argument(
        "--output-report",
        type=Path,
        default=Path("results/phase_a_1p5b_math/standard_lr_dev_selection.md"),
    )
    args = parser.parse_args()

    base_paths = [args.root / "base" / f"seed_{seed}" / "summary.json" for seed in RUN_SEEDS]
    base = _pool(
        [_load_summary(path, arm="base", seed=seed) for path, seed in zip(base_paths, RUN_SEEDS)]
    )
    candidates: list[dict[str, Any]] = []
    for config in LR_CANDIDATES:
        paths = [
            args.root / "standard" / config["tag"] / f"seed_{seed}" / "summary.json"
            for seed in RUN_SEEDS
        ]
        pooled = _pool(
            [_load_summary(path, arm="standard", seed=seed) for path, seed in zip(paths, RUN_SEEDS)]
        )
        candidates.append(
            {
                **config,
                **pooled,
                "delta_from_base": pooled["pooled_accuracy"] - base["pooled_accuracy"],
                "summary_files": [str(path.resolve()) for path in paths],
            }
        )
    selected = select_standard_lr(candidates)
    payload = {
        "schema_version": 1,
        "phase_a_started": False,
        "family": "standard",
        "selection_split": "frozen_math_dev_500",
        "selection_metric": "pooled exact-answer accuracy",
        "run_seeds": list(RUN_SEEDS),
        "candidate_lrs": [row["lr"] for row in LR_CANDIDATES],
        "trained_dev_evaluated_configuration_count": 4,
        "samples_per_problem": EXPECTED_SAMPLES_PER_PROBLEM,
        "optimizer_steps": 114,
        "standard_at_2e_5_run": False,
        "base": {**base, "summary_files": [str(path.resolve()) for path in base_paths]},
        "candidates": candidates,
        "selected": selected,
    }
    _write_atomic(args.output_json, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    _write_atomic(args.output_report, _render(payload))
    print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
