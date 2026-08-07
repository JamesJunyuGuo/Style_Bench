#!/usr/bin/env python3
"""Select standard and pause family LRs at the frozen 342-step dev budget."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any


SEEDS = (20260802, 20260803)
STEPS = 342
EXPECTED_SAMPLES = 1500
PAUSE_BUDGET = 64


def select_lr(candidates: list[dict[str, Any]], *, anchor_lr: float) -> dict[str, Any]:
    if len(candidates) != 2 or anchor_lr not in {row["lr"] for row in candidates}:
        raise ValueError("expected two candidates including the declared family anchor")
    return max(
        candidates,
        key=lambda row: (float(row["pooled_accuracy"]), row["lr"] == anchor_lr),
    )


def _load_summary(path: Path, *, arm: str, seed: int, budget: int | None) -> dict[str, Any]:
    row = json.loads(path.read_text(encoding="utf-8"))
    expected = {
        "cell": "qwen25_1p5b_math_dev500",
        "arm": arm,
        "benchmark": "math",
        "run_seed": seed,
        "problem_count": 500,
        "samples_per_problem": 3,
        "sample_count": EXPECTED_SAMPLES,
        "max_new_tokens": 4096,
    }
    for key, value in expected.items():
        if row.get(key) != value:
            raise ValueError(f"{path}: {key}={row.get(key)!r}, expected {value!r}")
    if arm.startswith("pause_") and row.get("training_pause_budget") != budget:
        raise ValueError(f"{path}: missing or wrong training pause budget")
    if sum(int(value) for value in row["outcome_counts"].values()) != EXPECTED_SAMPLES:
        raise ValueError(f"{path}: outcome counts do not sum to {EXPECTED_SAMPLES}")
    return row


def _pool(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = sum(int(row["sample_count"]) for row in rows)
    correct = sum(int(row["outcome_counts"]["correct"]) for row in rows)
    truncated = sum(int(row["outcome_counts"]["truncated"]) for row in rows)
    return {
        "seed_accuracies": [float(row["accuracy"]) for row in rows],
        "pooled_accuracy": correct / total,
        "correct": correct,
        "sample_count": total,
        "truncated": truncated,
        "truncation_rate": truncated / total,
    }


def _pool_pause(rows: list[dict[str, Any]], loss_paths: list[Path]) -> dict[str, Any]:
    pooled = _pool(rows)
    total = sum(int(row["sample_count"]) for row in rows)
    emitted = sum(float(row["pause_emission_rate"]) * int(row["sample_count"]) for row in rows)
    pauses = sum(float(row["mean_pause_count"]) * int(row["sample_count"]) for row in rows)
    loss_rows = [json.loads(path.read_text(encoding="utf-8")) for path in loss_paths]
    pause_loss_sum = sum(
        float(row["pause_mean_nll"]) * int(row["pause_target_count"]) for row in loss_rows
    )
    pause_loss_count = sum(int(row["pause_target_count"]) for row in loss_rows)
    real_loss_sum = sum(
        float(row["non_pause_mean_nll"]) * int(row["non_pause_target_count"])
        for row in loss_rows
    )
    real_loss_count = sum(int(row["non_pause_target_count"]) for row in loss_rows)
    return {
        **pooled,
        "seed_pause_emission_rates": [float(row["pause_emission_rate"]) for row in rows],
        "pooled_pause_emission_rate": emitted / total,
        "seed_mean_pause_counts": [float(row["mean_pause_count"]) for row in rows],
        "pooled_mean_pause_count": pauses / total,
        "pooled_mean_pause_count_over_B": pauses / total / PAUSE_BUDGET,
        "cap_activated_samples": sum(int(row["cap_activated_samples"]) for row in rows),
        "all_seeds_nonzero_emission": all(float(row["pause_emission_rate"]) > 0 for row in rows),
        "pause_position_mean_nll": pause_loss_sum / pause_loss_count,
        "non_pause_position_mean_nll": real_loss_sum / real_loss_count,
        "loss_diagnostic_files": [str(path.resolve()) for path in loss_paths],
    }


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def _render(payload: dict[str, Any]) -> str:
    lines = [
        "# Phase-A family LR selection: 1.5B / MATH",
        "",
        "Dev-only selection at the frozen 342-optimizer-step duration. Both families use two "
        "candidate LRs and two independent training seeds per candidate.",
        "",
        "## Standard family",
        "",
        "| LR | Seed accuracies | Pooled accuracy | Truncation |",
        "|---:|---:|---:|---:|",
    ]
    for row in payload["standard"]["candidates"]:
        seeds = ", ".join(f"{100*x:.2f}%" for x in row["seed_accuracies"])
        lines.append(
            f"| {row['lr']:.0e} | {seeds} | {100*row['pooled_accuracy']:.2f}% | "
            f"{100*row['truncation_rate']:.2f}% |"
        )
    lines.extend(
        [
            "",
            f"Selected standard LR: **{payload['standard']['selected']['lr']:.0e}**.",
            "",
            "## Pause family: pause_uniform, B=64",
            "",
            "| LR | Seed accuracies | Pooled accuracy | Emission by seed | Mean emitted / B | Cap hits | Pause NLL | Non-pause NLL |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in payload["pause"]["candidates"]:
        acc = ", ".join(f"{100*x:.2f}%" for x in row["seed_accuracies"])
        emission = ", ".join(f"{100*x:.2f}%" for x in row["seed_pause_emission_rates"])
        lines.append(
            f"| {row['lr']:.0e} | {acc} | {100*row['pooled_accuracy']:.2f}% | {emission} | "
            f"{row['pooled_mean_pause_count_over_B']:.3f} | {row['cap_activated_samples']} | "
            f"{row['pause_position_mean_nll']:.4f} | {row['non_pause_position_mean_nll']:.4f} |"
        )
    selected = payload["pause"]["selected"]
    lines.extend(
        [
            "",
            f"Selected pause LR: **{selected['lr']:.0e}**.",
            f"Pause family ready for the B sweep: **{payload['pause']['ready_for_B_sweep']}**. "
            "A zero-emission seed is treated as an implementation failure; no arbitrary 95% "
            "emission threshold selects LR.",
            "",
            "The pause/non-pause losses are final-checkpoint teacher-forced NLLs on the same "
            "deterministic 64-example training sample, not online training-loss curves.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("results/phase_a_1p5b_math/family_lr_selection_steps342.json"),
    )
    parser.add_argument(
        "--output-report",
        type=Path,
        default=Path("results/phase_a_1p5b_math/family_lr_selection_steps342.md"),
    )
    args = parser.parse_args()

    standard_configs = (
        (2e-6, Path("results/phase_a_1p5b_math/standard_duration/steps_342")),
        (4e-6, Path("results/phase_a_1p5b_math/family_lr/standard/lr4em6_steps342")),
    )
    standard_candidates = []
    for lr, root in standard_configs:
        paths = [root / f"seed_{seed}" / "summary.json" for seed in SEEDS]
        rows = [_load_summary(path, arm="standard", seed=seed, budget=None) for path, seed in zip(paths, SEEDS)]
        standard_candidates.append(
            {"lr": lr, **_pool(rows), "summary_files": [str(path.resolve()) for path in paths]}
        )
    selected_standard = select_lr(standard_candidates, anchor_lr=2e-6)

    pause_candidates = []
    for lr, tag in ((1e-5, "lr1em5"), (2e-5, "lr2em5")):
        root = Path(
            f"results/phase_a_1p5b_math/family_lr/pause_uniform_B64/{tag}_steps342"
        )
        paths = [root / f"seed_{seed}" / "summary.json" for seed in SEEDS]
        loss_paths = [root / f"seed_{seed}" / "pause_position_loss.json" for seed in SEEDS]
        rows = [_load_summary(path, arm="pause_uniform", seed=seed, budget=PAUSE_BUDGET) for path, seed in zip(paths, SEEDS)]
        pause_candidates.append(
            {
                "lr": lr,
                **_pool_pause(rows, loss_paths),
                "summary_files": [str(path.resolve()) for path in paths],
            }
        )
    selected_pause = select_lr(pause_candidates, anchor_lr=2e-5)
    ready = bool(selected_pause["all_seeds_nonzero_emission"])
    payload = {
        "schema_version": 1,
        "selection_split": "frozen_math_dev_500",
        "selection_metric": "pooled exact-answer accuracy",
        "optimizer_steps": STEPS,
        "run_seeds": list(SEEDS),
        "samples_per_problem": 3,
        "equal_tuning_budget_per_family": "2 LR candidates x 2 seeds",
        "tie_break": "retain the declared family anchor",
        "standard": {
            "candidate_lrs": [2e-6, 4e-6],
            "candidates": standard_candidates,
            "selected": selected_standard,
        },
        "pause": {
            "neutral_arm": "pause_uniform",
            "pause_budget": PAUSE_BUDGET,
            "pause_weight": 1.0,
            "candidate_lrs": [1e-5, 2e-5],
            "candidates": pause_candidates,
            "selected": selected_pause,
            "ready_for_B_sweep": ready,
            "readiness_rule": "selected LR has nonzero emission in each seed",
        },
    }
    _atomic_write(args.output_json, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    _atomic_write(args.output_report, _render(payload))
    print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
