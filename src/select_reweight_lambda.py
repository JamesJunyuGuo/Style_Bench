#!/usr/bin/env python3
"""Select lambda in {2,4,8} at the frozen reweight-family LR."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


SEEDS = (20260802, 20260803)
LAMBDAS = (2, 4, 8)


def select(candidates):
    return max(candidates, key=lambda row: (row["pooled_accuracy"], -row["lambda"]))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lr-selection", type=Path, default=Path("results/phase_a_1p5b_math/reweight_lr_selection.json"))
    parser.add_argument("--output", type=Path, default=Path("results/phase_a_1p5b_math/reweight_lambda_selection.json"))
    parser.add_argument("--report", type=Path, default=Path("results/phase_a_1p5b_math/reweight_lambda_selection.md"))
    args = parser.parse_args()
    lr_selection = json.loads(args.lr_selection.read_text())
    lr = float(lr_selection["selected"]["lr"])
    tag = lr_selection["selected"]["tag"]
    candidates = []
    for value in LAMBDAS:
        if value == 4:
            root = Path(f"results/phase_a_1p5b_math/family_lr/reweight_nll_lambda4/{tag}_steps342")
        else:
            root = Path(f"results/phase_a_1p5b_math/reweight_lambda/{tag}/lambda_{value}")
        paths = [root / f"seed_{seed}" / "summary.json" for seed in SEEDS]
        rows = [json.loads(path.read_text()) for path in paths]
        for path, row, seed in zip(paths, rows, SEEDS):
            expected = {"arm": "reweight_nll", "run_seed": seed, "sample_count": 1500, "max_new_tokens": 4096}
            for key, expected_value in expected.items():
                if row.get(key) != expected_value:
                    raise ValueError(f"{path}: {key}={row.get(key)!r}, expected {expected_value!r}")
        total = sum(row["sample_count"] for row in rows)
        correct = sum(row["outcome_counts"]["correct"] for row in rows)
        candidates.append({
            "lambda": value,
            "seed_accuracies": [row["accuracy"] for row in rows],
            "pooled_accuracy": correct / total,
            "truncation_rate": sum(row["outcome_counts"]["truncated"] for row in rows) / total,
            "summary_files": [str(path.resolve()) for path in paths],
        })
    selected = select(candidates)
    payload = {
        "schema_version": 1, "family": "reweight_nll", "selected_lr": lr,
        "selected_lr_tag": tag, "optimizer_steps": 342, "run_seeds": list(SEEDS),
        "candidate_lambdas": list(LAMBDAS), "selection_metric": "pooled frozen-dev exact-answer accuracy",
        "tie_break": "smaller lambda", "candidates": candidates, "selected": selected,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(args.output.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(tmp, args.output)
    lines = ["# Reweight lambda selection", "", "| Lambda | Seed accuracies | Pooled accuracy | Truncation |", "|---:|---:|---:|---:|"]
    for row in candidates:
        seeds = ", ".join(f"{100*x:.2f}%" for x in row["seed_accuracies"])
        lines.append(f"| {row['lambda']} | {seeds} | {100*row['pooled_accuracy']:.2f}% | {100*row['truncation_rate']:.2f}% |")
    lines.extend(["", f"Selected lambda: **{selected['lambda']}** at LR **{lr:.0e}**."])
    tmp = args.report.with_suffix(args.report.suffix + f".tmp.{os.getpid()}")
    tmp.write_text("\n".join(lines) + "\n")
    os.replace(tmp, args.report)
    print(json.dumps(payload, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
