#!/usr/bin/env python3
"""Select the reweight-family LR on lambda=4 at 342 steps."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


SEEDS = (20260802, 20260803)
CANDIDATES = ((2e-6, "lr2em6"), (4e-6, "lr4em6"))


def select(candidates):
    return max(candidates, key=lambda row: (row["pooled_accuracy"], row["lr"] == 2e-6))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/phase_a_1p5b_math/reweight_lr_selection.json"))
    parser.add_argument("--report", type=Path, default=Path("results/phase_a_1p5b_math/reweight_lr_selection.md"))
    args = parser.parse_args()
    candidates = []
    for lr, tag in CANDIDATES:
        root = Path(f"results/phase_a_1p5b_math/family_lr/reweight_nll_lambda4/{tag}_steps342")
        paths = [root / f"seed_{seed}" / "summary.json" for seed in SEEDS]
        rows = [json.loads(path.read_text()) for path in paths]
        for path, row, seed in zip(paths, rows, SEEDS):
            expected = {"arm": "reweight_nll", "run_seed": seed, "sample_count": 1500, "max_new_tokens": 4096}
            for key, value in expected.items():
                if row.get(key) != value:
                    raise ValueError(f"{path}: {key}={row.get(key)!r}, expected {value!r}")
        total = sum(row["sample_count"] for row in rows)
        correct = sum(row["outcome_counts"]["correct"] for row in rows)
        candidates.append({
            "lr": lr, "tag": tag,
            "seed_accuracies": [row["accuracy"] for row in rows],
            "pooled_accuracy": correct / total,
            "truncation_rate": sum(row["outcome_counts"]["truncated"] for row in rows) / total,
            "summary_files": [str(path.resolve()) for path in paths],
        })
    selected = select(candidates)
    payload = {
        "schema_version": 1, "family": "reweight_nll", "neutral_lambda": 4,
        "optimizer_steps": 342, "run_seeds": list(SEEDS),
        "candidate_lrs": [row[0] for row in CANDIDATES],
        "selection_metric": "pooled frozen-dev exact-answer accuracy",
        "candidates": candidates, "selected": selected,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(args.output.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(tmp, args.output)
    lines = ["# Reweight-family LR selection", "", "| LR | Seed accuracies | Pooled accuracy | Truncation |", "|---:|---:|---:|---:|"]
    for row in candidates:
        seeds = ", ".join(f"{100*x:.2f}%" for x in row["seed_accuracies"])
        lines.append(f"| {row['lr']:.0e} | {seeds} | {100*row['pooled_accuracy']:.2f}% | {100*row['truncation_rate']:.2f}% |")
    lines.extend(["", f"Selected LR: **{selected['lr']:.0e}**."])
    tmp = args.report.with_suffix(args.report.suffix + f".tmp.{os.getpid()}")
    tmp.write_text("\n".join(lines) + "\n")
    os.replace(tmp, args.report)
    print(json.dumps(payload, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
