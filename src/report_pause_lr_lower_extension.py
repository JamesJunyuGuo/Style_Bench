#!/usr/bin/env python3
"""Report the four-point pause LR evidence before any fixed-B sweep."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt


SEEDS = (20260802, 20260803)
CANDIDATES = ((2e-6, "lr2em6"), (4e-6, "lr4em6"), (1e-5, "lr1em5"), (2e-5, "lr2em5"))
BASE_ACCURACY = 0.44166666666666665
STANDARD_ACCURACY = 0.532


def _load(path: Path, seed: int) -> dict[str, Any]:
    row = json.loads(path.read_text(encoding="utf-8"))
    expected = {
        "arm": "pause_uniform",
        "benchmark": "math",
        "run_seed": seed,
        "sample_count": 1500,
        "max_new_tokens": 4096,
        "training_pause_budget": 64,
    }
    for key, value in expected.items():
        if row.get(key) != value:
            raise ValueError(f"{path}: {key}={row.get(key)!r}, expected {value!r}")
    return row


def aggregate(lr: float, rows: list[dict[str, Any]], paths: list[Path]) -> dict[str, Any]:
    total = sum(int(row["sample_count"]) for row in rows)
    correct = sum(int(row["outcome_counts"]["correct"]) for row in rows)
    accuracy = correct / total
    emitted = sum(float(row["pause_emission_rate"]) * int(row["sample_count"]) for row in rows)
    pauses = sum(float(row["mean_pause_count"]) * int(row["sample_count"]) for row in rows)
    return {
        "lr": lr,
        "seed_accuracies": [float(row["accuracy"]) for row in rows],
        "pooled_accuracy": accuracy,
        "delta_from_base": accuracy - BASE_ACCURACY,
        "delta_from_selected_standard": accuracy - STANDARD_ACCURACY,
        "seed_emission_rates": [float(row["pause_emission_rate"]) for row in rows],
        "pooled_emission_rate": emitted / total,
        "seed_mean_pause_counts": [float(row["mean_pause_count"]) for row in rows],
        "pooled_mean_pause_count": pauses / total,
        "cap_activated_samples": sum(int(row["cap_activated_samples"]) for row in rows),
        "truncation_rate": sum(int(row["outcome_counts"]["truncated"]) for row in rows) / total,
        "summary_files": [str(path.resolve()) for path in paths],
    }


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-json", type=Path,
        default=Path("results/phase_a_1p5b_math/pause_lr_lower_extension.json"),
    )
    parser.add_argument(
        "--output-report", type=Path,
        default=Path("results/phase_a_1p5b_math/pause_lr_lower_extension.md"),
    )
    parser.add_argument(
        "--output-plot", type=Path,
        default=Path("results/phase_a_1p5b_math/pause_lr_lower_training_curves.png"),
    )
    parser.add_argument(
        "--prediction", type=Path,
        default=Path("results/phase_a_1p5b_math/pause_dilution_prediction.json"),
    )
    args = parser.parse_args()
    candidates = []
    for lr, tag in CANDIDATES:
        root = Path(f"results/phase_a_1p5b_math/family_lr/pause_uniform_B64/{tag}_steps342")
        paths = [root / f"seed_{seed}" / "summary.json" for seed in SEEDS]
        candidates.append(aggregate(lr, [_load(path, seed) for path, seed in zip(paths, SEEDS)], paths))
    prediction = json.loads(args.prediction.read_text(encoding="utf-8"))
    predicted_lr = float(prediction["predicted_pause_lr_if_pure_dilution"])
    valid = [row for row in candidates if all(value > 0 for value in row["seed_emission_rates"])]
    empirical_best = max(valid, key=lambda row: row["pooled_accuracy"])
    nearest = min(candidates, key=lambda row: abs(row["lr"] - predicted_lr))
    payload = {
        "schema_version": 1,
        "purpose": "Addendum-F lower pause-LR diagnostic before B selection",
        "optimizer_steps": 342,
        "pause_budget": 64,
        "run_seeds": list(SEEDS),
        "base_accuracy": BASE_ACCURACY,
        "selected_standard_accuracy": STANDARD_ACCURACY,
        "candidates": candidates,
        "binding_pause_lr_selection_deferred": True,
        "reason": "Review accuracy jointly with emission; no B sweep is auto-released.",
        "dilution_mechanism_test": {
            "prediction_file": str(args.prediction.resolve()),
            "predicted_pause_lr": predicted_lr,
            "nearest_tested_lr": nearest["lr"],
            "empirical_best_nonzero_emission_lr": empirical_best["lr"],
            "best_over_predicted_ratio": empirical_best["lr"] / predicted_lr,
            "discrete_prediction_hit": empirical_best["lr"] == nearest["lr"],
            "predeclared_reading": {
                "hit": "supports denominator dilution as the main cause",
                "miss": "indicates an additional mechanism beyond denominator dilution",
            },
        },
        "frozen_current_fact": {
            "lr": 1e-5,
            "accuracy": 0.4796666666666667,
            "delta_from_selected_standard": -0.05233333333333334,
            "emission_rate": 1.0,
            "pause_mean_nll": 0.04080422263331229,
            "non_pause_mean_nll": 0.037470390385015304,
            "truncation_rate": 0.0013333333333333333,
        },
    }
    lines = [
        "# Pause LR lower-range extension: B=64, 342 steps",
        "",
        "This report precedes the B sweep. It does not automatically select an LR or release B jobs.",
        "",
        "| LR | Seed accuracies | Pooled accuracy | Delta vs base | Delta vs standard | Seed emission | Mean pause count | Cap hits | Truncation |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in candidates:
        acc = ", ".join(f"{100*x:.2f}%" for x in row["seed_accuracies"])
        emission = ", ".join(f"{100*x:.2f}%" for x in row["seed_emission_rates"])
        lines.append(
            f"| {row['lr']:.0e} | {acc} | {100*row['pooled_accuracy']:.2f}% | "
            f"{100*row['delta_from_base']:+.2f} pp | {100*row['delta_from_selected_standard']:+.2f} pp | "
            f"{emission} | {row['pooled_mean_pause_count']:.2f} | {row['cap_activated_samples']} | "
            f"{100*row['truncation_rate']:.2f}% |"
        )
    lines.extend([
        "",
        "Frozen fact that later scans must not obscure: at LR 1e-5, diagnostically healthy "
        "pause_uniform B=64 trails selected standard by 5.23 pp.",
        "",
        f"Corpus-derived pure-dilution LR prediction: **{predicted_lr:.3g}**; nearest tested "
        f"candidate: **{nearest['lr']:.0e}**; empirical best among candidates with nonzero "
        f"emission: **{empirical_best['lr']:.0e}**.",
        f"Discrete prediction hit: **{empirical_best['lr'] == nearest['lr']}**.",
    ])
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for axis, (lr, tag) in zip(axes, CANDIDATES[:2]):
        for seed in SEEDS:
            path = Path(
                f"results/phase_a_1p5b_math/family_lr/pause_uniform_B64/{tag}_steps342/"
                f"seed_{seed}/training_position_nll.jsonl"
            )
            curve = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            if len(curve) != 342 or [row["step"] for row in curve] != list(range(1, 343)):
                raise ValueError(f"{path}: expected exactly steps 1..342")
            axis.plot(
                [row["step"] for row in curve], [row["pause_nll"] for row in curve],
                label=f"pause seed {seed}", linewidth=1.2,
            )
            axis.plot(
                [row["step"] for row in curve], [row["non_pause_nll"] for row in curve],
                label=f"non-pause seed {seed}", linewidth=1.0, linestyle="--",
            )
        axis.set_title(f"LR={lr:.0e}, B=64")
        axis.set_xlabel("optimizer step")
        axis.grid(alpha=0.25)
    axes[0].set_ylabel("teacher-forced token NLL")
    axes[1].legend(fontsize=7)
    figure.suptitle("Online training NLL by target position type")
    figure.tight_layout()
    args.output_plot.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output_plot, dpi=180)
    plt.close(figure)
    _write(args.output_json, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    _write(args.output_report, "\n".join(lines) + "\n")
    print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
