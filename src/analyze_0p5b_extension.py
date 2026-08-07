#!/usr/bin/env python3
"""Analyze the three-seed Qwen2.5-0.5B GSM8K/MATH-500 extension."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Iterable

from src.analyze_eval_truncation import (
    analyze_truncation_summaries,
    consolidate_generation_files,
)
from src.analyze_setting_scan import qualify_cell


CELLS = ("qwen25_0p5b_gsm8k", "qwen25_0p5b_math500")
SEEDS = (20260802, 20260803, 20260804)
PROBLEM_COUNTS = {"qwen25_0p5b_gsm8k": 400, "qwen25_0p5b_math500": 500}


def validate_extension_summaries(
    summaries: Iterable[dict[str, Any]],
) -> dict[str, Any]:
    summaries = list(summaries)
    for summary in summaries:
        cell = str(summary["cell"])
        if int(summary["problem_count"]) != PROBLEM_COUNTS.get(cell):
            raise ValueError(f"unexpected problem count for {cell}")
        if int(summary["samples_per_problem"]) != 5:
            raise ValueError("every 0.5B run must use five samples/problem")
    return analyze_truncation_summaries(
        summaries,
        expected_cells=CELLS,
        expected_seeds=SEEDS,
    )


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def render_markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# Addendum B.3: Qwen2.5-0.5B setting extension",
        "",
        "Phase A and all pause arms remained stopped. These cells measure the lower-capacity",
        "extension and do not override the predeclared 1.5B/MATH then 1.5B/GSM8K priority.",
        "",
        "## Frozen protocol",
        "",
        "- Three training/evaluation seeds: 20260802, 20260803, 20260804.",
        "- Five samples/problem/seed; GSM8K frozen 400 and complete MATH-500.",
        "- Standard full FT: LR 2e-6, 114 steps, global batch 64, constant scheduler,",
        "  zero warmup, max_length 2048, truncation=error.",
        f"- Shared evaluation max_new_tokens: {payload['truncation_gate']['shared_max_new_tokens']}.",
        "- C2 is reported as advisory; C1/C3/C4/C5/C6 bind eligibility.",
        "",
        "## Measurements",
        "",
        "| Cell | Base | Standard | Delta [95% CI] | Base unparseable | Base all-sample ceiling | Max tokens base/std | Truncation base/std | Eligible |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    trunc_by_key = {
        (row["cell"], row["arm"]): row
        for row in payload["truncation_gate"]["arms"]
    }
    for cell in payload["cells"]:
        name = cell["cell"]
        delta = cell["standard_minus_base"]
        base_trunc = trunc_by_key[(name, "base")]["pooled_truncation_rate"]
        standard_trunc = trunc_by_key[(name, "standard")]["pooled_truncation_rate"]
        maxima = payload["max_generated_tokens"][name]
        lines.append(
            f"| {name} | {100 * cell['base']['accuracy']:.2f}% | "
            f"{100 * cell['standard']['accuracy']:.2f}% | "
            f"{100 * delta['point_difference']:+.2f} "
            f"[{100 * delta['ci95_low']:+.2f}, {100 * delta['ci95_high']:+.2f}] pp | "
            f"{100 * cell['base']['unparseable_rate']:.2f}% | "
            f"{100 * cell['base']['all_samples_correct_problem_fraction']:.2f}% | "
            f"{maxima['base']}/{maxima['standard']} | "
            f"{100 * base_trunc:.2f}%/{100 * standard_trunc:.2f}% | "
            f"{'YES' if cell['eligible'] else 'NO'} |"
        )
    lines.extend(["", "## Criterion-by-criterion values", ""])
    for cell in payload["cells"]:
        lines.extend([f"### {cell['cell']}", ""])
        for index, item in enumerate(cell["criteria"].values(), start=1):
            if index == 5:
                actual = (
                    f"delta={100 * item['value']:+.3f} pp, CI "
                    f"[{100 * item['ci95_low']:+.3f}, {100 * item['ci95_high']:+.3f}] pp"
                )
            elif index == 6:
                actual = f"{item['count']}/{item['denominator']}={100 * item['value']:.3f}%"
            else:
                actual = f"{100 * item['value']:.3f}%"
            role = "advisory" if item["advisory"] else "binding"
            lines.append(
                f"{index}. **{'PASS' if item['passed'] else 'FAIL'}** ({role}) — "
                f"{actual}; required `{item['threshold']}`."
            )
        lines.append("")
    lines.extend(
        [
            "## Truncation verdict",
            "",
            f"**{'PASS' if payload['truncation_gate']['all_arms_below_2pct'] else 'FAIL'}**: "
            "every pooled arm must be strictly below 2%.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-report", type=Path, required=True)
    parser.add_argument("--all-generations", type=Path, required=True)
    parser.add_argument("--prune-run-generations", action="store_true")
    args = parser.parse_args()

    repo = args.repo.resolve()
    summary_paths = sorted(args.result_root.glob("*/*/seed_*/summary.json"))
    summaries = [json.loads(path.read_text()) for path in summary_paths]
    truncation = validate_extension_summaries(summaries)

    def paths(cell: str, arm: str) -> list[Path]:
        return [
            args.result_root / cell / arm / f"seed_{seed}" / "generations.jsonl"
            for seed in SEEDS
        ]

    teacher_paths = {
        "qwen25_0p5b_gsm8k": repo / "data/stage1_3000_seed20260801/summary.json",
        "qwen25_0p5b_math500": repo / "data/stage1_math_full/summary.json",
    }
    cells = []
    maxima: dict[str, dict[str, int]] = {}
    all_paths: list[Path] = []
    for cell_name in CELLS:
        base_paths = paths(cell_name, "base")
        standard_paths = paths(cell_name, "standard")
        expected_rows = PROBLEM_COUNTS[cell_name] * 5
        for path in base_paths + standard_paths:
            actual_rows = sum(1 for line in path.open(encoding="utf-8") if line.strip())
            if actual_rows != expected_rows:
                raise ValueError(f"{path} has {actual_rows} rows, expected {expected_rows}")
        teacher = json.loads(teacher_paths[cell_name].read_text())
        cell = qualify_cell(
            name=cell_name,
            benchmark="GSM8K" if cell_name.endswith("gsm8k") else "MATH-500 full difficulty",
            teacher_retention=float(teacher["retention_rate"]),
            teacher_first_attempt_accuracy=teacher.get("first_attempt_accuracy"),
            base_paths=base_paths,
            standard_paths=standard_paths,
            c2_advisory=True,
        )
        cells.append(cell)
        maxima[cell_name] = {
            arm: max(
                int(row["generated_token_count"])
                for path in paths(cell_name, arm)
                for row in read_jsonl(path)
            )
            for arm in ("base", "standard")
        }
        all_paths.extend(base_paths + standard_paths)
    consolidation = consolidate_generation_files(
        all_paths,
        args.all_generations,
        prune_inputs=args.prune_run_generations,
    )
    if consolidation["row_count"] != 27000:
        raise ValueError(
            f"consolidated {consolidation['row_count']} rows, expected 27000"
        )
    for cell in cells:
        cell["base"]["generation_files"] = [str(args.all_generations.resolve())]
        cell["standard"]["generation_files"] = [str(args.all_generations.resolve())]
    payload = {
        "schema_version": 1,
        "phase_a_paused": True,
        "cells": cells,
        "truncation_gate": truncation,
        "max_generated_tokens": maxima,
        "consolidation": consolidation,
        "summary_files": [str(path.resolve()) for path in summary_paths],
    }
    write_json_atomic(args.output_json, payload)
    args.output_report.parent.mkdir(parents=True, exist_ok=True)
    args.output_report.write_text(render_markdown(payload), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)
    return 0 if truncation["all_arms_below_2pct"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
