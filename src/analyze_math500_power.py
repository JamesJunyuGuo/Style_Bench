#!/usr/bin/env python3
"""Analyze the powered 1.5B/MATH MATH-500 qualification cell."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from src.analyze_eval_truncation import (
    analyze_truncation_summaries,
    consolidate_generation_files,
)
from src.analyze_setting_scan import qualify_cell


CELL = "qwen25_1p5b_math500"
SEEDS = (20260802, 20260803, 20260804)


def decide_power_result(
    cell: dict[str, Any], *, previous_interval: dict[str, float]
) -> dict[str, Any]:
    current = cell["standard_minus_base"]
    previous_width = previous_interval["ci95_high"] - previous_interval["ci95_low"]
    new_width = current["ci95_high"] - current["ci95_low"]
    return {
        "criterion_5_changed": False,
        "criterion_5_rule": "paired problem-bootstrap ci95_low > 0",
        "criterion_5_passed": bool(
            cell["criteria"]["5_standard_minus_base_ci_strictly_positive"]["passed"]
        ),
        "previous_ci_width": previous_width,
        "new_ci_width": new_width,
        "ci_width_change": new_width - previous_width,
        "ci_width_reduction_fraction": (
            (previous_width - new_width) / previous_width if previous_width else None
        ),
        "selection_priority_decision": (
            "select_1p5b_math" if cell["eligible"] else "consider_1p5b_gsm8k"
        ),
    }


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
    cell = payload["cell"]
    delta = cell["standard_minus_base"]
    power = payload["power_comparison"]
    trunc = payload["truncation_gate"]
    lines = [
        "# Addendum B.2: powered 1.5B/MATH qualification",
        "",
        "Phase A and all pause arms remained stopped. This run changes statistical power,",
        "not the C5 threshold.",
        "",
        "## Frozen protocol",
        "",
        "- Dataset: complete HuggingFaceH4/MATH-500 test split, 500 unique problems.",
        "- Seeds: 20260802, 20260803, 20260804; five samples/problem/seed.",
        "- Standard: full FT, LR 2e-6, 114 optimizer steps, constant scheduler, zero",
        "  warmup, global batch 64, max_length 2048, truncation=error.",
        f"- Shared evaluation max_new_tokens: {trunc['shared_max_new_tokens']}.",
        "- Inference: temperature 0.7; paired 10,000-replicate problem bootstrap with",
        "  bootstrap seed 20260802.",
        "- Eligibility binds on C1/C3/C4/C5/C6. C2 remains displayed but advisory.",
        "  This correction was triggered by the borderline 1.5B/GSM8K C2 failure because",
        "  C2 overlaps C6, while C6 directly measures ceiling and C4 measures engagement.",
        "",
        "## Truncation gate",
        "",
        f"Overall: **{'PASS' if trunc['all_arms_below_2pct'] else 'FAIL'}**. Every pooled",
        "arm must be strictly below 2%.",
        "",
        "| Arm | Seed rates | Pooled | Maximum generated tokens |",
        "|---|---:|---:|---:|",
    ]
    for row in trunc["arms"]:
        seed_rates = ", ".join(
            f"{seed}: {100 * rate:.2f}%"
            for seed, rate in row["seed_truncation_rates"].items()
        )
        lines.append(
            f"| {row['arm']} | {seed_rates} | {100 * row['pooled_truncation_rate']:.2f}% "
            f"({row['pooled_truncated_count']}/{row['pooled_sample_count']}) | "
            f"{payload['max_generated_tokens'][row['arm']]} |"
        )
    lines.extend(
        [
            "",
            "## Powered result",
            "",
            f"- Base accuracy: **{100 * cell['base']['accuracy']:.2f}%**.",
            f"- Standard accuracy: **{100 * cell['standard']['accuracy']:.2f}%**.",
            f"- Standard - base: **{100 * delta['point_difference']:+.2f} pp**, 95% CI "
            f"**[{100 * delta['ci95_low']:+.2f}, {100 * delta['ci95_high']:+.2f}] pp**.",
            f"- Old CI width: {100 * power['previous_ci_width']:.2f} pp; new CI width: "
            f"{100 * power['new_ci_width']:.2f} pp.",
            f"- C5: **{'PASS' if power['criterion_5_passed'] else 'FAIL'}**; criterion unchanged.",
            "",
            "## All six criteria",
            "",
            "| Criterion | Actual | Rule | Role | Result |",
            "|---|---:|---|---|---|",
        ]
    )
    for index, item in enumerate(cell["criteria"].values(), start=1):
        if index == 5:
            actual = (
                f"delta {100 * item['value']:+.2f} pp, CI "
                f"[{100 * item['ci95_low']:+.2f}, {100 * item['ci95_high']:+.2f}] pp"
            )
        elif index == 6:
            actual = f"{item['count']}/{item['denominator']} ({100 * item['value']:.2f}%)"
        else:
            actual = f"{100 * item['value']:.2f}%"
        role = "advisory" if item["advisory"] else "binding"
        lines.append(
            f"| C{index} | {actual} | `{item['threshold']}` | {role} | "
            f"{'PASS' if item['passed'] else 'FAIL'} |"
        )
    lines.extend(
        [
            "",
            "## Predeclared priority decision",
            "",
            f"**{power['selection_priority_decision']}**. The 0.5B extension has not yet been",
            "used to alter this priority. Phase A remains paused.",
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
    truncation = analyze_truncation_summaries(
        summaries,
        expected_cells=(CELL,),
        expected_seeds=SEEDS,
    )
    for summary in summaries:
        if int(summary["problem_count"]) != 500:
            raise ValueError("every MATH-500 run must contain 500 problems")
        if int(summary["samples_per_problem"]) != 5:
            raise ValueError("every MATH-500 run must use five samples/problem")

    def paths(arm: str) -> list[Path]:
        return [
            args.result_root / CELL / arm / f"seed_{seed}" / "generations.jsonl"
            for seed in SEEDS
        ]

    base_paths = paths("base")
    standard_paths = paths("standard")
    all_paths = base_paths + standard_paths
    max_generated = {
        arm: max(
            int(row["generated_token_count"])
            for path in paths(arm)
            for row in read_jsonl(path)
        )
        for arm in ("base", "standard")
    }
    teacher = json.loads((repo / "data/stage1_math_full/summary.json").read_text())
    cell = qualify_cell(
        name=CELL,
        benchmark="MATH-500 full difficulty",
        teacher_retention=float(teacher["retention_rate"]),
        teacher_first_attempt_accuracy=teacher.get("first_attempt_accuracy"),
        base_paths=base_paths,
        standard_paths=standard_paths,
        c2_advisory=True,
    )
    prior = json.loads((repo / "results/setting_scan_addendum_a.json").read_text())
    previous_cell = next(
        item for item in prior["cells"] if item["cell"] == "qwen25_1p5b_math_full"
    )
    power = decide_power_result(
        cell, previous_interval=previous_cell["standard_minus_base"]
    )
    if not truncation["all_arms_below_2pct"]:
        power["selection_priority_decision"] = "truncation_gate_failed_raise_shared_limit"
    consolidation = consolidate_generation_files(
        all_paths,
        args.all_generations,
        expected_rows_per_file=2500,
        prune_inputs=args.prune_run_generations,
    )
    cell["base"]["generation_files"] = [str(args.all_generations.resolve())]
    cell["standard"]["generation_files"] = [str(args.all_generations.resolve())]
    payload = {
        "schema_version": 1,
        "phase_a_paused": True,
        "math500_manifest": json.loads(
            (repo / "data/setting_scan_math500/manifest.json").read_text()
        ),
        "cell": cell,
        "truncation_gate": truncation,
        "max_generated_tokens": max_generated,
        "power_comparison": power,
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
