#!/usr/bin/env python3
"""Apply every preregistered SPEC Addendum-A cell-qualification criterion."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def summarize_arm(paths: list[Path]) -> dict[str, Any]:
    records = [row for path in paths for row in read_jsonl(path)]
    if not records:
        raise ValueError("no generation records")
    by_problem: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        by_problem[row["problem_id"]].append(row)
    sample_counts = {len(rows) for rows in by_problem.values()}
    if len(sample_counts) != 1:
        raise ValueError("unequal samples per problem")
    outcomes = Counter(row["outcome"] for row in records)
    per_problem_accuracy = {
        problem_id: sum(row["outcome"] == "correct" for row in rows) / len(rows)
        for problem_id, rows in by_problem.items()
    }
    all_correct = sum(
        all(row["outcome"] == "correct" for row in rows)
        for rows in by_problem.values()
    )
    return {
        "problem_count": len(by_problem),
        "sample_count": len(records),
        "samples_per_problem": sample_counts.pop(),
        "accuracy": outcomes["correct"] / len(records),
        "unparseable_rate": outcomes["unparseable"] / len(records),
        "outcome_counts": dict(outcomes),
        "all_samples_correct_problem_count": all_correct,
        "all_samples_correct_problem_fraction": all_correct / len(by_problem),
        "per_problem_accuracy": per_problem_accuracy,
        "generation_files": [str(path.resolve()) for path in paths],
    }


def paired_bootstrap(
    base: dict[str, float],
    standard: dict[str, float],
    *,
    seed: int = 20260802,
    replicates: int = 10000,
) -> dict[str, Any]:
    if set(base) != set(standard):
        raise ValueError("base and standard problem sets differ")
    problem_ids = sorted(base)
    differences = np.asarray([standard[key] - base[key] for key in problem_ids])
    rng = np.random.default_rng(seed)
    samples = rng.integers(0, len(differences), size=(replicates, len(differences)))
    boot = differences[samples].mean(axis=1)
    low, high = np.quantile(boot, [0.025, 0.975])
    return {
        "point_difference": float(differences.mean()),
        "ci95_low": float(low),
        "ci95_high": float(high),
        "bootstrap_seed": seed,
        "bootstrap_replicates": replicates,
    }


def qualify_cell(
    *,
    name: str,
    benchmark: str,
    teacher_retention: float,
    teacher_first_attempt_accuracy: float | None,
    base_paths: list[Path],
    standard_paths: list[Path],
    c2_advisory: bool = False,
) -> dict[str, Any]:
    base = summarize_arm(base_paths)
    standard = summarize_arm(standard_paths)
    bootstrap = paired_bootstrap(
        base["per_problem_accuracy"], standard["per_problem_accuracy"]
    )
    gap = teacher_retention - base["accuracy"]
    criteria = {
        "1_teacher_retention_ge_70pct": {
            "value": teacher_retention,
            "threshold": ">= 0.70",
            "passed": teacher_retention >= 0.70,
        },
        "2_base_accuracy_25_to_60pct": {
            "value": base["accuracy"],
            "threshold": "0.25 <= value <= 0.60",
            "passed": 0.25 <= base["accuracy"] <= 0.60,
        },
        "3_teacher_minus_student_ge_25pp": {
            "value": gap,
            "threshold": ">= 0.25",
            "passed": gap >= 0.25,
            "definition": "teacher retention minus pooled base sample accuracy",
        },
        "4_base_unparseable_lt_5pct": {
            "value": base["unparseable_rate"],
            "threshold": "< 0.05",
            "passed": base["unparseable_rate"] < 0.05,
        },
        "5_standard_minus_base_ci_strictly_positive": {
            "value": bootstrap["point_difference"],
            "ci95_low": bootstrap["ci95_low"],
            "ci95_high": bootstrap["ci95_high"],
            "threshold": "paired problem-bootstrap ci95_low > 0",
            "passed": bootstrap["ci95_low"] > 0.0,
        },
        "6_base_all_samples_solved_lt_50pct": {
            "value": base["all_samples_correct_problem_fraction"],
            "threshold": "< 0.50",
            "passed": base["all_samples_correct_problem_fraction"] < 0.50,
            "count": base["all_samples_correct_problem_count"],
            "denominator": base["problem_count"],
        },
    }
    for index, item in enumerate(criteria.values(), start=1):
        item["advisory"] = bool(index == 2 and c2_advisory)
        item["binding"] = not item["advisory"]
    binding_criteria = [
        index
        for index, item in enumerate(criteria.values(), start=1)
        if item["binding"]
    ]
    # Keep JSON compact; the per-problem vectors only serve the paired bootstrap.
    base.pop("per_problem_accuracy")
    standard.pop("per_problem_accuracy")
    return {
        "cell": name,
        "benchmark": benchmark,
        "teacher_retention": teacher_retention,
        "teacher_first_attempt_accuracy": teacher_first_attempt_accuracy,
        "base": base,
        "standard": standard,
        "standard_minus_base": bootstrap,
        "teacher_minus_base": gap,
        "criteria": criteria,
        "binding_criteria": binding_criteria,
        "eligible": all(
            item["passed"] for item in criteria.values() if item["binding"]
        ),
    }


def _paths(root: Path, cell: str, arm: str) -> list[Path]:
    return [
        root / cell / arm / f"seed_{seed}" / "generations.jsonl"
        for seed in (20260802, 20260803)
    ]


def build_cells(repo: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    gsm_teacher = json.loads(
        (repo / "data/stage1_3000_seed20260801/summary.json").read_text()
    )
    math_teacher = json.loads(
        (repo / "data/stage1_math_full/summary.json").read_text()
    )
    result_root = repo / "results/setting_scan"
    definitions = [
        {
            "name": "qwen25_1p5b_gsm8k",
            "benchmark": "GSM8K",
            "teacher": gsm_teacher,
            "base": _paths(result_root, "qwen25_1p5b_gsm8k", "base"),
            "standard": _paths(result_root, "qwen25_1p5b_gsm8k", "standard"),
        },
        {
            "name": "qwen25_3b_gsm8k",
            "benchmark": "GSM8K",
            "teacher": gsm_teacher,
            "base": _paths(repo / "results/phase_a/precondition", "", "base"),
            "standard": _paths(
                repo / "results/phase_a/standard_diagnostic_test/lr2em6_steps114",
                "",
                "",
            ),
        },
        *[
            {
                "name": f"qwen25_{size}_math_full",
                "benchmark": "MATH full difficulty",
                "teacher": math_teacher,
                "base": _paths(result_root, f"qwen25_{size}_math_full", "base"),
                "standard": _paths(result_root, f"qwen25_{size}_math_full", "standard"),
            }
            for size in ("1p5b", "3b")
        ],
    ]
    cells = []
    for definition in definitions:
        teacher = definition["teacher"]
        cells.append(
            qualify_cell(
                name=definition["name"],
                benchmark=definition["benchmark"],
                teacher_retention=float(teacher["retention_rate"]),
                teacher_first_attempt_accuracy=teacher.get("first_attempt_accuracy"),
                base_paths=definition["base"],
                standard_paths=definition["standard"],
            )
        )
    return cells, math_teacher


def render_markdown(payload: dict[str, Any]) -> str:
    setting_manifest = payload.get("setting_scan_manifest", {})
    overlength_details = ", ".join(
        f"{row['problem_id']} ({row['sft_standard_token_length']} tokens)"
        for row in setting_manifest.get("overlength_excluded", [])
    ) or "none"
    lines = [
        "# SPEC Addendum A setting-qualification report",
        "",
        "Phase A pause arms remained stopped throughout this selection scan. The cell",
        "selection uses only whether standard distillation transfers capability; it uses",
        "no pause-arm result.",
        "",
        "## Frozen protocol",
        "",
        "- Grid: Qwen2.5-{1.5B,3B}-Instruct x {GSM8K,MATH full difficulty}.",
        "- Standard SFT: full-model fine-tuning, LR 2e-6, constant scheduler, zero warmup,",
        "  114 optimizer steps, global batch 64, max_length 2048, truncation=error.",
        "- Evaluation: 400 fixed problems per benchmark, 3 samples/problem at each of",
        "  run seeds 20260802 and 20260803 (6 pooled samples/problem), temperature 0.7.",
        "- Significance: paired problem bootstrap, seed 20260802, 10,000 replicates.",
        f"- MATH standard train: {setting_manifest.get('train_count', 'unknown')} traces after "
        f"excluding {setting_manifest.get('overlength_excluded_count', 'unknown')} retained "
        "trace(s) above the frozen 2048-token limit; no truncation was used. Excluded: "
        f"{overlength_details}.",
        "",
        "## Full-difficulty MATH teacher retention",
        "",
        "| Level | Attempted | Retained | Retention | First-attempt accuracy |",
        "|---|---:|---:|---:|---:|",
    ]
    math_teacher = payload["math_teacher"]
    for level, row in math_teacher["retention_by_level"].items():
        lines.append(
            f"| {level} | {row['attempted']} | {row['retained']} | "
            f"{100 * row['retention_rate']:.2f}% | {100 * row['first_attempt_accuracy']:.2f}% |"
        )
    lines.extend(
        [
            f"| **Overall** | **{math_teacher['attempted_problems']}** | "
            f"**{math_teacher['retained_problems']}** | "
            f"**{100 * math_teacher['retention_rate']:.2f}%** | "
            f"**{100 * math_teacher['first_attempt_accuracy']:.2f}%** |",
            "",
            f"Pipeline audit: {math_teacher.get('grader_startup_timeouts_archived_and_excluded', 0)} "
            "grader-process startup timeouts were archived and excluded from answer-attempt "
            f"budgets; {math_teacher.get('transport_errors_archived_and_excluded', 0)} exhausted "
            "transport-retry records were handled the same way. Actual symbolic-grade timeouts "
            "remain counted separately.",
            "",
            "## Cell measurements and all six preregistered criteria",
            "",
            "Teacher-student gap is defined as correctness-filtered teacher retention minus",
            "pooled base sample accuracy, matching the Stage-1 capability measurement.",
            "",
            "| Cell | Teacher retention | Base | Standard | Delta [95% CI] | Unparseable | Truncated base/std | Base all-sample ceiling | C1 | C2 | C3 | C4 | C5 | C6 | Eligible |",
            "|---|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|",
        ]
    )
    for cell in payload["cells"]:
        c = cell["criteria"]
        marks = ["PASS" if item["passed"] else "FAIL" for item in c.values()]
        delta = cell["standard_minus_base"]
        base_truncated = cell["base"]["outcome_counts"].get("truncated", 0) / cell["base"]["sample_count"]
        standard_truncated = cell["standard"]["outcome_counts"].get("truncated", 0) / cell["standard"]["sample_count"]
        lines.append(
            f"| {cell['cell']} | {100 * cell['teacher_retention']:.2f}% | "
            f"{100 * cell['base']['accuracy']:.2f}% | {100 * cell['standard']['accuracy']:.2f}% | "
            f"{100 * delta['point_difference']:+.2f} "
            f"[{100 * delta['ci95_low']:+.2f}, {100 * delta['ci95_high']:+.2f}] pp | "
            f"{100 * cell['base']['unparseable_rate']:.2f}% | "
            f"{100 * base_truncated:.2f}%/{100 * standard_truncated:.2f}% | "
            f"{cell['base']['all_samples_correct_problem_count']}/{cell['base']['problem_count']} "
            f"({100 * cell['base']['all_samples_correct_problem_fraction']:.2f}%) | "
            + " | ".join(marks)
            + f" | {'YES' if cell['eligible'] else 'NO'} |"
        )
    lines.extend(["", "### Criterion-by-criterion actual values", ""])
    for cell in payload["cells"]:
        lines.append(f"#### {cell['cell']}")
        lines.append("")
        for index, item in enumerate(cell["criteria"].values(), start=1):
            if index == 5:
                actual = (
                    f"delta={100 * item['value']:+.3f} pp, 95% CI "
                    f"[{100 * item['ci95_low']:+.3f}, {100 * item['ci95_high']:+.3f}] pp"
                )
            elif index == 6:
                actual = (
                    f"{item['count']}/{item['denominator']} = {100 * item['value']:.3f}%"
                )
            else:
                actual = f"{100 * item['value']:.3f}%"
            lines.append(
                f"{index}. **{'PASS' if item['passed'] else 'FAIL'}** — {actual}; "
                f"required `{item['threshold']}`."
            )
        lines.append("")
    if payload["selected_cell"] is None:
        lines.extend(
            [
                "## Decision",
                "",
                "No cell satisfies all six criteria. Stop: Phase A remains paused. This is a",
                "failure of this correctness-filtered distillation setting to establish a",
                "qualified transfer regime, not evidence against the pause hypothesis.",
            ]
        )
    else:
        lines.extend(
            [
                "## Decision",
                "",
                f"Selected cell: **{payload['selected_cell']}** (eligible cell with largest standard-base delta).",
            ]
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument(
        "--output-json", type=Path, default=Path("results/setting_scan_addendum_a.json")
    )
    parser.add_argument(
        "--output-report",
        type=Path,
        default=Path("results/setting_scan_addendum_a_report.md"),
    )
    args = parser.parse_args()
    repo = args.repo.resolve()
    cells, math_teacher = build_cells(repo)
    setting_scan_manifest = json.loads(
        (repo / "data/setting_scan/manifest.json").read_text()
    )
    eligible = [cell for cell in cells if cell["eligible"]]
    selected = (
        max(eligible, key=lambda cell: cell["standard_minus_base"]["point_difference"])["cell"]
        if eligible
        else None
    )
    payload = {
        "schema_version": 1,
        "selection_role": "Addendum A precondition only; no pause-arm results",
        "cells": cells,
        "math_teacher": math_teacher,
        "setting_scan_manifest": setting_scan_manifest,
        "selected_cell": selected,
        "stop_no_eligible_cell": selected is None,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output_json.with_suffix(args.output_json.suffix + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    os.replace(temporary, args.output_json)
    args.output_report.write_text(render_markdown(payload))
    print(json.dumps({"selected_cell": selected, "eligible_cells": [c["cell"] for c in eligible]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
