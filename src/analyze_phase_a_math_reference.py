#!/usr/bin/env python3
"""Analyze the Addendum-C 4096-token 1.5B/MATH base/standard reference."""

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


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    os.replace(temporary, path)


def _render(payload: dict[str, Any]) -> str:
    cell = payload["cell"]
    delta = cell["standard_minus_base"]
    trunc = payload["truncation"]
    lines = [
        "# Phase-A 1.5B/MATH reference at 4096",
        "",
        "This is a base-versus-standard reference only. No pause arm was trained.",
        "",
        "## Frozen protocol",
        "",
        "- Student: Qwen2.5-1.5B-Instruct with one mean-initialized `<pause>` token.",
        "- Train data: all 6434 retained full-difficulty MATH teacher traces.",
        "- Standard: full FT, LR 2e-6, 114 optimizer steps, global batch 64,",
        "  constant scheduler, zero warmup, max_length 4096, truncation=error.",
        "- Evaluation: all 500 MATH-500 problems, seeds 20260802/20260803/20260804,",
        "  five samples/problem/seed, temperature 0.7, max_new_tokens 4096.",
        "",
        "## Result",
        "",
        f"- Base accuracy: **{100 * cell['base']['accuracy']:.2f}%**.",
        f"- Standard accuracy: **{100 * cell['standard']['accuracy']:.2f}%**.",
        f"- Standard - base: **{100 * delta['point_difference']:+.2f} pp**, 95% CI "
        f"**[{100 * delta['ci95_low']:+.2f}, {100 * delta['ci95_high']:+.2f}] pp**.",
        f"- Shared-limit truncation gate: **{'PASS' if trunc['all_arms_below_2pct'] else 'FAIL'}**.",
        "",
        "| Arm | Pooled truncation | Maximum generated tokens |",
        "|---|---:|---:|",
    ]
    for arm in trunc["arms"]:
        lines.append(
            f"| {arm['arm']} | {100 * arm['pooled_truncation_rate']:.2f}% "
            f"({arm['pooled_truncated_count']}/{arm['pooled_sample_count']}) | "
            f"{payload['max_generated_tokens'][arm['arm']]} |"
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
        summaries, expected_cells=(CELL,), expected_seeds=SEEDS
    )
    if truncation["shared_max_new_tokens"] != 4096:
        raise ValueError("reference evaluation did not use max_new_tokens=4096")
    for summary in summaries:
        if int(summary["problem_count"]) != 500 or int(summary["samples_per_problem"]) != 5:
            raise ValueError("every reference run must be 500 problems x five samples")

    def paths(arm: str) -> list[Path]:
        return [
            args.result_root / CELL / arm / f"seed_{seed}" / "generations.jsonl"
            for seed in SEEDS
        ]

    base_paths = paths("base")
    standard_paths = paths("standard")
    all_paths = base_paths + standard_paths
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
    max_generated = {
        arm: max(
            int(row["generated_token_count"])
            for path in paths(arm)
            for row in _read_jsonl(path)
        )
        for arm in ("base", "standard")
    }
    consolidation = consolidate_generation_files(
        all_paths,
        args.all_generations,
        expected_rows_per_file=2500,
        prune_inputs=args.prune_run_generations,
    )
    train_manifest = json.loads(
        (repo / "data/phase_a_1p5b_math/train_standard_4096_manifest.json").read_text()
    )
    if (
        train_manifest["max_length"] != 4096
        or train_manifest["train_count"] != 6434
        or train_manifest["overlength_excluded_count"] != 0
    ):
        raise ValueError("4096 standard training manifest is inconsistent")
    payload = {
        "schema_version": 1,
        "phase_a_started": False,
        "reference_only": True,
        "cell": cell,
        "truncation": truncation,
        "max_generated_tokens": max_generated,
        "training_manifest": train_manifest,
        "consolidation": consolidation,
        "summary_files": [str(path.resolve()) for path in summary_paths],
    }
    _write_json_atomic(args.output_json, payload)
    args.output_report.parent.mkdir(parents=True, exist_ok=True)
    args.output_report.write_text(_render(payload), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)
    return 0 if truncation["all_arms_below_2pct"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
