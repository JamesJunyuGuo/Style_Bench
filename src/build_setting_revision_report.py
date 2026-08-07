#!/usr/bin/env python3
"""Build the final Addendum-B setting-qualification report."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from src.analyze_setting_scan import qualify_cell


def select_predeclared_setting(
    *, powered_math_eligible: bool, fallback_gsm_eligible: bool
) -> str | None:
    if powered_math_eligible:
        return "qwen25_1p5b_math500"
    if fallback_gsm_eligible:
        return "qwen25_1p5b_gsm8k"
    return None


def render_decision(selected: str | None) -> str:
    if selected == "qwen25_1p5b_math500":
        outcome = "The powered 1.5B/MATH cell is eligible and is selected."
    elif selected == "qwen25_1p5b_gsm8k":
        outcome = "Powered 1.5B/MATH is ineligible; the revised 1.5B/GSM8K fallback is selected."
    else:
        outcome = "Neither powered 1.5B/MATH nor the revised 1.5B/GSM8K fallback is eligible."
    return (
        "## Final predeclared setting decision\n\n"
        f"{outcome}\n\n"
        "C2 is advisory and does not independently veto a cell. This correction was "
        "triggered by the borderline 1.5B/GSM8K C2 failure: C2 overlaps the direct "
        "headroom measure C6, while weakness/engagement is measured by C4. Eligibility "
        "therefore binds on C1/C3/C4/C5/C6. The priority remains 1.5B/MATH first and "
        "1.5B/GSM8K second; the 0.5B extension is reported but does not override that "
        "predeclared order. Phase A and all pause arms remain paused.\n"
    )


def _paths(root: Path, arm: str) -> list[Path]:
    return [
        root / arm / f"seed_{seed}" / "generations.jsonl"
        for seed in (20260802, 20260803)
    ]


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    os.replace(temporary, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-report", type=Path, required=True)
    args = parser.parse_args()
    repo = args.repo.resolve()

    truncation_path = repo / "results/setting_scan_reval_mt2048_truncation.json"
    power_path = repo / "results/math500_power_1p5b.json"
    extension_path = repo / "results/setting_scan_0p5b_extension.json"
    truncation = json.loads(truncation_path.read_text())
    power = json.loads(power_path.read_text())
    extension = json.loads(extension_path.read_text())
    gsm_teacher = json.loads(
        (repo / "data/stage1_3000_seed20260801/summary.json").read_text()
    )
    gsm_root = repo / "results/setting_scan/qwen25_1p5b_gsm8k"
    fallback = qualify_cell(
        name="qwen25_1p5b_gsm8k",
        benchmark="GSM8K frozen 400",
        teacher_retention=float(gsm_teacher["retention_rate"]),
        teacher_first_attempt_accuracy=gsm_teacher.get("first_attempt_accuracy"),
        base_paths=_paths(gsm_root, "base"),
        standard_paths=_paths(gsm_root, "standard"),
        c2_advisory=True,
    )
    powered_eligible = bool(power["cell"]["eligible"])
    selected = select_predeclared_setting(
        powered_math_eligible=powered_eligible,
        fallback_gsm_eligible=bool(fallback["eligible"]),
    )
    payload = {
        "schema_version": 1,
        "phase_a_paused": True,
        "binding_criteria": [1, 3, 4, 5, 6],
        "criterion_2_role": "advisory",
        "selected_cell": selected,
        "powered_1p5b_math": power["cell"],
        "fallback_1p5b_gsm8k": fallback,
        "extension_0p5b": extension["cells"],
        "shared_truncation_gate": {
            "initial_four_cells": truncation["all_arms_below_2pct"],
            "powered_math": power["truncation_gate"]["all_arms_below_2pct"],
            "extension_0p5b": extension["truncation_gate"]["all_arms_below_2pct"],
            "shared_max_new_tokens": 2048,
        },
        "source_artifacts": [str(path) for path in (truncation_path, power_path, extension_path)],
    }
    write_json_atomic(args.output_json, payload)

    sections = [
        "# SPEC Addendum B final setting-qualification report\n",
        render_decision(selected),
        "\n## Consolidated source reports\n",
    ]
    for title, path in (
        ("Shared 2048-token truncation repair", repo / "results/setting_scan_reval_mt2048_truncation.md"),
        ("Powered 1.5B/MATH MATH-500 cell", repo / "results/math500_power_1p5b_report.md"),
        ("0.5B GSM8K/MATH extension", repo / "results/setting_scan_0p5b_extension_report.md"),
    ):
        sections.extend([f"\n### {title}\n", path.read_text()])
    args.output_report.parent.mkdir(parents=True, exist_ok=True)
    args.output_report.write_text("\n".join(sections), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
