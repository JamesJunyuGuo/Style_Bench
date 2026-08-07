#!/usr/bin/env python3
"""Audit 1.5B-minus-14B excess NLL on MATH, including boxed-answer effects."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any


GSM8K_BASELINE = {
    "source": "results/excess_nll_sign_diagnostic.md",
    "overall_mean_excess_nll": -0.2037,
    "final_step_mean_excess_nll": -1.8622,
    "nonfinal_step_mean_excess_nll": -0.0306,
    "global_spearman_student_reference": 0.9563,
    "median_within_trace_spearman": 0.9451,
}


def _read_jsonl_by_id(path: Path) -> dict[str, dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    return {row["problem_id"]: row for row in rows}


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def boxed_step_breakdown(
    traces: dict[str, dict[str, Any]], signals: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    groups: dict[str, list[tuple[float, float, float]]] = {
        key: []
        for key in (
            "all",
            "boxed",
            "nonboxed",
            "final",
            "nonfinal",
            "final_boxed",
            "final_nonboxed",
        )
    }
    final_boxed_traces = 0
    selected_boxed = {"nll": 0, "excess_nll": 0, "depth_sat": 0}
    selected_total = {key: 0 for key in selected_boxed}
    selection_fields = {
        "nll": "selected_step_indices_nll",
        "excess_nll": "selected_step_indices_excess",
        "depth_sat": "selected_step_indices_depth",
    }
    for problem_id in sorted(set(traces).intersection(signals)):
        trace = traces[problem_id]
        signal = signals[problem_id]
        if signal.get("status") != "ok":
            continue
        lines = trace["step_lines"]
        if len(lines) != signal["n_steps"]:
            raise ValueError(f"{problem_id}: trace/signal step mismatch")
        boxed_indices = {
            index
            for index, line in enumerate(lines)
            if "\\boxed{" in line or "\\fbox{" in line
        }
        if len(lines) - 1 in boxed_indices:
            final_boxed_traces += 1
        for index, (_line, student, reference, excess) in enumerate(
            zip(
                lines,
                signal["step_nll"],
                signal["step_reference_nll"],
                signal["step_excess_nll"],
                strict=True,
            )
        ):
            triple = (float(student), float(reference), float(excess))
            is_boxed = index in boxed_indices
            is_final = index == len(lines) - 1
            groups["all"].append(triple)
            groups["boxed" if is_boxed else "nonboxed"].append(triple)
            groups["final" if is_final else "nonfinal"].append(triple)
            if is_final:
                groups["final_boxed" if is_boxed else "final_nonboxed"].append(triple)
        for label, field in selection_fields.items():
            indices = signal[field]
            selected_total[label] += len(indices)
            selected_boxed[label] += sum(index in boxed_indices for index in indices)

    def summarize(values: list[tuple[float, float, float]]) -> dict[str, Any]:
        excess = [row[2] for row in values]
        return {
            "step_count": len(values),
            "mean_student_nll": _mean([row[0] for row in values]),
            "mean_reference_nll": _mean([row[1] for row in values]),
            "mean_excess_nll": _mean(excess),
            "negative_excess_fraction": (
                sum(value < 0 for value in excess) / len(excess) if excess else None
            ),
        }

    return {
        "trace_count": len(set(traces).intersection(signals)),
        "final_step_contains_boxed_trace_count": final_boxed_traces,
        "final_step_contains_boxed_trace_fraction": final_boxed_traces
        / len(set(traces).intersection(signals)),
        "groups": {key: summarize(values) for key, values in groups.items()},
        "selected_boxed_step_fraction": {
            label: selected_boxed[label] / selected_total[label]
            for label in selected_total
        },
    }


def _choose_inspection_ids(
    traces: dict[str, dict[str, Any]], signals: dict[str, dict[str, Any]]
) -> list[str]:
    from src.audit_excess_nll import _spearman

    metrics = []
    for problem_id in sorted(set(traces).intersection(signals)):
        signal = signals[problem_id]
        if signal.get("status") != "ok":
            continue
        corr = _spearman(signal["step_nll"], signal["step_reference_nll"])
        metrics.append(
            (
                problem_id,
                corr,
                sum(signal["step_excess_nll"]) / len(signal["step_excess_nll"]),
            )
        )
    with_corr = sorted((row for row in metrics if row[1] is not None), key=lambda row: row[1])
    by_excess = sorted(metrics, key=lambda row: row[2])
    candidates = [
        with_corr[0][0],
        with_corr[len(with_corr) // 2][0],
        with_corr[-1][0],
        by_excess[0][0],
        by_excess[-1][0],
    ]
    result = []
    for problem_id in candidates + [row[0] for row in metrics]:
        if problem_id not in result:
            result.append(problem_id)
        if len(result) == 5:
            break
    return result


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    os.replace(temporary, path)


def _format_optional(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.6f}"


def render_markdown(payload: dict[str, Any]) -> str:
    audit = payload["scoring_audit"]
    global_pattern = audit["global_pattern"]
    boxed = payload["boxed_format_breakdown"]
    lines = [
        "# 1.5B/MATH excess-NLL sign audit",
        "",
        "`excess_nll` is recomputed as local Qwen2.5-1.5B-Instruct NLL minus local",
        "Qwen2.5-14B-Instruct NLL on identical teacher-forced tokens.",
        "",
        "## Relative-pattern checks",
        "",
        f"- Global student/reference Spearman: {global_pattern['spearman_3b_14b']:.6f}.",
        f"- Median within-trace Spearman: {global_pattern['within_trace_spearman']['p50']:.6f}.",
        f"- Median hardest-quarter overlap: {global_pattern['top_quarter_overlap_fraction']['p50']:.6f}.",
        f"- Rendered input identical: {audit['full_input_diff']['rendered_text_identical']}.",
        f"- Token IDs identical: {audit['full_input_diff']['input_ids_identical']}.",
        f"- Offset mappings identical: {audit['full_input_diff']['offset_mapping_identical']}.",
        "",
        "## Boxed-answer sign breakdown",
        "",
        f"- Final step contains `\\boxed{{}}` in {boxed['final_step_contains_boxed_trace_count']}/"
        f"{boxed['trace_count']} traces ({100 * boxed['final_step_contains_boxed_trace_fraction']:.2f}%).",
        "",
        "| Step group | Count | Mean 1.5B NLL | Mean 14B NLL | Mean excess | Negative fraction |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, row in boxed["groups"].items():
        negative = row["negative_excess_fraction"]
        lines.append(
            f"| {name} | {row['step_count']} | {_format_optional(row['mean_student_nll'])} | "
            f"{_format_optional(row['mean_reference_nll'])} | "
            f"{_format_optional(row['mean_excess_nll'])} | "
            f"{'n/a' if negative is None else f'{100 * negative:.2f}%'} |"
        )
    baseline = payload["gsm8k_baseline"]
    lines.extend(
        [
            "",
            "## Comparison with the prior 3B/GSM8K diagnostic",
            "",
            f"- GSM8K overall/final/non-final mean excess: {baseline['overall_mean_excess_nll']}, "
            f"{baseline['final_step_mean_excess_nll']}, {baseline['nonfinal_step_mean_excess_nll']}.",
            f"- MATH overall/final/non-final mean excess: "
            f"{boxed['groups']['all']['mean_excess_nll']:.6f}, "
            f"{boxed['groups']['final']['mean_excess_nll']:.6f}, "
            f"{boxed['groups']['nonfinal']['mean_excess_nll']:.6f}.",
            "",
            "## Complete same-trajectory inputs",
            "",
            f"Problem: `{audit['full_input_diff']['problem_id']}`.",
            "",
            "### 1.5B input",
            "",
            "```text",
            audit["full_input_diff"]["student_rendered_input"],
            "```",
            "",
            "### 14B input",
            "",
            "```text",
            audit["full_input_diff"]["reference_rendered_input"],
            "```",
            "",
            "### Unified diffs",
            "",
            "```diff",
            audit["full_input_diff"]["text_unified_diff"] or "(empty)",
            audit["full_input_diff"]["token_unified_diff"] or "(empty)",
            "```",
            "",
            "## Five automatically selected manual-inspection traces",
            "",
        ]
    )
    for item in audit["manual_inspection"]:
        lines.extend(
            [
                f"### `{item['problem_id']}`",
                "",
                item["question"],
                "",
                f"Within-trace Spearman: `{item['spearman_3b_14b']}`.",
                "",
                "| Step | Text | 1.5B NLL | 14B NLL | Excess |",
                "|---:|---|---:|---:|---:|",
            ]
        )
        for step in item["all_steps"]:
            text = step["text"].replace("|", "\\|").replace("\n", " ")
            lines.append(
                f"| {step['step_index']} | {text} | {step['nll_3b']:.5f} | "
                f"{step['nll_14b']:.5f} | {step['excess_nll']:.5f} |"
            )
        lines.append("")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", type=Path, required=True)
    parser.add_argument("--signals", type=Path, required=True)
    parser.add_argument("--student-tokenizer", required=True)
    parser.add_argument("--reference-tokenizer", default="Qwen/Qwen2.5-14B-Instruct")
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-report", type=Path, required=True)
    args = parser.parse_args()

    from transformers import AutoTokenizer

    from src.audit_excess_nll import build_audit
    from src.local_models import resolve_local_hf_snapshot

    traces = _read_jsonl_by_id(args.traces)
    signals = _read_jsonl_by_id(args.signals)
    inspect_ids = _choose_inspection_ids(traces, signals)
    student_path = resolve_local_hf_snapshot(args.student_tokenizer)
    reference_path = resolve_local_hf_snapshot(args.reference_tokenizer)
    student_tokenizer = AutoTokenizer.from_pretrained(student_path, local_files_only=True)
    reference_tokenizer = AutoTokenizer.from_pretrained(reference_path, local_files_only=True)
    scoring_audit = build_audit(
        traces,
        signals,
        student_tokenizer,
        reference_tokenizer,
        inspect_ids,
        inspect_ids[0],
    )
    scoring_audit["model_identity"] = {
        "student": "Qwen/Qwen2.5-1.5B-Instruct plus one mean-initialized <pause> token",
        "student_resolved_path": student_path,
        "reference": "Qwen/Qwen2.5-14B-Instruct",
        "reference_resolved_path": reference_path,
    }
    payload = {
        "schema_version": 1,
        "scoring_audit": scoring_audit,
        "boxed_format_breakdown": boxed_step_breakdown(traces, signals),
        "gsm8k_baseline": GSM8K_BASELINE,
        "inspection_ids": inspect_ids,
    }
    _write_json_atomic(args.output_json, payload)
    args.output_report.parent.mkdir(parents=True, exist_ok=True)
    args.output_report.write_text(render_markdown(payload), encoding="utf-8")
    print(json.dumps(payload["boxed_format_breakdown"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
