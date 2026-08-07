#!/usr/bin/env python3
"""Audit Stage 1b model identity, input equivalence, and per-step NLL patterns."""

from __future__ import annotations

import argparse
import difflib
import json
import math
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

from src.local_models import resolve_local_hf_snapshot


def _read_jsonl_by_id(path: Path) -> dict[str, dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    return {row["problem_id"]: row for row in rows}


def _average_ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda index: (values[index], index))
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        rank = (start + end - 1) / 2.0
        for position in order[start:end]:
            ranks[position] = rank
        start = end
    return ranks


def _pearson(left: list[float], right: list[float]) -> float | None:
    if len(left) != len(right) or len(left) < 2:
        return None
    left_mean = sum(left) / len(left)
    right_mean = sum(right) / len(right)
    numerator = sum((x - left_mean) * (y - right_mean) for x, y in zip(left, right))
    left_scale = math.sqrt(sum((x - left_mean) ** 2 for x in left))
    right_scale = math.sqrt(sum((y - right_mean) ** 2 for y in right))
    if left_scale == 0.0 or right_scale == 0.0:
        return None
    return numerator / (left_scale * right_scale)


def _spearman(left: list[float], right: list[float]) -> float | None:
    return _pearson(_average_ranks(left), _average_ranks(right))


def _summary(values: list[float]) -> dict[str, float | int]:
    ordered = sorted(values)
    count = len(ordered)

    def percentile(fraction: float) -> float:
        return ordered[math.floor((count - 1) * fraction)]

    return {
        "count": count,
        "min": ordered[0],
        "mean": sum(ordered) / count,
        "p10": percentile(0.10),
        "p25": percentile(0.25),
        "p50": percentile(0.50),
        "p75": percentile(0.75),
        "p90": percentile(0.90),
        "max": ordered[-1],
    }


def _render(tokenizer, trace_row: dict[str, Any]) -> dict[str, Any]:
    messages = [
        {"role": "user", "content": trace_row["question"]},
        {"role": "assistant", "content": trace_row["trace_text"]},
    ]
    rendered = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )
    encoded = tokenizer(
        rendered,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    return {
        "rendered": rendered,
        "input_ids": encoded["input_ids"],
        "offset_mapping": [list(pair) for pair in encoded["offset_mapping"]],
        "tokens": tokenizer.convert_ids_to_tokens(encoded["input_ids"]),
    }


def _top_steps(trace: dict[str, Any], signal: dict[str, Any], key: str, count: int) -> list[dict[str, Any]]:
    scores = signal[key]
    indices = sorted(range(len(scores)), key=lambda index: (-scores[index], index))[:count]
    return [
        {
            "step_index": index,
            "score": scores[index],
            "text": trace["step_lines"][index],
        }
        for index in indices
    ]


def build_audit(
    traces: dict[str, dict[str, Any]],
    signals: dict[str, dict[str, Any]],
    student_tokenizer,
    reference_tokenizer,
    inspect_ids: list[str],
    full_input_id: str,
) -> dict[str, Any]:
    common_ids = sorted(set(traces).intersection(signals))
    if not common_ids:
        raise ValueError("No shared problem IDs between traces and signals")
    missing = [problem_id for problem_id in [full_input_id, *inspect_ids] if problem_id not in common_ids]
    if missing:
        raise ValueError(f"Unknown requested problem IDs: {missing}")

    step_student: list[float] = []
    step_reference: list[float] = []
    nonfinal_student: list[float] = []
    nonfinal_reference: list[float] = []
    final_student: list[float] = []
    final_reference: list[float] = []
    within_trace_spearman = []
    top_quarter_overlap = []
    per_trace_metrics = []
    for problem_id in common_ids:
        signal = signals[problem_id]
        student = signal["step_nll"]
        reference = signal["step_reference_nll"]
        excess = signal["step_excess_nll"]
        step_student.extend(student)
        step_reference.extend(reference)
        nonfinal_student.extend(student[:-1])
        nonfinal_reference.extend(reference[:-1])
        final_student.append(student[-1])
        final_reference.append(reference[-1])
        correlation = _spearman(student, reference)
        if correlation is not None:
            within_trace_spearman.append(correlation)
        count = max(1, math.ceil(0.25 * len(student)))
        student_top = set(sorted(range(len(student)), key=lambda index: (-student[index], index))[:count])
        reference_top = set(
            sorted(range(len(reference)), key=lambda index: (-reference[index], index))[:count]
        )
        top_quarter_overlap.append(len(student_top.intersection(reference_top)) / count)
        excess_mean = sum(excess) / len(excess)
        excess_std = math.sqrt(sum((value - excess_mean) ** 2 for value in excess) / len(excess))
        per_trace_metrics.append(
            {
                "problem_id": problem_id,
                "n_steps": len(student),
                "spearman_3b_14b": correlation,
                "top_quarter_overlap": top_quarter_overlap[-1],
                "mean_excess_nll": excess_mean,
                "std_excess_nll": excess_std,
            }
        )

    full_trace = traces[full_input_id]
    rendered_student = _render(student_tokenizer, full_trace)
    rendered_reference = _render(reference_tokenizer, full_trace)
    text_diff = list(
        difflib.unified_diff(
            rendered_student["rendered"].splitlines(keepends=True),
            rendered_reference["rendered"].splitlines(keepends=True),
            fromfile="Qwen2.5-3B-Instruct",
            tofile="Qwen2.5-14B-Instruct",
        )
    )
    token_diff = list(
        difflib.unified_diff(
            [f"{index}\t{token_id}\t{token!r}\t{offset}\n" for index, (token_id, token, offset) in enumerate(
                zip(
                    rendered_student["input_ids"],
                    rendered_student["tokens"],
                    rendered_student["offset_mapping"],
                    strict=True,
                )
            )],
            [f"{index}\t{token_id}\t{token!r}\t{offset}\n" for index, (token_id, token, offset) in enumerate(
                zip(
                    rendered_reference["input_ids"],
                    rendered_reference["tokens"],
                    rendered_reference["offset_mapping"],
                    strict=True,
                )
            )],
            fromfile="Qwen2.5-3B-Instruct tokens",
            tofile="Qwen2.5-14B-Instruct tokens",
        )
    )

    inspected = []
    for problem_id in inspect_ids:
        trace = traces[problem_id]
        signal = signals[problem_id]
        inspected.append(
            {
                "problem_id": problem_id,
                "question": trace["question"],
                "gold_answer": trace["gold_answer"],
                "n_steps": trace["n_steps"],
                "all_steps": [
                    {
                        "step_index": index,
                        "text": text,
                        "nll_3b": signal["step_nll"][index],
                        "nll_14b": signal["step_reference_nll"][index],
                        "excess_nll": signal["step_excess_nll"][index],
                    }
                    for index, text in enumerate(trace["step_lines"])
                ],
                "hardest_3b": _top_steps(trace, signal, "step_nll", 3),
                "hardest_14b": _top_steps(trace, signal, "step_reference_nll", 3),
                "hardest_excess": _top_steps(trace, signal, "step_excess_nll", 3),
                "spearman_3b_14b": _spearman(signal["step_nll"], signal["step_reference_nll"]),
            }
        )

    finite_correlations = sorted(
        (row for row in per_trace_metrics if row["spearman_3b_14b"] is not None),
        key=lambda row: (row["spearman_3b_14b"], row["problem_id"]),
    )
    by_mean_excess = sorted(
        per_trace_metrics,
        key=lambda row: (row["mean_excess_nll"], row["problem_id"]),
    )
    by_excess_std = sorted(
        per_trace_metrics,
        key=lambda row: (row["std_excess_nll"], row["problem_id"]),
    )
    candidate_metrics = {
        "lowest_spearman": finite_correlations[:5],
        "median_spearman": finite_correlations[len(finite_correlations) // 2],
        "highest_spearman": finite_correlations[-5:],
        "most_negative_mean_excess": by_mean_excess[:5],
        "most_positive_mean_excess": by_mean_excess[-5:],
        "largest_within_trace_excess_variation": by_excess_std[-5:],
    }
    residuals = [reference - student for student, reference in zip(step_student, step_reference)]
    residual_mean = sum(residuals) / len(residuals)
    residual_centered = [value - residual_mean for value in residuals]
    return {
        "model_identity": {
            "student": "Qwen/Qwen2.5-3B-Instruct plus one mean-initialized <pause> token",
            "reference": "Qwen/Qwen2.5-14B-Instruct",
        },
        "construction": {
            "messages": "same two messages: user question, assistant retained teacher trace",
            "explicit_system_message": None,
            "implicit_system_prompt": "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.",
            "add_generation_prompt": False,
            "add_special_tokens": False,
            "scored_tokens": "same assistant trace tokens overlapping each merged step_char_span; causal prediction uses position-1",
        },
        "global_pattern": {
            "step_count": len(step_student),
            "pearson_3b_14b": _pearson(step_student, step_reference),
            "spearman_3b_14b": _spearman(step_student, step_reference),
            "nonfinal_pearson_3b_14b": _pearson(nonfinal_student, nonfinal_reference),
            "nonfinal_spearman_3b_14b": _spearman(nonfinal_student, nonfinal_reference),
            "within_trace_spearman": _summary(within_trace_spearman),
            "top_quarter_overlap_fraction": _summary(top_quarter_overlap),
            "reference_minus_student_offset_mean": residual_mean,
            "reference_minus_student_centered_std": math.sqrt(
                sum(value**2 for value in residual_centered) / len(residual_centered)
            ),
            "final_step_mean_nll_3b": sum(final_student) / len(final_student),
            "final_step_mean_nll_14b": sum(final_reference) / len(final_reference),
            "final_step_mean_excess_nll": sum(
                student - reference
                for student, reference in zip(final_student, final_reference, strict=True)
            )
            / len(final_student),
            "nonfinal_step_mean_nll_3b": sum(nonfinal_student) / len(nonfinal_student),
            "nonfinal_step_mean_nll_14b": sum(nonfinal_reference) / len(nonfinal_reference),
            "nonfinal_step_mean_excess_nll": sum(
                student - reference
                for student, reference in zip(
                    nonfinal_student, nonfinal_reference, strict=True
                )
            )
            / len(nonfinal_student),
        },
        "full_input_diff": {
            "problem_id": full_input_id,
            "student_rendered_input": rendered_student["rendered"],
            "reference_rendered_input": rendered_reference["rendered"],
            "rendered_text_identical": rendered_student["rendered"] == rendered_reference["rendered"],
            "input_ids_identical": rendered_student["input_ids"] == rendered_reference["input_ids"],
            "offset_mapping_identical": rendered_student["offset_mapping"]
            == rendered_reference["offset_mapping"],
            "text_unified_diff": "".join(text_diff),
            "token_unified_diff": "".join(token_diff),
            "input_ids": rendered_student["input_ids"],
            "tokens": rendered_student["tokens"],
            "offset_mapping": rendered_student["offset_mapping"],
        },
        "candidate_metrics": candidate_metrics,
        "manual_inspection": inspected,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--traces",
        type=Path,
        default=Path("data/stage1_3000_seed20260801/retained_traces.jsonl"),
    )
    parser.add_argument(
        "--signals",
        type=Path,
        default=Path("data/stage1b_signals_qwen25_3b/signals_qwen25_3b.jsonl"),
    )
    parser.add_argument(
        "--student-tokenizer",
        default="checkpoints/pause_probe/base_mean_initialized",
    )
    parser.add_argument("--reference-tokenizer", default="Qwen/Qwen2.5-14B-Instruct")
    parser.add_argument("--full-input-id", required=True)
    parser.add_argument("--inspect-id", action="append", required=True)
    args = parser.parse_args()

    traces = _read_jsonl_by_id(args.traces)
    signals = _read_jsonl_by_id(args.signals)
    student_path = resolve_local_hf_snapshot(args.student_tokenizer)
    reference_path = resolve_local_hf_snapshot(args.reference_tokenizer)
    student_tokenizer = AutoTokenizer.from_pretrained(student_path, local_files_only=True)
    reference_tokenizer = AutoTokenizer.from_pretrained(reference_path, local_files_only=True)
    audit = build_audit(
        traces,
        signals,
        student_tokenizer,
        reference_tokenizer,
        args.inspect_id,
        args.full_input_id,
    )
    audit["model_identity"].update(
        {
            "student_resolved_path": student_path,
            "reference_resolved_path": reference_path,
        }
    )
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
