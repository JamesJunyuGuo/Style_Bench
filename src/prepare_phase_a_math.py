#!/usr/bin/env python3
"""Audit 1.5B/MATH training lengths and freeze a disjoint MATH dev set."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from src.math_utils import extract_last_boxed_answer
from src.pause_utils import insert_pause_at_selected_steps
from src.prepare_setting_scan_data import proportional_level_counts


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl_atomic(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(temporary, path)


def _normalize_question(value: str) -> str:
    return " ".join(str(value).split())


def _canonical_question(value: str) -> str:
    """Conservative leakage key that ignores formatting and symbol placement."""

    normalized = unicodedata.normalize("NFKC", str(value)).lower()
    return "".join(re.findall(r"[a-z0-9]+", normalized))


def _messages(question: str, answer: str) -> list[dict[str, str]]:
    return [
        {"role": "user", "content": question},
        {"role": "assistant", "content": answer},
    ]


def _chat_length(tokenizer, question: str, answer: str) -> int:
    return len(
        tokenizer.apply_chat_template(
            _messages(question, answer),
            tokenize=True,
            add_generation_prompt=False,
        )
    )


def _distribution(values: list[int]) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.int64)
    return {
        "minimum": int(array.min()),
        "median": float(np.quantile(array, 0.5)),
        "p90": float(np.quantile(array, 0.9)),
        "p95": float(np.quantile(array, 0.95)),
        "p99": float(np.quantile(array, 0.99)),
        "maximum": int(array.max()),
    }


def measure_training_lengths(
    rows: list[dict[str, Any]], tokenizer, *, k: int = 8, max_length: int = 4096
) -> dict[str, Any]:
    if not rows:
        raise ValueError("no retained MATH traces")
    measurements = []
    for row in rows:
        n_steps = int(row["n_steps"])
        if n_steps != len(row["step_char_spans"]):
            raise ValueError(f"{row['problem_id']}: n_steps/span mismatch")
        all_steps = frozenset(range(n_steps))
        top_count = max(1, math.ceil(0.25 * n_steps))
        top_steps = frozenset(range(top_count))
        uniform_answer = insert_pause_at_selected_steps(
            row["trace_text"], row["step_char_spans"], all_steps, k=k
        )
        top_answer = insert_pause_at_selected_steps(
            row["trace_text"], row["step_char_spans"], top_steps, k=k
        )
        measurements.append(
            {
                "problem_id": row["problem_id"],
                "n_steps": n_steps,
                "pause_uniform_count": n_steps * k,
                "top_quarter_pause_count": top_count * k,
                "standard": _chat_length(tokenizer, row["question"], row["trace_text"]),
                "pause_uniform_k8": _chat_length(tokenizer, row["question"], uniform_answer),
                "top_quarter_k8": _chat_length(tokenizer, row["question"], top_answer),
            }
        )
    arm_fields = ("standard", "pause_uniform_k8", "top_quarter_k8")
    arms = {}
    for field in arm_fields:
        values = [row[field] for row in measurements]
        maximum = max(values)
        arms[field] = {
            **_distribution(values),
            "over_max_length_count": sum(value > max_length for value in values),
            "argmax_problem_ids": [
                row["problem_id"] for row in measurements if row[field] == maximum
            ],
        }
    common_overlength = sorted(
        row["problem_id"]
        for row in measurements
        if any(row[field] > max_length for field in arm_fields)
    )
    return {
        "trace_count": len(rows),
        "k": k,
        "max_length": max_length,
        "p_max": max(row["pause_uniform_count"] for row in measurements),
        "max_n_steps": max(row["n_steps"] for row in measurements),
        "arms": arms,
        "common_overlength_count": len(common_overlength),
        "common_overlength_problem_ids": common_overlength,
        "measurements": measurements,
    }


def freeze_math_dev(
    test_rows: list[dict[str, Any]],
    *,
    excluded_questions: set[str],
    count: int = 500,
    seed: int = 20260802,
) -> list[dict[str, Any]]:
    excluded = {_normalize_question(value) for value in excluded_questions}
    candidates = [
        (index, row)
        for index, row in enumerate(test_rows)
        if _normalize_question(row["problem"]) not in excluded
    ]
    level_sizes: dict[str, int] = {}
    for _index, row in candidates:
        level = str(row["level"])
        level_sizes[level] = level_sizes.get(level, 0) + 1
    allocations = proportional_level_counts(level_sizes, total=count)
    rng = np.random.default_rng(seed)
    selected_indices = []
    for level in sorted(allocations):
        indices = np.asarray(
            [index for index, row in candidates if str(row["level"]) == level],
            dtype=np.int64,
        )
        selected_indices.extend(
            int(index)
            for index in rng.choice(indices, size=allocations[level], replace=False)
        )
    selected_indices.sort()
    rows_by_index = dict(candidates)
    result = []
    for index in selected_indices:
        row = rows_by_index[index]
        answer = extract_last_boxed_answer(str(row["solution"]))
        if answer is None:
            raise ValueError(f"MATH dev source index {index} has no boxed answer")
        result.append(
            {
                "problem_id": f"math_dev_{index:05d}",
                "source_index": index,
                "source": "DigitalLearningGmbH/MATH-lighteval:data:test",
                "level": str(row["level"]),
                "subject": str(row["type"]),
                "question": str(row["problem"]),
                "gold_answer": answer,
            }
        )
    if len(result) != count:
        raise AssertionError("MATH dev selection did not produce requested count")
    return result


def repair_math_dev(
    current_dev: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    *,
    forbidden_questions: set[str],
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Replace only forbidden dev rows, preserving count and per-level composition."""

    forbidden = {_canonical_question(value) for value in forbidden_questions}
    removed_positions = [
        index
        for index, row in enumerate(current_dev)
        if _canonical_question(row["question"]) in forbidden
    ]
    removed = [current_dev[index] for index in removed_positions]
    if not removed:
        return current_dev, {
            "normalization": "NFKC lowercase alphanumeric characters only",
            "removed_count": 0,
            "replacement_count": 0,
            "removed": [],
            "replacements": [],
            "post_repair_forbidden_overlap_count": 0,
        }

    current_source_indices = {int(row["source_index"]) for row in current_dev}
    candidates_by_level: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    for index, row in enumerate(test_rows):
        if index in current_source_indices:
            continue
        if _canonical_question(row["problem"]) in forbidden:
            continue
        candidates_by_level.setdefault(str(row["level"]), []).append((index, row))

    rng = np.random.default_rng(seed)
    replacement_by_level: dict[str, list[dict[str, Any]]] = {}
    needed = Counter(str(row["level"]) for row in removed)
    for level in sorted(needed):
        candidates = candidates_by_level.get(level, [])
        if len(candidates) < needed[level]:
            raise ValueError(f"not enough clean replacement candidates for {level}")
        chosen_offsets = rng.choice(len(candidates), size=needed[level], replace=False)
        replacement_by_level[level] = []
        for offset in chosen_offsets:
            source_index, row = candidates[int(offset)]
            answer = extract_last_boxed_answer(str(row["solution"]))
            if answer is None:
                raise ValueError(f"replacement source index {source_index} has no boxed answer")
            replacement_by_level[level].append(
                {
                    "problem_id": f"math_dev_{source_index:05d}",
                    "source_index": source_index,
                    "source": "DigitalLearningGmbH/MATH-lighteval:data:test",
                    "level": str(row["level"]),
                    "subject": str(row["type"]),
                    "question": str(row["problem"]),
                    "gold_answer": answer,
                }
            )

    repaired = list(current_dev)
    replacements = []
    for position in removed_positions:
        level = str(current_dev[position]["level"])
        replacement = replacement_by_level[level].pop()
        repaired[position] = replacement
        replacements.append(replacement)
    post_overlap = sum(
        _canonical_question(row["question"]) in forbidden for row in repaired
    )
    if post_overlap:
        raise AssertionError("dev repair left forbidden question collisions")
    if Counter(row["level"] for row in repaired) != Counter(
        row["level"] for row in current_dev
    ):
        raise AssertionError("dev repair changed level composition")
    return repaired, {
        "normalization": "NFKC lowercase alphanumeric characters only",
        "removed_count": len(removed),
        "replacement_count": len(replacements),
        "removed": [
            {
                "problem_id": row["problem_id"],
                "source_index": row["source_index"],
                "level": row["level"],
            }
            for row in removed
        ],
        "replacements": [
            {
                "problem_id": row["problem_id"],
                "source_index": row["source_index"],
                "level": row["level"],
            }
            for row in replacements
        ],
        "post_repair_forbidden_overlap_count": post_overlap,
    }


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    os.replace(temporary, path)


def render_markdown(payload: dict[str, Any]) -> str:
    audit = payload["length_audit"]
    lines = [
        "# 1.5B/MATH Phase-A length audit and dev freeze",
        "",
        f"- Retained traces audited: {audit['trace_count']}",
        f"- Training max_length: {audit['max_length']}",
        f"- k: {audit['k']}",
        f"- max steps: {audit['max_n_steps']}",
        f"- P_max: {audit['p_max']}",
        f"- Common overlength traces: {audit['common_overlength_count']}",
        "",
        "| Arm family | Median | P90 | P95 | P99 | Maximum | >4096 | Argmax IDs |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    labels = {
        "standard": "standard / reweight",
        "pause_uniform_k8": "pause_uniform k=8",
        "top_quarter_k8": "top-quarter placement k=8",
    }
    for field, row in audit["arms"].items():
        lines.append(
            f"| {labels[field]} | {row['median']:.0f} | {row['p90']:.0f} | "
            f"{row['p95']:.0f} | {row['p99']:.0f} | {row['maximum']} | "
            f"{row['over_max_length_count']} | {', '.join(row['argmax_problem_ids'])} |"
        )
    lines.extend(
        [
            "",
            "## Frozen dev",
            "",
            f"- Problems: {payload['dev_count']}",
            f"- Seed: {payload['dev_seed']}",
            f"- Exact-question overlap with MATH-500: {payload['dev_math500_overlap_count']}",
            f"- Conservative collision overlap with retained train: "
            f"{payload.get('dev_train_overlap_count', 'not audited')}",
            f"- Problem-ID SHA256: `{payload['dev_problem_id_sha256']}`",
        ]
    )
    repair = payload.get("dev_repair")
    if repair:
        lines.extend(
            [
                f"- Replaced train-colliding dev rows: {repair['removed_count']}",
                f"- Removed IDs: {', '.join(row['problem_id'] for row in repair['removed'])}",
                f"- Replacement IDs: "
                f"{', '.join(row['problem_id'] for row in repair['replacements'])}",
            ]
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", type=Path, required=True)
    parser.add_argument("--math-test-parquet", type=Path, required=True)
    parser.add_argument("--math500", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--report-json", type=Path, required=True)
    parser.add_argument("--report-markdown", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260802)
    args = parser.parse_args()

    from transformers import AutoTokenizer

    traces = read_jsonl(args.traces)
    math500 = read_jsonl(args.math500)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    pause_ids = tokenizer("<pause>", add_special_tokens=False)["input_ids"]
    if len(pause_ids) != 1:
        raise ValueError("selected tokenizer does not encode <pause> as exactly one token")
    audit = measure_training_lengths(traces, tokenizer, k=8, max_length=4096)
    old_standard_mismatches = sum(
        row["standard"] != int(trace["sft_standard_token_length"])
        for row, trace in zip(audit["measurements"], traces)
    )
    old_uniform_mismatches = sum(
        row["pause_uniform_k8"] != int(trace["sft_pause_uniform_k8_token_length"])
        for row, trace in zip(audit["measurements"], traces)
    )
    test_rows = pd.read_parquet(args.math_test_parquet).to_dict(orient="records")
    math500_questions = {row["question"] for row in math500}
    initial_dev = freeze_math_dev(
        test_rows,
        excluded_questions=math500_questions,
        count=500,
        seed=args.seed,
    )
    forbidden_questions = math500_questions | {row["question"] for row in traces}
    dev, dev_repair = repair_math_dev(
        initial_dev,
        test_rows,
        forbidden_questions=forbidden_questions,
        seed=args.seed,
    )
    normalized_math500 = {_normalize_question(value) for value in math500_questions}
    overlap = sum(_normalize_question(row["question"]) in normalized_math500 for row in dev)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    dev_path = args.output_dir / "dev_math_500.jsonl"
    write_jsonl_atomic(dev_path, dev)
    measurements_path = args.output_dir / "training_length_measurements.jsonl"
    write_jsonl_atomic(measurements_path, audit.pop("measurements"))
    ids = [row["problem_id"] for row in dev]
    payload = {
        "schema_version": 2,
        "model_path": str(args.model_path.resolve()),
        "pause_token_id": pause_ids[0],
        "length_audit": audit,
        "old_standard_length_mismatch_count": old_standard_mismatches,
        "old_uniform_k8_length_mismatch_count": old_uniform_mismatches,
        "dev_file": str(dev_path.resolve()),
        "dev_count": len(dev),
        "dev_seed": args.seed,
        "dev_math500_overlap_count": overlap,
        "dev_train_overlap_count": sum(
            _canonical_question(row["question"])
            in {_canonical_question(trace["question"]) for trace in traces}
            for row in dev
        ),
        "dev_repair": dev_repair,
        "dev_problem_id_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
        "measurements_file": str(measurements_path.resolve()),
    }
    write_json_atomic(args.report_json, payload)
    args.report_markdown.parent.mkdir(parents=True, exist_ok=True)
    args.report_markdown.write_text(render_markdown(payload), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
