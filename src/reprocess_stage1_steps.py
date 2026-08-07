#!/usr/bin/env python3
"""Recompute authoritative Stage 1 step spans from retained trace text."""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

from src.local_models import resolve_local_hf_snapshot
from src.stage1_smoke import (
    insert_pause_before_steps,
    percentile_summary,
    split_and_merge_steps,
    token_spans_from_chars,
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _write_jsonl_atomic(path: Path, rows: list[dict[str, Any]]) -> None:
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(temporary, path)


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def reprocess_row(row: dict[str, Any], tokenizer) -> dict[str, Any]:
    trace = row["trace_text"]
    lines, char_spans, blank_lines, raw_count, merged_count = split_and_merge_steps(trace)
    if not lines:
        raise ValueError(f"{row['problem_id']}: no steps after merging")
    if any(left[1] > right[0] for left, right in zip(char_spans, char_spans[1:])):
        raise ValueError(f"{row['problem_id']}: overlapping step_char_spans remain")
    if any(start < 0 or end <= start or end > len(trace) for start, end in char_spans):
        raise ValueError(f"{row['problem_id']}: invalid step_char_spans")

    standard_messages = [
        {"role": "user", "content": row["question"]},
        {"role": "assistant", "content": trace},
    ]
    pause_messages = [
        {"role": "user", "content": row["question"]},
        {"role": "assistant", "content": insert_pause_before_steps(trace, char_spans, k=8)},
    ]
    updated = dict(row)
    updated.update(
        {
            "step_lines": lines,
            "step_char_spans": char_spans,
            "step_token_spans": token_spans_from_chars(trace, char_spans, tokenizer),
            "raw_step_count": raw_count,
            "n_steps": len(lines),
            "blank_line_count": blank_lines,
            "merged_fragment_count": merged_count,
            "split_status": (
                "unbreakable_single_step"
                if len(lines) <= 1
                else "merged_fragments"
                if merged_count
                else "ok"
            ),
            "trace_token_length": len(tokenizer(trace, add_special_tokens=False)["input_ids"]),
            "sft_standard_token_length": len(
                tokenizer.apply_chat_template(standard_messages, add_generation_prompt=False)
            ),
            "sft_pause_uniform_k8_token_length": len(
                tokenizer.apply_chat_template(pause_messages, add_generation_prompt=False)
            ),
        }
    )
    return updated


def update_summary(summary: dict[str, Any], rows: list[dict[str, Any]], changed_ids: list[str]) -> dict[str, Any]:
    updated = dict(summary)
    updated.update(
        {
            "step_count_distribution": percentile_summary([row["n_steps"] for row in rows]),
            "raw_step_count_distribution": percentile_summary([row["raw_step_count"] for row in rows]),
            "merged_fragment_line_total": sum(row["merged_fragment_count"] for row in rows),
            "split_status_counts": {
                status: sum(row["split_status"] == status for row in rows)
                for status in sorted({row["split_status"] for row in rows})
            },
            "trace_token_length_distribution": percentile_summary([row["trace_token_length"] for row in rows]),
            "sft_standard_token_length_distribution": percentile_summary(
                [row["sft_standard_token_length"] for row in rows]
            ),
            "sft_pause_uniform_k8_token_length_distribution": percentile_summary(
                [row["sft_pause_uniform_k8_token_length"] for row in rows]
            ),
            "step_reprocessing": {
                "processed_at_utc": datetime.now(timezone.utc).isoformat(),
                "rule": "merge pure math delimiters or lines with fewer than 3 alphanumeric characters",
                "overlap_fix": "pending math opener plus short formula anchors a new step",
                "changed_problem_count": len(changed_ids),
                "changed_problem_ids": changed_ids,
                "remaining_overlapping_span_count": 0,
            },
        }
    )
    return updated


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/stage1_3000_seed20260801/retained_traces.jsonl"),
    )
    parser.add_argument("--summary", type=Path, default=None)
    parser.add_argument("--tokenizer", default="Qwen/Qwen2.5-3B-Instruct")
    args = parser.parse_args()

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    tokenizer = AutoTokenizer.from_pretrained(
        resolve_local_hf_snapshot(args.tokenizer), local_files_only=True
    )
    tokenizer.add_special_tokens({"additional_special_tokens": ["<pause>"]})

    original = _read_jsonl(args.input)
    updated = [reprocess_row(row, tokenizer) for row in original]
    changed_ids = [
        before["problem_id"]
        for before, after in zip(original, updated)
        if before["step_lines"] != after["step_lines"]
        or before["step_char_spans"] != after["step_char_spans"]
    ]
    _write_jsonl_atomic(args.input, updated)

    summary_path = args.summary or args.input.with_name("summary.json")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    updated_summary = update_summary(summary, updated, changed_ids)
    _write_json_atomic(summary_path, updated_summary)

    result = {
        "row_count": len(updated),
        "changed_problem_count": len(changed_ids),
        "changed_problem_ids": changed_ids,
        "remaining_overlapping_span_count": 0,
        "step_count_distribution": updated_summary["step_count_distribution"],
        "sft_standard_token_length_distribution": updated_summary[
            "sft_standard_token_length_distribution"
        ],
        "sft_pause_uniform_k8_token_length_distribution": updated_summary[
            "sft_pause_uniform_k8_token_length_distribution"
        ],
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
