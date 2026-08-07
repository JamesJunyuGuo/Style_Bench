#!/usr/bin/env python3
"""Validate and compact completed Stage 1 shards into low-inode artifacts."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def atomic_write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(temporary, path)


def percentile_summary(values: list[int]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "min": None, "p50": None, "p90": None, "p95": None, "p99": None, "max": None}
    array = np.asarray(values)
    return {
        "count": len(values),
        "min": int(array.min()),
        "p50": float(np.percentile(array, 50)),
        "p90": float(np.percentile(array, 90)),
        "p95": float(np.percentile(array, 95)),
        "p99": float(np.percentile(array, 99)),
        "max": int(array.max()),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-shards", type=int, default=10)
    parser.add_argument("--remove-raw", action="store_true")
    args = parser.parse_args()

    output_dir = args.output_dir.resolve()
    shard_dirs = [output_dir / "shards" / f"shard_{index:03d}" for index in range(args.expected_shards)]
    missing = [str(path) for path in shard_dirs if not (path / "summary.json").is_file()]
    if missing:
        raise RuntimeError(f"Cannot compact before every shard completes; missing summaries: {missing}")

    manifests = [json.loads((path / "manifest.json").read_text(encoding="utf-8")) for path in shard_dirs]
    expected_ids = [problem_id for manifest in manifests for problem_id in manifest["problem_ids"]]
    if len(expected_ids) != len(set(expected_ids)):
        raise RuntimeError("Shard manifests contain duplicate problem IDs")

    retained = [row for path in shard_dirs for row in read_jsonl(path / "retained_traces.jsonl")]
    failed = [row for path in shard_dirs for row in read_jsonl(path / "failed_problems.jsonl")]
    retained.sort(key=lambda row: row["source_index"])
    failed.sort(key=lambda row: row["source_index"])
    retained_ids = {row["problem_id"] for row in retained}
    failed_ids = {row["problem_id"] for row in failed}
    expected_id_set = set(expected_ids)
    if retained_ids & failed_ids:
        raise RuntimeError("A problem appears in both retained and failed outputs")
    if retained_ids | failed_ids != expected_id_set:
        raise RuntimeError("Retained and failed outputs do not exactly cover the selected problems")

    raw_dir = output_dir / "raw"
    raw_paths = sorted(raw_dir.glob("gsm8k_train_*/attempt_*.json"))
    raw_attempts = [json.loads(path.read_text(encoding="utf-8")) for path in raw_paths]
    raw_attempts.sort(key=lambda row: (row["source_index"], row["attempt_number"]))
    raw_keys = [(row["problem_id"], row["attempt_number"]) for row in raw_attempts]
    if len(raw_keys) != len(set(raw_keys)):
        raise RuntimeError("Raw cache contains duplicate (problem_id, attempt_number) keys")
    raw_ids = {row["problem_id"] for row in raw_attempts}
    if raw_ids != expected_id_set:
        raise RuntimeError("Raw cache does not exactly cover the selected problems")
    correct_ids = {row["problem_id"] for row in raw_attempts if row.get("is_correct")}
    if correct_ids != retained_ids:
        raise RuntimeError("Raw correct-answer records do not match retained outputs")

    atomic_write_jsonl(output_dir / "raw_attempts.jsonl", raw_attempts)
    atomic_write_jsonl(output_dir / "retained_traces.jsonl", retained)
    atomic_write_jsonl(output_dir / "failed_problems.jsonl", failed)

    first = manifests[0]
    summary = {
        "created_at_utc": first["created_at_utc"],
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "limit": len(expected_ids),
        "selected_problem_count": len(expected_ids),
        "seed": first["seed"],
        "num_shards": args.expected_shards,
        "teacher_model": first["teacher_model"],
        "student_tokenizer": first["student_tokenizer"],
        "student_tokenizer_resolved": first["student_tokenizer_resolved"],
        "gsm8k_train_arrow": first["gsm8k_train_arrow"],
        "attempted_problems": len(expected_ids),
        "retained_problems": len(retained),
        "failed_problems": len(failed),
        "retention_rate": len(retained) / len(expected_ids),
        "total_api_attempts": len(raw_attempts),
        "api_error_attempts": sum("error_type" in row for row in raw_attempts),
        "retry_count_distribution": percentile_summary([row["n_retries"] for row in retained]),
        "step_count_distribution": percentile_summary([row["n_steps"] for row in retained]),
        "raw_step_count_distribution": percentile_summary([row["raw_step_count"] for row in retained]),
        "merged_fragment_line_total": sum(row["merged_fragment_count"] for row in retained),
        "split_status_counts": {
            status: sum(row["split_status"] == status for row in retained)
            for status in sorted({row["split_status"] for row in retained})
        },
        "trace_token_length_distribution": percentile_summary([row["trace_token_length"] for row in retained]),
        "sft_standard_token_length_distribution": percentile_summary(
            [row["sft_standard_token_length"] for row in retained]
        ),
        "sft_pause_uniform_k8_token_length_distribution": percentile_summary(
            [row["sft_pause_uniform_k8_token_length"] for row in retained]
        ),
        "compaction": {
            "raw_attempts_file": "raw_attempts.jsonl",
            "raw_attempt_rows": len(raw_attempts),
            "individual_raw_files_removed": args.remove_raw,
        },
    }
    if args.remove_raw:
        if raw_dir.name != "raw" or raw_dir.parent != output_dir:
            raise RuntimeError(f"Refusing to remove unexpected raw path: {raw_dir}")
        shutil.rmtree(raw_dir)

    atomic_write_json(output_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
