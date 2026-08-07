#!/usr/bin/env python3
"""Validate and consolidate sharded MATH teacher traces into low-inode artifacts."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.stage1_smoke import percentile_summary, write_jsonl


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    os.replace(temporary, path)


def level_retention_summary(
    attempted: list[dict[str, Any]],
    retained_ids: set[str],
    first_correct_ids: set[str],
) -> dict[str, dict[str, float | int]]:
    result = {}
    for level in sorted({row["level"] for row in attempted}):
        rows = [row for row in attempted if row["level"] == level]
        ids = {row["problem_id"] for row in rows}
        retained = len(ids & retained_ids)
        first_correct = len(ids & first_correct_ids)
        result[level] = {
            "attempted": len(rows),
            "retained": retained,
            "retention_rate": retained / len(rows),
            "first_attempt_correct": first_correct,
            "first_attempt_accuracy": first_correct / len(rows),
        }
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-shards", type=int, default=25)
    parser.add_argument("--remove-intermediates", action="store_true")
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    shards = [output_dir / "shards" / f"shard_{index:03d}" for index in range(args.expected_shards)]
    missing = [str(path) for path in shards if not (path / "summary.json").is_file()]
    if missing:
        raise RuntimeError(f"missing completed shards: {missing}")
    manifests = [json.loads((path / "manifest.json").read_text()) for path in shards]
    expected_rows = [
        {"problem_id": problem_id, "level": None}
        for manifest in manifests
        for problem_id in manifest["problem_ids"]
    ]
    expected_ids = [row["problem_id"] for row in expected_rows]
    if len(expected_ids) != len(set(expected_ids)):
        raise RuntimeError("duplicate problem IDs in manifests")

    retained = [row for shard in shards for row in read_jsonl(shard / "retained_traces.jsonl")]
    failed = [row for shard in shards for row in read_jsonl(shard / "failed_problems.jsonl")]
    retained.sort(key=lambda row: row["source_index"])
    failed.sort(key=lambda row: row["source_index"])
    attempted = [
        {
            "problem_id": row["problem_id"],
            "level": row["level"],
        }
        for row in retained + failed
    ]
    attempted.sort(key=lambda row: row["problem_id"])
    retained_ids = {row["problem_id"] for row in retained}
    failed_ids = {row["problem_id"] for row in failed}
    if retained_ids & failed_ids or retained_ids | failed_ids != set(expected_ids):
        raise RuntimeError("retained/failed partition does not match manifests")

    cache_files = [
        output_dir / "cache" / f"shard_{index:03d}_raw_attempts.jsonl"
        for index in range(args.expected_shards)
    ]
    if any(not path.is_file() for path in cache_files):
        raise RuntimeError("missing raw-attempt cache file")
    raw = [row for path in cache_files for row in read_jsonl(path)]
    raw.sort(key=lambda row: (row["source_index"], row["attempt_number"]))
    raw_keys = [(row["problem_id"], row["attempt_number"]) for row in raw]
    if len(raw_keys) != len(set(raw_keys)):
        raise RuntimeError("duplicate raw attempt key")
    if {row["problem_id"] for row in raw} != set(expected_ids):
        raise RuntimeError("raw attempts do not cover every problem")
    correct_ids = {row["problem_id"] for row in raw if row.get("is_correct")}
    if correct_ids != retained_ids:
        raise RuntimeError("raw correct attempts disagree with retained traces")
    first_correct_ids = {
        row["problem_id"]
        for row in raw
        if row["attempt_number"] == 1 and row.get("is_correct")
    }
    transient_timeout_archive = output_dir / "transient_grade_timeouts.jsonl"
    transient_transport_archive = output_dir / "transient_transport_errors.jsonl"
    archived_transient_timeouts = (
        read_jsonl(transient_timeout_archive) if transient_timeout_archive.exists() else []
    )
    if any(row.get("error_type") != "TimeoutError" for row in archived_transient_timeouts):
        raise RuntimeError("transient timeout archive contains a non-timeout row")
    archived_transport_errors = (
        read_jsonl(transient_transport_archive) if transient_transport_archive.exists() else []
    )
    if any(row.get("error_type") != "RuntimeError" for row in archived_transport_errors):
        raise RuntimeError("transient transport archive contains a non-RuntimeError row")

    write_jsonl(output_dir / "raw_attempts.jsonl", raw)
    write_jsonl(output_dir / "retained_traces.jsonl", retained)
    write_jsonl(output_dir / "failed_problems.jsonl", failed)
    per_level = level_retention_summary(attempted, retained_ids, first_correct_ids)
    first = manifests[0]
    summary = {
        "schema_version": 1,
        "created_at_utc": first["created_at_utc"],
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": first["dataset"],
        "train_parquet": first["train_parquet"],
        "teacher_model": first["teacher_model"],
        "student_tokenizer": first["student_tokenizer"],
        "num_shards": args.expected_shards,
        "attempted_problems": len(expected_ids),
        "retained_problems": len(retained),
        "failed_problems": len(failed),
        "retention_rate": len(retained) / len(expected_ids),
        "first_attempt_correct": len(first_correct_ids),
        "first_attempt_accuracy": len(first_correct_ids) / len(expected_ids),
        "retention_by_level": per_level,
        "total_api_attempts": len(raw),
        "api_error_attempts": sum("error_type" in row for row in raw),
        "grade_timeout_attempts": sum(row.get("grade_status") == "timeout" for row in raw),
        "grader_startup_timeouts_archived_and_excluded": len(archived_transient_timeouts),
        "grader_startup_timeout_archive": str(transient_timeout_archive.resolve()),
        "transport_errors_archived_and_excluded": len(archived_transport_errors),
        "transport_error_archive": str(transient_transport_archive.resolve()),
        "retry_count_distribution": percentile_summary([row["n_retries"] for row in retained]),
        "step_count_distribution": percentile_summary([row["n_steps"] for row in retained]),
        "sft_standard_token_length_distribution": percentile_summary(
            [row["sft_standard_token_length"] for row in retained]
        ),
        "intermediates_removed": args.remove_intermediates,
    }
    atomic_write_json(output_dir / "summary.json", summary)
    if args.remove_intermediates:
        shard_root = output_dir / "shards"
        cache_root = output_dir / "cache"
        if shard_root.parent != output_dir or cache_root.parent != output_dir:
            raise RuntimeError("refusing to remove unexpected intermediate path")
        shutil.rmtree(shard_root)
        shutil.rmtree(cache_root)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
