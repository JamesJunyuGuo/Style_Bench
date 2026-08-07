#!/usr/bin/env python3
"""Archive and remove grader-startup timeouts from resumable MATH shard caches."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl_atomic(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(temporary, path)


def repair(output_dir: Path, num_shards: int) -> dict[str, Any]:
    archive_path = output_dir / "transient_grade_timeouts.jsonl"
    transport_archive_path = output_dir / "transient_transport_errors.jsonl"
    archived = read_jsonl(archive_path)
    transport_archived = read_jsonl(transport_archive_path)
    archive_keys = {
        (row["cache_shard"], row["problem_id"], row["attempt_number"], row["requested_at_utc"])
        for row in archived
    }
    transport_archive_keys = {
        (row["cache_shard"], row["problem_id"], row["attempt_number"], row["requested_at_utc"])
        for row in transport_archived
    }
    removed = []
    transport_removed = []
    retained_total = 0
    for shard_index in range(num_shards):
        path = output_dir / "cache" / f"shard_{shard_index:03d}_raw_attempts.jsonl"
        if not path.exists():
            continue
        rows = read_jsonl(path)
        keep = []
        for row in rows:
            if row.get("error_type") == "TimeoutError":
                audit_row = {"cache_shard": shard_index, **row}
                key = (
                    shard_index,
                    row["problem_id"],
                    row["attempt_number"],
                    row["requested_at_utc"],
                )
                if key not in archive_keys:
                    removed.append(audit_row)
                    archive_keys.add(key)
            elif row.get("error_type") == "RuntimeError":
                audit_row = {"cache_shard": shard_index, **row}
                key = (
                    shard_index,
                    row["problem_id"],
                    row["attempt_number"],
                    row["requested_at_utc"],
                )
                if key not in transport_archive_keys:
                    transport_removed.append(audit_row)
                    transport_archive_keys.add(key)
            else:
                keep.append(row)
        if len(keep) != len(rows):
            write_jsonl_atomic(path, keep)
        retained_total += len(keep)
    archive = sorted(
        archived + removed,
        key=lambda row: (
            row["cache_shard"],
            row["problem_id"],
            row["attempt_number"],
            row["requested_at_utc"],
        ),
    )
    write_jsonl_atomic(archive_path, archive)
    transport_archive = sorted(
        transport_archived + transport_removed,
        key=lambda row: (
            row["cache_shard"],
            row["problem_id"],
            row["attempt_number"],
            row["requested_at_utc"],
        ),
    )
    write_jsonl_atomic(transport_archive_path, transport_archive)
    return {
        "removed_this_run": len(removed) + len(transport_removed),
        "removed_grade_timeouts_this_run": len(removed),
        "removed_transport_errors_this_run": len(transport_removed),
        "archived_total": len(archive),
        "transport_errors_archived_total": len(transport_archive),
        "active_cache_rows_after_repair": retained_total,
        "archive_file": str(archive_path.resolve()),
        "transport_archive_file": str(transport_archive_path.resolve()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data/stage1_math_full"))
    parser.add_argument("--num-shards", type=int, default=25)
    args = parser.parse_args()
    result = repair(args.output_dir, args.num_shards)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
