#!/usr/bin/env python3
"""Materialize and validate the complete HuggingFaceH4/MATH-500 test split."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


DATASET_ID = "HuggingFaceH4/MATH-500"
SOURCE = f"{DATASET_ID}:test"


def prepare_rows(items: Iterable[dict[str, Any]], *, expected_count: int = 500) -> list[dict[str, Any]]:
    items = list(items)
    if len(items) != expected_count:
        raise ValueError(f"expected {expected_count} MATH-500 rows, found {len(items)}")
    unique_ids = [str(item["unique_id"]) for item in items]
    if len(unique_ids) != len(set(unique_ids)):
        raise ValueError("duplicate unique_id in MATH-500")
    required = {"unique_id", "problem", "answer", "subject", "level"}
    rows = []
    for index, item in enumerate(items):
        missing = required - item.keys()
        if missing:
            raise ValueError(f"MATH-500 row {index} missing fields: {sorted(missing)}")
        level = str(item["level"])
        if not level.startswith("Level "):
            level = f"Level {level}"
        rows.append(
            {
                "problem_id": f"math500_{item['unique_id']}",
                "source_index": index,
                "source_unique_id": str(item["unique_id"]),
                "source": SOURCE,
                "level": level,
                "subject": str(item["subject"]),
                "question": str(item["problem"]),
                "gold_answer": str(item["answer"]),
            }
        )
    return rows


def write_jsonl_atomic(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(temporary, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data/setting_scan_math500"))
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--revision", default="main")
    args = parser.parse_args()

    from datasets import load_dataset

    dataset = load_dataset(
        DATASET_ID,
        split="test",
        revision=args.revision,
        cache_dir=str(args.cache_dir) if args.cache_dir else None,
    )
    rows = prepare_rows(dataset, expected_count=500)
    output_path = args.output_dir / "test_math500_500.jsonl"
    write_jsonl_atomic(output_path, rows)
    ids = [row["source_unique_id"] for row in rows]
    manifest = {
        "schema_version": 1,
        "dataset": DATASET_ID,
        "split": "test",
        "requested_revision": args.revision,
        "dataset_fingerprint": getattr(dataset, "_fingerprint", None),
        "row_count": len(rows),
        "unique_id_count": len(set(ids)),
        "unique_id_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
        "level_counts": dict(sorted(Counter(row["level"] for row in rows).items())),
        "subject_counts": dict(sorted(Counter(row["subject"] for row in rows).items())),
        "eval_file": str(output_path.resolve()),
    }
    manifest_path = args.output_dir / "manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = manifest_path.with_suffix(manifest_path.suffix + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    os.replace(temporary, manifest_path)
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

