#!/usr/bin/env python3
"""Surgically replace train-colliding rows in the frozen Phase-A MATH dev set."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from src.prepare_phase_a_math import (
    _canonical_question,
    read_jsonl,
    render_markdown,
    repair_math_dev,
    write_json_atomic,
    write_jsonl_atomic,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", type=Path, required=True)
    parser.add_argument("--math-test-parquet", type=Path, required=True)
    parser.add_argument("--math500", type=Path, required=True)
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--report-json", type=Path, required=True)
    parser.add_argument("--report-markdown", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260802)
    args = parser.parse_args()

    traces = read_jsonl(args.traces)
    math500 = read_jsonl(args.math500)
    current_dev = read_jsonl(args.dev)
    test_rows = pd.read_parquet(args.math_test_parquet).to_dict(orient="records")
    forbidden_questions = {
        row["question"] for row in traces
    } | {row["question"] for row in math500}
    repaired, audit = repair_math_dev(
        current_dev,
        test_rows,
        forbidden_questions=forbidden_questions,
        seed=args.seed,
    )
    if audit["removed_count"] != 2:
        raise ValueError(
            f"expected exactly two conservative train collisions, found {audit['removed_count']}"
        )
    train_keys = {_canonical_question(row["question"]) for row in traces}
    math500_keys = {_canonical_question(row["question"]) for row in math500}
    train_overlap = sum(_canonical_question(row["question"]) in train_keys for row in repaired)
    math500_overlap = sum(
        _canonical_question(row["question"]) in math500_keys for row in repaired
    )
    if train_overlap or math500_overlap or len(repaired) != 500:
        raise ValueError("repaired dev is not a clean 500-problem set")

    payload = json.loads(args.report_json.read_text())
    previous_hash = payload["dev_problem_id_sha256"]
    ids = [row["problem_id"] for row in repaired]
    payload.update(
        {
            "schema_version": 2,
            "dev_count": len(repaired),
            "dev_seed": args.seed,
            "dev_math500_overlap_count": math500_overlap,
            "dev_train_overlap_count": train_overlap,
            "dev_overlap_normalization": audit["normalization"],
            "dev_problem_id_sha256_before_train_overlap_repair": previous_hash,
            "dev_problem_id_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
            "dev_repair": audit,
        }
    )
    write_jsonl_atomic(args.dev, repaired)
    write_json_atomic(args.report_json, payload)
    args.report_markdown.write_text(render_markdown(payload), encoding="utf-8")
    print(json.dumps(payload["dev_repair"], ensure_ascii=False, indent=2))
    print(f"new_dev_sha256={payload['dev_problem_id_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
