#!/usr/bin/env python3
"""Build fixed, disjoint pause-uniform training and emission-evaluation splits."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.stage1_smoke import insert_pause_before_steps


def select_probe_rows(
    rows: list[dict[str, Any]],
    *,
    train_count: int,
    eval_count: int,
    seed: int,
    training_k: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    if train_count < 1 or eval_count < 1:
        raise ValueError("train_count and eval_count must be positive")
    if train_count + eval_count > len(rows):
        raise ValueError("Requested probe split exceeds the available rows")
    if training_k < 1:
        raise ValueError("training_k must be positive")

    max_steps = max(int(row["n_steps"]) for row in rows)
    permutation = np.random.default_rng(seed).permutation(len(rows))
    train_indices = permutation[:train_count]
    eval_indices = permutation[train_count : train_count + eval_count]
    train_rows = [rows[int(index)] for index in train_indices]
    eval_rows = [rows[int(index)] for index in eval_indices]
    metadata = {
        "available_rows": len(rows),
        "train_count": train_count,
        "eval_count": eval_count,
        "seed": seed,
        "training_k": training_k,
        "max_steps": max_steps,
        "p_max": max_steps * training_k,
    }
    return train_rows, eval_rows, metadata


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(temporary, path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/stage1_3000_seed20260801/retained_traces.jsonl"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("data/pause_probe"))
    parser.add_argument("--train-count", type=int, default=256)
    parser.add_argument("--eval-count", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20260802)
    parser.add_argument("--training-k", type=int, default=8)
    args = parser.parse_args()

    rows = read_jsonl(args.input)
    train_rows, eval_rows, metadata = select_probe_rows(
        rows,
        train_count=args.train_count,
        eval_count=args.eval_count,
        seed=args.seed,
        training_k=args.training_k,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    parquet_rows = []
    for row in train_rows:
        pause_trace = insert_pause_before_steps(
            row["trace_text"],
            row["step_char_spans"],
            k=args.training_k,
        )
        parquet_rows.append(
            {
                "problem_id": row["problem_id"],
                "messages": [
                    {"role": "user", "content": row["question"]},
                    {"role": "assistant", "content": pause_trace},
                ],
            }
        )
    parquet_path = args.output_dir / "train_pause_uniform_k8.parquet"
    temporary_parquet = parquet_path.with_suffix(f".parquet.tmp.{os.getpid()}")
    pd.DataFrame(parquet_rows).to_parquet(temporary_parquet, index=False)
    os.replace(temporary_parquet, parquet_path)

    eval_output = [
        {
            "problem_id": row["problem_id"],
            "question": row["question"],
            "gold_answer": row["gold_answer"],
        }
        for row in eval_rows
    ]
    write_jsonl(args.output_dir / "emission_eval.jsonl", eval_output)

    metadata.update(
        {
            "source": str(args.input.resolve()),
            "train_problem_ids": [row["problem_id"] for row in train_rows],
            "eval_problem_ids": [row["problem_id"] for row in eval_rows],
            "train_parquet": str(parquet_path.resolve()),
            "eval_jsonl": str((args.output_dir / "emission_eval.jsonl").resolve()),
        }
    )
    (args.output_dir / "manifest.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(metadata, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
