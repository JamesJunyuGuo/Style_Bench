#!/usr/bin/env python3
"""Prepare frozen Phase A train/dev/test artifacts from retained Stage 1 traces."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

from src.analyze_signal_overlap import stable_random_selection
from src.pause_utils import insert_pause_at_selected_steps
from src.stage1b_signals import _render_and_align


SPLIT_SEED = 20260802
RANDOM_PLACEMENT_SEED = 20260802
TEST_SUBSET_SEED = 20260802
DEV_COUNT = 500
TEST_COUNT = 400
MAX_LENGTH = 2048
DEFAULT_GSM8K_TEST_ARROW = Path(
    "/anvil/scratch/x-jguo7/cache/huggingface/datasets/openai___gsm8k/main/0.0.0/"
    "740312add88f781978c0658806c59bc2815b9866/gsm8k-test.arrow"
)
SIGNAL_FIELDS = {
    "pause_nll": "selected_step_indices_nll",
    "pause_excess": "selected_step_indices_excess",
    "pause_depth": "selected_step_indices_depth",
}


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


def write_parquet_atomic(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    pd.DataFrame(rows).to_parquet(temporary, index=False)
    os.replace(temporary, path)


def split_train_dev(
    rows: list[dict[str, Any]], *, dev_count: int, seed: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not 0 < dev_count < len(rows):
        raise ValueError("dev_count must leave at least one train row")
    permutation = np.random.default_rng(seed).permutation(len(rows))
    dev_indices = {int(index) for index in permutation[:dev_count]}
    train = [row for index, row in enumerate(rows) if index not in dev_indices]
    dev = [row for index, row in enumerate(rows) if index in dev_indices]
    return train, dev


def validate_signal_row(row: dict[str, Any]) -> None:
    if row.get("status") != "ok":
        raise ValueError(f"{row.get('problem_id')}: signal status is not ok")
    n_steps = row.get("n_steps")
    if type(n_steps) is not int or n_steps <= 0:
        raise ValueError(f"{row.get('problem_id')}: invalid n_steps")
    expected = max(1, math.ceil(0.25 * n_steps))
    for field in SIGNAL_FIELDS.values():
        indices = row.get(field)
        if not isinstance(indices, list) or any(type(index) is not int for index in indices):
            raise ValueError(f"{row.get('problem_id')}: invalid {field}")
        if len(indices) != expected or len(set(indices)) != expected:
            raise ValueError(f"{row.get('problem_id')}: {field} count is not top-quarter")
        if any(index < 0 or index >= n_steps for index in indices):
            raise ValueError(f"{row.get('problem_id')}: {field} index out of bounds")


def _messages(question: str, answer: str) -> list[dict[str, str]]:
    return [
        {"role": "user", "content": question},
        {"role": "assistant", "content": answer},
    ]


def _base_training_row(row: dict[str, Any], *, arm: str, answer: str) -> dict[str, Any]:
    return {
        "problem_id": row["problem_id"],
        "arm": arm,
        "messages": _messages(row["question"], answer),
    }


def _reweight_row(
    row: dict[str, Any],
    signal: dict[str, Any],
    *,
    tokenizer,
    reweight_lambda: float,
) -> dict[str, Any]:
    aligned = _render_and_align(row, tokenizer, MAX_LENGTH)
    weights = torch.ones(aligned["input_ids"].shape[1], dtype=torch.float32)
    selected = set(signal["selected_step_indices_nll"])
    for step_index in selected:
        value_indices = aligned["step_value_indices"][step_index]
        target_positions = aligned["target_positions"][value_indices]
        weights[target_positions] = reweight_lambda
    result = _base_training_row(row, arm="reweight_nll", answer=row["trace_text"])
    result["selected_step_indices"] = sorted(selected)
    result["reweight_lambda"] = float(reweight_lambda)
    result["loss_weights"] = weights.tolist()
    return result


def _pause_selection(
    arm: str, row: dict[str, Any], signal: dict[str, Any]
) -> frozenset[int]:
    if arm == "pause_uniform":
        return frozenset(range(row["n_steps"]))
    if arm == "pause_random":
        count = max(1, math.ceil(0.25 * row["n_steps"]))
        return stable_random_selection(
            row["problem_id"],
            n_steps=row["n_steps"],
            count=count,
            seed=RANDOM_PLACEMENT_SEED,
        )
    return frozenset(signal[SIGNAL_FIELDS[arm]])


def _pause_row(
    row: dict[str, Any], signal: dict[str, Any], *, arm: str, k: int
) -> dict[str, Any]:
    selected = _pause_selection(arm, row, signal)
    answer = insert_pause_at_selected_steps(
        row["trace_text"], row["step_char_spans"], selected, k=k
    )
    result = _base_training_row(row, arm=arm, answer=answer)
    result["selected_step_indices"] = sorted(selected)
    result["k"] = k
    return result


def _id_digest(rows: list[dict[str, Any]]) -> str:
    joined = "\n".join(row["problem_id"] for row in rows)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def _load_gsm8k_test(path: Path, count: int, seed: int) -> list[dict[str, Any]]:
    from datasets import Dataset

    if not path.is_file():
        raise FileNotFoundError(f"cached GSM8K test Arrow file not found: {path}")
    dataset = Dataset.from_file(str(path))
    if count > len(dataset):
        raise ValueError("requested GSM8K test subset exceeds dataset")
    indices = np.random.default_rng(seed).choice(len(dataset), size=count, replace=False)
    rows = []
    for index in indices:
        item = dataset[int(index)]
        gold = str(item["answer"]).rsplit("####", maxsplit=1)[-1].strip().replace(",", "")
        rows.append(
            {
                "problem_id": f"gsm8k_test_{int(index):05d}",
                "source_index": int(index),
                "question": item["question"],
                "gold_answer": gold,
            }
        )
    return rows


def prepare(
    *,
    traces_path: Path,
    signals_path: Path,
    model_path: Path,
    output_dir: Path,
    shared_k: int | None,
    gsm8k_test_arrow: Path = DEFAULT_GSM8K_TEST_ARROW,
) -> dict[str, Any]:
    traces = read_jsonl(traces_path)
    signals = read_jsonl(signals_path)
    signal_by_id: dict[str, dict[str, Any]] = {}
    for signal in signals:
        validate_signal_row(signal)
        problem_id = signal["problem_id"]
        if problem_id in signal_by_id:
            raise ValueError(f"duplicate signal problem_id {problem_id}")
        signal_by_id[problem_id] = signal
    trace_ids = [row["problem_id"] for row in traces]
    if len(set(trace_ids)) != len(trace_ids):
        raise ValueError("duplicate trace problem_id")
    if set(trace_ids) != set(signal_by_id):
        raise ValueError("trace and signal problem_id sets differ")
    for row in traces:
        if row["n_steps"] != signal_by_id[row["problem_id"]]["n_steps"]:
            raise ValueError(f"{row['problem_id']}: trace/signal n_steps mismatch")

    train_rows, dev_rows = split_train_dev(traces, dev_count=DEV_COUNT, seed=SPLIT_SEED)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    pause_token_id = tokenizer.convert_tokens_to_ids("<pause>")
    if tokenizer("<pause>", add_special_tokens=False)["input_ids"] != [pause_token_id]:
        raise ValueError("model tokenizer does not encode <pause> as one token")

    output_dir.mkdir(parents=True, exist_ok=True)
    standard_rows = [
        _base_training_row(row, arm="standard", answer=row["trace_text"])
        for row in train_rows
    ]
    write_parquet_atomic(output_dir / "train_standard.parquet", standard_rows)

    for reweight_lambda in (2, 4, 8):
        reweighted = [
            _reweight_row(
                row,
                signal_by_id[row["problem_id"]],
                tokenizer=tokenizer,
                reweight_lambda=reweight_lambda,
            )
            for row in train_rows
        ]
        write_parquet_atomic(
            output_dir / f"train_reweight_nll_lambda_{reweight_lambda}.parquet", reweighted
        )

    for k in (2, 4, 8):
        uniform = [
            _pause_row(
                row, signal_by_id[row["problem_id"]], arm="pause_uniform", k=k
            )
            for row in train_rows
        ]
        write_parquet_atomic(output_dir / f"train_pause_uniform_k{k}.parquet", uniform)

    placement_files: dict[str, str] = {}
    if shared_k is not None:
        if shared_k not in (2, 4, 8):
            raise ValueError("shared_k must be one of 2, 4, 8")
        for arm in ("pause_random", "pause_nll", "pause_excess", "pause_depth"):
            arm_rows = [
                _pause_row(
                    row, signal_by_id[row["problem_id"]], arm=arm, k=shared_k
                )
                for row in train_rows
            ]
            path = output_dir / f"train_{arm}_k{shared_k}.parquet"
            write_parquet_atomic(path, arm_rows)
            placement_files[arm] = str(path.resolve())

    dev_eval = [
        {
            "problem_id": row["problem_id"],
            "question": row["question"],
            "gold_answer": row["gold_answer"],
        }
        for row in dev_rows
    ]
    test_eval = _load_gsm8k_test(gsm8k_test_arrow, TEST_COUNT, TEST_SUBSET_SEED)
    write_jsonl_atomic(output_dir / "dev_gsm8k_500.jsonl", dev_eval)
    write_jsonl_atomic(output_dir / "test_gsm8k_400.jsonl", test_eval)

    manifest = {
        "schema_version": 1,
        "source_traces": str(traces_path.resolve()),
        "source_signals": str(signals_path.resolve()),
        "model_path": str(model_path.resolve()),
        "max_length": MAX_LENGTH,
        "truncation": "error",
        "pad_mode": "no_padding",
        "split_seed": SPLIT_SEED,
        "random_placement_seed": RANDOM_PLACEMENT_SEED,
        "test_subset_seed": TEST_SUBSET_SEED,
        "gsm8k_test_arrow": str(gsm8k_test_arrow.resolve()),
        "available_count": len(traces),
        "train_count": len(train_rows),
        "dev_count": len(dev_rows),
        "test_count": len(test_eval),
        "train_problem_id_sha256": _id_digest(train_rows),
        "dev_problem_id_sha256": _id_digest(dev_rows),
        "test_problem_id_sha256": _id_digest(test_eval),
        "shared_k": shared_k,
        "placement_files": placement_files,
        "core_files": {
            "standard": str((output_dir / "train_standard.parquet").resolve()),
            "reweight_nll": {
                str(value): str(
                    (output_dir / f"train_reweight_nll_lambda_{value}.parquet").resolve()
                )
                for value in (2, 4, 8)
            },
            "pause_uniform": {
                str(value): str(
                    (output_dir / f"train_pause_uniform_k{value}.parquet").resolve()
                )
                for value in (2, 4, 8)
            },
        },
    }
    manifest_path = output_dir / "manifest.json"
    temporary = manifest_path.with_suffix(f".json.tmp.{os.getpid()}")
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    os.replace(temporary, manifest_path)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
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
        "--model-path", type=Path, default=Path("checkpoints/pause_probe/base_mean_initialized")
    )
    parser.add_argument("--output-dir", type=Path, default=Path("data/phase_a"))
    parser.add_argument("--shared-k", type=int, choices=(2, 4, 8))
    parser.add_argument(
        "--gsm8k-test-arrow", type=Path, default=DEFAULT_GSM8K_TEST_ARROW
    )
    args = parser.parse_args()
    manifest = prepare(
        traces_path=args.traces,
        signals_path=args.signals,
        model_path=args.model_path,
        output_dir=args.output_dir,
        shared_k=args.shared_k,
        gsm8k_test_arrow=args.gsm8k_test_arrow,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
