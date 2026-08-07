#!/usr/bin/env python3
"""Build Addendum-E fixed-budget pause datasets for 1.5B/MATH Phase A."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import pandas as pd
from transformers import AutoTokenizer

from src.analyze_signal_overlap import stable_random_selection
from src.pause_utils import (
    PAUSE_TOKEN,
    allocate_fixed_pause_budget,
    insert_pause_counts,
)


BUDGETS = (32, 64, 128)
ARMS = ("pause_uniform", "pause_random", "pause_nll", "pause_excess", "pause_depth")
RANDOM_PLACEMENT_SEED = 20260802
SIGNAL_FIELDS = {
    "pause_nll": "selected_step_indices_nll",
    "pause_excess": "selected_step_indices_excess",
    "pause_depth": "selected_step_indices_depth",
}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    os.replace(temporary, path)


def _write_parquet_atomic(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    pd.DataFrame(rows).to_parquet(temporary, index=False)
    os.replace(temporary, path)


def _digest(values: list[str]) -> str:
    return hashlib.sha256("\n".join(values).encode()).hexdigest()


def _selected_steps(
    arm: str, trace: dict[str, Any], signal: dict[str, Any]
) -> frozenset[int]:
    n_steps = int(trace["n_steps"])
    if arm == "pause_uniform":
        return frozenset(range(n_steps))
    count = max(1, math.ceil(0.25 * n_steps))
    if arm == "pause_random":
        return stable_random_selection(
            trace["problem_id"],
            n_steps=n_steps,
            count=count,
            seed=RANDOM_PLACEMENT_SEED,
        )
    selected = signal[SIGNAL_FIELDS[arm]]
    if len(selected) != count or len(set(selected)) != count:
        raise ValueError(f"{trace['problem_id']}: invalid top-quarter selection for {arm}")
    return frozenset(int(index) for index in selected)


def _build_row(
    trace: dict[str, Any], signal: dict[str, Any], *, arm: str, budget: int
) -> dict[str, Any]:
    n_steps = int(trace["n_steps"])
    if len(trace["step_char_spans"]) != n_steps:
        raise ValueError(f"{trace['problem_id']}: step span count mismatch")
    selected = _selected_steps(arm, trace, signal)
    counts = allocate_fixed_pause_budget(selected, n_steps=n_steps, budget=budget)
    answer = insert_pause_counts(trace["trace_text"], trace["step_char_spans"], counts)
    if answer.count(PAUSE_TOKEN) != budget:
        raise AssertionError(f"{trace['problem_id']}: output does not contain exactly B pauses")
    return {
        "problem_id": trace["problem_id"],
        "arm": arm,
        "pause_budget": budget,
        "pause_weight": 1.0,
        "selected_step_indices": sorted(selected),
        "pause_counts_by_step": counts,
        "messages": [
            {"role": "user", "content": trace["question"]},
            {"role": "assistant", "content": answer},
        ],
    }


def prepare(
    *,
    traces_path: Path,
    signals_path: Path,
    lengths_path: Path,
    model_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    traces = _read_jsonl(traces_path)
    signals = _read_jsonl(signals_path)
    measurements = _read_jsonl(lengths_path)
    if len(traces) != 6434 or len(signals) != 6434 or len(measurements) != 6434:
        raise ValueError("expected exactly 6434 traces, signals, and length measurements")
    trace_ids = [row["problem_id"] for row in traces]
    if len(set(trace_ids)) != len(trace_ids):
        raise ValueError("duplicate trace problem_id")
    signal_by_id = {row["problem_id"]: row for row in signals}
    length_by_id = {row["problem_id"]: row for row in measurements}
    if set(signal_by_id) != set(trace_ids) or set(length_by_id) != set(trace_ids):
        raise ValueError("trace, signal, and length ID sets differ")

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    pause_id = tokenizer.convert_tokens_to_ids(PAUSE_TOKEN)
    if tokenizer(PAUSE_TOKEN, add_special_tokens=False)["input_ids"] != [pause_id]:
        raise ValueError("<pause> is not exactly one tokenizer token")

    output_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, dict[str, str]] = {arm: {} for arm in ARMS}
    observed_max_lengths: dict[str, dict[str, int]] = {arm: {} for arm in ARMS}
    for arm in ARMS:
        for budget in BUDGETS:
            rows = [
                _build_row(
                    trace,
                    signal_by_id[trace["problem_id"]],
                    arm=arm,
                    budget=budget,
                )
                for trace in traces
            ]
            path = output_dir / f"train_{arm}_B{budget}.parquet"
            _write_parquet_atomic(path, rows)
            files[arm][str(budget)] = str(path.resolve())
            maximum = max(int(length_by_id[problem_id]["standard"]) + budget for problem_id in trace_ids)
            if maximum > 4096:
                raise ValueError(f"{arm} B={budget} exceeds max_length=4096")
            observed_max_lengths[arm][str(budget)] = maximum

    manifest = {
        "schema_version": 1,
        "spec_addendum": "E",
        "source_traces": str(traces_path.resolve()),
        "source_signals": str(signals_path.resolve()),
        "source_lengths": str(lengths_path.resolve()),
        "model_path": str(model_path.resolve()),
        "trace_count": len(traces),
        "trace_id_sha256": _digest(trace_ids),
        "budgets": list(BUDGETS),
        "arms": list(ARMS),
        "allocation_rule": "floor((i+1)B/|S|)-floor(iB/|S|) over sorted selected steps",
        "random_placement_seed": RANDOM_PLACEMENT_SEED,
        "pause_token": PAUSE_TOKEN,
        "pause_weight": 1.0,
        "max_length": 4096,
        "truncation": "error",
        "pad_mode": "no_padding",
        "files": files,
        "maximum_sequence_length": observed_max_lengths,
    }
    _write_json_atomic(output_dir / "fixed_b_manifest.json", manifest)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--traces", type=Path, default=Path("data/stage1_math_full/retained_traces.jsonl")
    )
    parser.add_argument(
        "--signals",
        type=Path,
        default=Path(
            "data/stage1b_signals_qwen25_1p5b_math/signals_qwen25_1p5b_math.jsonl"
        ),
    )
    parser.add_argument(
        "--lengths",
        type=Path,
        default=Path("data/phase_a_1p5b_math/training_length_measurements.jsonl"),
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("checkpoints/setting_scan/base_1p5b_mean_initialized"),
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("data/phase_a_1p5b_math/fixed_b")
    )
    args = parser.parse_args()
    payload = prepare(
        traces_path=args.traces,
        signals_path=args.signals,
        lengths_path=args.lengths,
        model_path=args.model_path,
        output_dir=args.output_dir,
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
