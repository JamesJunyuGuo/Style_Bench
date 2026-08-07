#!/usr/bin/env python3
"""Build 4096-token MATH reweight_nll training parquets for Phase A."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
import numpy as np
import torch
from transformers import AutoTokenizer

from src.prepare_phase_a_data import read_jsonl, validate_signal_row, write_parquet_atomic
from src.stage1b_signals import _render_and_align


LAMBDAS = (2, 4, 8)
MAX_LENGTH = 4096


def _messages(question: str, answer: str) -> list[dict[str, str]]:
    return [
        {"role": "user", "content": question},
        {"role": "assistant", "content": answer},
    ]


def build_rows(
    traces: list[dict[str, Any]], signal_by_id: dict[str, dict[str, Any]], tokenizer
) -> tuple[dict[int, list[dict[str, Any]]], dict[str, Any], list[dict[str, Any]]]:
    outputs = {value: [] for value in LAMBDAS}
    selected_target_count = 0
    maximum_length = 0
    supervised_counts = []
    for trace in traces:
        signal = signal_by_id[trace["problem_id"]]
        aligned = _render_and_align(trace, tokenizer, MAX_LENGTH)
        sequence_length = int(aligned["input_ids"].shape[1])
        maximum_length = max(maximum_length, sequence_length)
        prompt_ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": trace["question"]}],
            tokenize=True,
            add_generation_prompt=True,
        )
        full_ids = aligned["input_ids"][0].tolist()
        if full_ids[: len(prompt_ids)] != prompt_ids:
            raise ValueError(f"{trace['problem_id']}: prompt is not an exact token prefix")
        supervised_count = sequence_length - len(prompt_ids)
        if supervised_count <= 0:
            raise ValueError(f"{trace['problem_id']}: no supervised response tokens")
        supervised_counts.append(
            {"problem_id": trace["problem_id"], "supervised_response_tokens": supervised_count}
        )
        selected = sorted(set(signal["selected_step_indices_nll"]))
        selected_positions: list[int] = []
        for step_index in selected:
            value_indices = aligned["step_value_indices"][step_index]
            positions = aligned["target_positions"][value_indices].tolist()
            selected_positions.extend(int(position) for position in positions)
        if not selected_positions or len(set(selected_positions)) != len(selected_positions):
            raise ValueError(f"{trace['problem_id']}: empty or overlapping selected token positions")
        selected_target_count += len(selected_positions)
        for value in LAMBDAS:
            weights = torch.ones(sequence_length, dtype=torch.float32)
            weights[selected_positions] = float(value)
            outputs[value].append(
                {
                    "problem_id": trace["problem_id"],
                    "arm": "reweight_nll",
                    "selected_step_indices": selected,
                    "reweight_lambda": float(value),
                    "messages": _messages(trace["question"], trace["trace_text"]),
                    "loss_weights": weights.tolist(),
                }
            )
    return outputs, {
        "maximum_sequence_length": maximum_length,
        "selected_target_count": selected_target_count,
    }, supervised_counts


def dilution_prediction(supervised_counts: list[dict[str, Any]], *, budget: int = 64) -> dict[str, Any]:
    values = np.asarray(
        [row["supervised_response_tokens"] for row in supervised_counts], dtype=np.float64
    )
    factors = values / (values + budget)
    aggregate_factor = float(values.sum() / (values.sum() + budget * len(values)))
    quantiles = (0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0)
    return {
        "trace_count": len(values),
        "pause_budget": budget,
        "supervised_response_token_N": {
            "mean": float(values.mean()),
            "std": float(values.std()),
            "quantiles": {
                str(q): float(np.quantile(values, q, method="linear")) for q in quantiles
            },
        },
        "per_sequence_dilution_N_over_N_plus_B": {
            "mean": float(factors.mean()),
            "std": float(factors.std()),
            "quantiles": {
                str(q): float(np.quantile(factors, q, method="linear")) for q in quantiles
            },
        },
        "corpus_weighted_dilution_factor": aggregate_factor,
        "selected_standard_lr": 4e-6,
        "predicted_pause_lr_if_pure_dilution": 4e-6 / aggregate_factor,
        "prediction_rule": "LR_pause*=LR_standard*/(sum(N)/sum(N+B))",
    }


def prepare(
    *,
    traces_path: Path,
    signals_path: Path,
    model_path: Path,
    output_dir: Path,
    prediction_output: Path,
    prediction_report: Path,
) -> dict[str, Any]:
    traces = read_jsonl(traces_path)
    signals = read_jsonl(signals_path)
    if len(traces) != 6434 or len(signals) != 6434:
        raise ValueError("expected exactly 6434 MATH traces and signal rows")
    signal_by_id: dict[str, dict[str, Any]] = {}
    for signal in signals:
        validate_signal_row(signal)
        problem_id = signal["problem_id"]
        if problem_id in signal_by_id:
            raise ValueError(f"duplicate signal problem_id {problem_id}")
        signal_by_id[problem_id] = signal
    trace_ids = [row["problem_id"] for row in traces]
    if len(set(trace_ids)) != len(trace_ids) or set(trace_ids) != set(signal_by_id):
        raise ValueError("trace IDs are duplicated or differ from signal IDs")
    for trace in traces:
        if int(trace["n_steps"]) != int(signal_by_id[trace["problem_id"]]["n_steps"]):
            raise ValueError(f"{trace['problem_id']}: trace/signal step count mismatch")

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    outputs, audit, supervised_counts = build_rows(traces, signal_by_id, tokenizer)
    if audit["maximum_sequence_length"] > MAX_LENGTH:
        raise ValueError("MATH reweight data exceeds max_length=4096")
    output_dir.mkdir(parents=True, exist_ok=True)
    files = {}
    for value in LAMBDAS:
        path = output_dir / f"train_reweight_nll_lambda_{value}.parquet"
        write_parquet_atomic(path, outputs[value])
        files[str(value)] = str(path.resolve())

    counts_path = output_dir / "supervised_response_token_counts.jsonl"
    temporary_counts = counts_path.with_suffix(counts_path.suffix + f".tmp.{os.getpid()}")
    with temporary_counts.open("w", encoding="utf-8") as handle:
        for row in supervised_counts:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(temporary_counts, counts_path)
    prediction = dilution_prediction(supervised_counts, budget=64)
    prediction.update(
        {
            "schema_version": 1,
            "status": "pre_registered_before_lower_LR_outputs",
            "counts_file": str(counts_path.resolve()),
            "rough_prior_from_N_approx_500": 4.5e-6,
            "falsification_reading": {
                "near_prediction": "supports denominator dilution as the main cause of the B=64 regression",
                "far_from_prediction": "requires an additional mechanism beyond denominator dilution",
            },
        }
    )
    prediction_output.parent.mkdir(parents=True, exist_ok=True)
    temporary_prediction = prediction_output.with_suffix(
        prediction_output.suffix + f".tmp.{os.getpid()}"
    )
    temporary_prediction.write_text(json.dumps(prediction, indent=2) + "\n")
    os.replace(temporary_prediction, prediction_output)
    n = prediction["supervised_response_token_N"]
    d = prediction["per_sequence_dilution_N_over_N_plus_B"]
    prediction_report.parent.mkdir(parents=True, exist_ok=True)
    temporary_report = prediction_report.with_suffix(
        prediction_report.suffix + f".tmp.{os.getpid()}"
    )
    temporary_report.write_text(
        "\n".join(
            [
                "# Pre-registered B=64 dilution prediction",
                "",
                f"- Traces: {prediction['trace_count']}",
                f"- Supervised response N mean/median: {n['mean']:.2f} / {n['quantiles']['0.5']:.2f}",
                f"- Per-sequence N/(N+B) mean/median: {d['mean']:.6f} / {d['quantiles']['0.5']:.6f}",
                f"- Corpus-weighted dilution factor: {prediction['corpus_weighted_dilution_factor']:.6f}",
                f"- Pure-dilution predicted pause LR: {prediction['predicted_pause_lr_if_pure_dilution']:.8g}",
                "",
                "This value was computed before the lower-LR pause outputs were observed.",
            ]
        )
        + "\n"
    )
    os.replace(temporary_report, prediction_report)

    manifest = {
        "schema_version": 1,
        "spec_addendum": "D/E/F",
        "source_traces": str(traces_path.resolve()),
        "source_signals": str(signals_path.resolve()),
        "model_path": str(model_path.resolve()),
        "trace_count": len(traces),
        "trace_problem_id_sha256": hashlib.sha256("\n".join(trace_ids).encode()).hexdigest(),
        "lambdas": list(LAMBDAS),
        "signal": "student_nll_top_25_percent_steps",
        "max_length": MAX_LENGTH,
        "truncation": "error",
        "pad_mode": "no_padding",
        "loss_mask_dtype": "torch.float32",
        **audit,
        "files": files,
        "supervised_response_token_counts": str(counts_path.resolve()),
        "dilution_prediction": str(prediction_output.resolve()),
    }
    path = output_dir / "reweight_manifest.json"
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    os.replace(temporary, path)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--traces", type=Path, default=Path("data/stage1_math_full/retained_traces.jsonl")
    )
    parser.add_argument(
        "--signals",
        type=Path,
        default=Path("data/stage1b_signals_qwen25_1p5b_math/signals_qwen25_1p5b_math.jsonl"),
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("checkpoints/setting_scan/base_1p5b_mean_initialized"),
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("data/phase_a_1p5b_math/reweight")
    )
    parser.add_argument(
        "--prediction-output",
        type=Path,
        default=Path("results/phase_a_1p5b_math/pause_dilution_prediction.json"),
    )
    parser.add_argument(
        "--prediction-report",
        type=Path,
        default=Path("results/phase_a_1p5b_math/pause_dilution_prediction.md"),
    )
    args = parser.parse_args()
    manifest = prepare(
        traces_path=args.traces,
        signals_path=args.signals,
        model_path=args.model_path,
        output_dir=args.output_dir,
        prediction_output=args.prediction_output,
        prediction_report=args.prediction_report,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
