#!/usr/bin/env python3
"""Validate and compact the multi-seed pause-emission probe."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Iterable

from src.pause_probe import select_min_robust_weight, summarize_weight_across_seeds


WEIGHTS = (0.01, 0.05, 0.2, 0.5, 1.0)
TRAINING_SEEDS = (20260802, 20260803, 20260804)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _write_jsonl_atomic(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _tag(weight: float) -> str:
    return str(weight).replace(".", "p")


def aggregate(results_dir: Path, manifest_path: Path, *, prune_run_results: bool) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    data_split_seed = int(manifest["seed"])
    expected_eval_ids = list(manifest["eval_problem_ids"])
    per_weight: list[dict[str, Any]] = []
    all_generations: list[dict[str, Any]] = []
    prune_paths: list[Path] = []

    for weight in WEIGHTS:
        seed_summaries = []
        for training_seed in TRAINING_SEEDS:
            run_dir = results_dir / "runs" / f"seed_{training_seed}" / f"wp_{_tag(weight)}"
            summary_path = run_dir / "summary.json"
            generations_path = run_dir / "generations.jsonl"
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            rows = _read_jsonl(generations_path)
            if (
                float(summary["pause_token_weight"]) != weight
                or int(summary["training_seed"]) != training_seed
                or int(summary["data_split_seed"]) != data_split_seed
                or summary["generation_mode"] != "greedy"
                or int(summary["sample_count"]) != len(expected_eval_ids)
            ):
                raise ValueError(f"Stale or inconsistent summary under {run_dir}")
            if [row["problem_id"] for row in rows] != expected_eval_ids:
                raise ValueError(f"Generation IDs or order do not match the fixed eval split: {run_dir}")
            if any(
                float(row["pause_token_weight"]) != weight
                or int(row["training_seed"]) != training_seed
                or int(row["data_split_seed"]) != data_split_seed
                for row in rows
            ):
                raise ValueError(f"Generation metadata mismatch under {run_dir}")
            seed_summaries.append(summary)
            all_generations.extend(rows)
            prune_paths.extend((generations_path, summary_path))
        per_weight.append(summarize_weight_across_seeds(seed_summaries))

    expected_rows = len(WEIGHTS) * len(TRAINING_SEEDS) * len(expected_eval_ids)
    keys = {
        (int(row["training_seed"]), float(row["pause_token_weight"]), row["problem_id"])
        for row in all_generations
    }
    if len(all_generations) != expected_rows or len(keys) != expected_rows:
        raise ValueError("Multi-seed generations are incomplete or duplicated")

    selected = select_min_robust_weight(per_weight)
    p_max = int(manifest["p_max"])
    payload = {
        "weights_in_ascending_order": list(WEIGHTS),
        "training_seeds": list(TRAINING_SEEDS),
        "data_split_seed": data_split_seed,
        "training_k": int(manifest["training_k"]),
        "eval_samples_per_seed_weight": len(expected_eval_ids),
        "generation_mode": "greedy",
        "reliability_rule": (
            "every seed independently has emission_rate>=0.95, mean/k in [0.75,1.25], "
            "and zero consecutive-32 cap activations"
        ),
        "selection_rule": "smallest weight reliable for every training seed; accuracy excluded",
        "per_weight": per_weight,
        "selected": selected,
        "p_max": p_max,
        "pause_total_weight_C": (
            float(selected["pause_token_weight"]) * p_max if selected is not None else None
        ),
        "pause_count_fidelity_metric": (
            "mean_to_training_k_ratio is tracked as an early indicator for SPEC section 3.4"
        ),
        "all_generations_file": str((results_dir / "all_generations.jsonl").resolve()),
        "generation_row_count": len(all_generations),
        "run_results_pruned_after_validation": bool(prune_run_results),
    }
    _write_jsonl_atomic(results_dir / "all_generations.jsonl", all_generations)
    _write_json_atomic(results_dir / "summary.json", payload)
    if len(_read_jsonl(results_dir / "all_generations.jsonl")) != expected_rows:
        raise RuntimeError("Refusing to prune because consolidated generation count changed")

    if prune_run_results:
        for path in prune_paths:
            path.unlink()
        for training_seed in TRAINING_SEEDS:
            seed_dir = results_dir / "runs" / f"seed_{training_seed}"
            for weight in WEIGHTS:
                (seed_dir / f"wp_{_tag(weight)}").rmdir()
            seed_dir.rmdir()
        (results_dir / "runs").rmdir()
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=Path("results/pause_probe_multiseed"))
    parser.add_argument("--manifest", type=Path, default=Path("data/pause_probe/manifest.json"))
    parser.add_argument("--prune-run-results", action="store_true")
    args = parser.parse_args()
    payload = aggregate(args.results_dir, args.manifest, prune_run_results=args.prune_run_results)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if payload["selected"] is not None else 2


if __name__ == "__main__":
    raise SystemExit(main())
