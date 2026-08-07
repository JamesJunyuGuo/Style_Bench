#!/usr/bin/env python3
"""Validate the shared generation limit and consolidate setting-scan outputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


DEFAULT_CELLS = (
    "qwen25_1p5b_gsm8k",
    "qwen25_3b_gsm8k",
    "qwen25_1p5b_math_full",
    "qwen25_3b_math_full",
)
DEFAULT_ARMS = ("base", "standard")
DEFAULT_SEEDS = (20260802, 20260803)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def _validate_summary(summary: dict[str, Any]) -> None:
    required = {
        "cell",
        "arm",
        "run_seed",
        "max_new_tokens",
        "sample_count",
        "outcome_counts",
    }
    missing = required - summary.keys()
    if missing:
        raise ValueError(f"summary missing fields: {sorted(missing)}")
    count = int(summary["sample_count"])
    if count <= 0:
        raise ValueError("summary sample_count must be positive")
    outcome_total = sum(int(value) for value in summary["outcome_counts"].values())
    if outcome_total != count:
        raise ValueError(
            f"outcome counts sum to {outcome_total}, expected sample_count {count}"
        )


def analyze_truncation_summaries(
    summaries: Iterable[dict[str, Any]],
    *,
    expected_cells: Iterable[str] = DEFAULT_CELLS,
    expected_arms: Iterable[str] = DEFAULT_ARMS,
    expected_seeds: Iterable[int] = DEFAULT_SEEDS,
    threshold: float = 0.02,
) -> dict[str, Any]:
    """Apply the strict pooled arm-level truncation gate."""
    summaries = list(summaries)
    cells = tuple(expected_cells)
    arms = tuple(expected_arms)
    seeds = tuple(int(seed) for seed in expected_seeds)
    expected = {(cell, arm, seed) for cell in cells for arm in arms for seed in seeds}
    indexed: dict[tuple[str, str, int], dict[str, Any]] = {}
    for summary in summaries:
        _validate_summary(summary)
        key = (str(summary["cell"]), str(summary["arm"]), int(summary["run_seed"]))
        if key in indexed:
            raise ValueError(f"duplicate summary for {key}")
        indexed[key] = summary
    actual = set(indexed)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise ValueError(f"summary grid mismatch; missing={missing}, extra={extra}")

    limits = {int(summary["max_new_tokens"]) for summary in summaries}
    if len(limits) != 1:
        raise ValueError(f"expected one shared max_new_tokens, found {sorted(limits)}")
    shared_limit = limits.pop()

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for summary in summaries:
        grouped[(str(summary["cell"]), str(summary["arm"]))].append(summary)
    arm_results = []
    for cell in cells:
        for arm in arms:
            rows = sorted(grouped[(cell, arm)], key=lambda row: int(row["run_seed"]))
            pooled_count = sum(int(row["sample_count"]) for row in rows)
            pooled_truncated = sum(
                int(row["outcome_counts"].get("truncated", 0)) for row in rows
            )
            pooled_rate = pooled_truncated / pooled_count
            seed_rates = {
                str(int(row["run_seed"])): int(row["outcome_counts"].get("truncated", 0))
                / int(row["sample_count"])
                for row in rows
            }
            arm_results.append(
                {
                    "cell": cell,
                    "arm": arm,
                    "pooled_truncated_count": pooled_truncated,
                    "pooled_sample_count": pooled_count,
                    "pooled_truncation_rate": pooled_rate,
                    "seed_truncation_rates": seed_rates,
                    "threshold": threshold,
                    "comparison": "strictly less than",
                    "passed": pooled_rate < threshold,
                }
            )
    return {
        "schema_version": 1,
        "shared_max_new_tokens": shared_limit,
        "threshold": threshold,
        "threshold_is_strict": True,
        "summary_count": len(summaries),
        "arms": arm_results,
        "all_arms_below_2pct": all(row["passed"] for row in arm_results),
    }


def consolidate_generation_files(
    inputs: Iterable[Path],
    output: Path,
    *,
    expected_rows_per_file: int | None = None,
    prune_inputs: bool = False,
) -> dict[str, Any]:
    """Create one validated JSONL, then optionally remove redundant run files."""
    inputs = [Path(path) for path in inputs]
    if not inputs:
        raise ValueError("no generation files supplied")
    output_resolved = output.resolve()
    if any(path.resolve() == output_resolved for path in inputs):
        raise ValueError("output must not also be an input")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + f".tmp.{os.getpid()}")
    required = ("cell", "arm", "run_seed", "problem_id", "sample_index")
    seen: set[tuple[Any, ...]] = set()
    row_count = 0
    digest = hashlib.sha256()
    try:
        with temporary.open("wb") as target:
            for path in inputs:
                file_count = 0
                with path.open("r", encoding="utf-8") as source:
                    for line_number, line in enumerate(source, start=1):
                        if not line.strip():
                            continue
                        row = json.loads(line)
                        missing = [field for field in required if field not in row]
                        if missing:
                            raise ValueError(f"{path}:{line_number} missing {missing}")
                        key = tuple(row[field] for field in required)
                        if key in seen:
                            raise ValueError(f"duplicate generation key: {key}")
                        seen.add(key)
                        encoded = (
                            json.dumps(row, ensure_ascii=False, separators=(",", ":"))
                            + "\n"
                        ).encode("utf-8")
                        target.write(encoded)
                        digest.update(encoded)
                        row_count += 1
                        file_count += 1
                if expected_rows_per_file is not None and file_count != expected_rows_per_file:
                    raise ValueError(
                        f"{path} has {file_count} rows, expected {expected_rows_per_file}"
                    )
        os.replace(temporary, output)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    if prune_inputs:
        for path in inputs:
            path.unlink()
    return {
        "output": str(output.resolve()),
        "input_file_count": len(inputs),
        "row_count": row_count,
        "sha256": digest.hexdigest(),
        "pruned_input_files": prune_inputs,
    }


def render_markdown(payload: dict[str, Any]) -> str:
    verdict = "PASS" if payload["all_arms_below_2pct"] else "FAIL"
    lines = [
        "# Shared evaluation-length truncation gate",
        "",
        f"- Shared `max_new_tokens`: **{payload['shared_max_new_tokens']}**",
        "- Gate: every pooled cell/arm truncation rate is strictly below 2%.",
        f"- Overall gate: **{verdict}**",
        "",
        "| Cell | Arm | Seed rates | Pooled rate | Gate |",
        "|---|---|---:|---:|---|",
    ]
    for row in payload["arms"]:
        seed_rates = ", ".join(
            f"{seed}: {100 * rate:.2f}%"
            for seed, rate in row["seed_truncation_rates"].items()
        )
        lines.append(
            f"| {row['cell']} | {row['arm']} | {seed_rates} | "
            f"{100 * row['pooled_truncation_rate']:.2f}% "
            f"({row['pooled_truncated_count']}/{row['pooled_sample_count']}) | "
            f"{'PASS' if row['passed'] else 'FAIL'} |"
        )
    lines.extend(
        [
            "",
            "Phase A pause arms remained stopped. Later Addendum-B stages are blocked unless",
            "the overall gate passes.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-markdown", type=Path, required=True)
    parser.add_argument("--all-generations", type=Path, required=True)
    parser.add_argument("--expected-rows-per-run", type=int, default=1200)
    parser.add_argument("--prune-run-generations", action="store_true")
    parser.add_argument("--cells", nargs="+", default=list(DEFAULT_CELLS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    args = parser.parse_args()

    summary_paths = sorted(args.result_root.glob("*/*/seed_*/summary.json"))
    summaries = [read_json(path) for path in summary_paths]
    payload = analyze_truncation_summaries(
        summaries,
        expected_cells=args.cells,
        expected_seeds=args.seeds,
    )
    generation_paths = [path.with_name("generations.jsonl") for path in summary_paths]
    payload["consolidation"] = consolidate_generation_files(
        generation_paths,
        args.all_generations,
        expected_rows_per_file=args.expected_rows_per_run,
        prune_inputs=args.prune_run_generations,
    )
    payload["summary_files"] = [str(path.resolve()) for path in summary_paths]
    write_json_atomic(args.output_json, payload)
    args.output_markdown.parent.mkdir(parents=True, exist_ok=True)
    args.output_markdown.write_text(render_markdown(payload), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)
    return 0 if payload["all_arms_below_2pct"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
