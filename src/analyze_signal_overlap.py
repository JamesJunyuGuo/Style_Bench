"""Measure per-trace overlap among Stage 1b step-selection sets.

The actual experiment arms are used: ``uniform`` selects every step, while
``random`` and the three score-based signals select
``max(1, ceil(0.25 * n_steps))`` steps.  The random control is deterministic
per problem and independent of input row order.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import statistics
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


SIGNALS = ("uniform", "random", "nll", "excess_nll", "depth_sat")
SCORED_FIELDS = {
    "nll": "selected_step_indices_nll",
    "excess_nll": "selected_step_indices_excess",
    "depth_sat": "selected_step_indices_depth",
}
DEFAULT_SEED = 20260802


def selected_count(n_steps: int) -> int:
    if n_steps <= 0:
        raise ValueError(f"n_steps must be positive, got {n_steps}")
    return max(1, math.ceil(0.25 * n_steps))


def stable_random_selection(
    problem_id: str, *, n_steps: int, count: int, seed: int
) -> frozenset[int]:
    """Select a stable pseudorandom subset using SHA-256 ranks."""
    if not 0 < count <= n_steps:
        raise ValueError(f"invalid selection count {count} for {n_steps} steps")
    ranked = sorted(
        range(n_steps),
        key=lambda index: hashlib.sha256(
            f"{seed}:{problem_id}:{index}".encode("utf-8")
        ).digest(),
    )
    return frozenset(ranked[:count])


def _validated_indices(
    row: dict[str, Any], field: str, *, n_steps: int, expected_count: int
) -> frozenset[int]:
    raw = row.get(field)
    if not isinstance(raw, list) or any(type(index) is not int for index in raw):
        raise ValueError(f"{row.get('problem_id')}: {field} must be a list of integers")
    indices = frozenset(raw)
    if len(indices) != len(raw):
        raise ValueError(f"{row.get('problem_id')}: {field} contains duplicates")
    if len(indices) != expected_count:
        raise ValueError(
            f"{row.get('problem_id')}: {field} has {len(indices)} entries; "
            f"expected {expected_count}"
        )
    if any(index < 0 or index >= n_steps for index in indices):
        raise ValueError(f"{row.get('problem_id')}: {field} contains an invalid index")
    return indices


def build_selection_sets(row: dict[str, Any], *, seed: int) -> dict[str, frozenset[int]]:
    problem_id = row.get("problem_id")
    if not isinstance(problem_id, str) or not problem_id:
        raise ValueError("every row must have a non-empty string problem_id")
    if row.get("status") not in (None, "ok"):
        raise ValueError(f"{problem_id}: expected status=ok, got {row.get('status')!r}")
    n_steps = row.get("n_steps")
    if type(n_steps) is not int or n_steps <= 0:
        raise ValueError(f"{problem_id}: n_steps must be a positive integer")
    count = selected_count(n_steps)
    selections = {
        "uniform": frozenset(range(n_steps)),
        "random": stable_random_selection(
            problem_id, n_steps=n_steps, count=count, seed=seed
        ),
    }
    selections.update(
        {
            signal: _validated_indices(
                row, field, n_steps=n_steps, expected_count=count
            )
            for signal, field in SCORED_FIELDS.items()
        }
    )
    return selections


def pair_metrics(
    left: frozenset[int], right: frozenset[int]
) -> dict[str, float | bool]:
    intersection = len(left & right)
    union = len(left | right)
    smaller = min(len(left), len(right))
    if union == 0 or smaller == 0:
        raise ValueError("selection sets must be non-empty")
    return {
        "jaccard": intersection / union,
        "overlap_coefficient": intersection / smaller,
        "exact_match": left == right,
    }


def _linear_quantile(sorted_values: list[float], probability: float) -> float:
    if not sorted_values:
        raise ValueError("cannot compute a quantile of no values")
    position = (len(sorted_values) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[lower]
    fraction = position - lower
    return sorted_values[lower] * (1.0 - fraction) + sorted_values[upper] * fraction


def summarize(values: Iterable[float]) -> dict[str, Any]:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("cannot summarize no values")
    exact_counts = Counter(f"{value:.12f}" for value in ordered)
    return {
        "count": len(ordered),
        "mean": statistics.fmean(ordered),
        "median": statistics.median(ordered),
        "min": ordered[0],
        "max": ordered[-1],
        "quantiles": {
            f"p{int(probability * 100):02d}": _linear_quantile(ordered, probability)
            for probability in (0.10, 0.25, 0.50, 0.75, 0.90)
        },
        "histogram": {
            "exact_0": sum(value == 0.0 for value in ordered),
            "0_to_0.25": sum(0.0 < value <= 0.25 for value in ordered),
            "0.25_to_0.50": sum(0.25 < value <= 0.50 for value in ordered),
            "0.50_to_0.75": sum(0.50 < value <= 0.75 for value in ordered),
            "0.75_to_1": sum(0.75 < value < 1.0 for value in ordered),
            "exact_1": sum(value == 1.0 for value in ordered),
        },
        "exact_value_counts": dict(sorted(exact_counts.items())),
    }


def analyze(rows: Iterable[dict[str, Any]], *, seed: int) -> dict[str, Any]:
    pairs = list(itertools.combinations(SIGNALS, 2))
    accumulators: dict[tuple[str, str], dict[str, list[float] | int]] = {
        pair: {"jaccard": [], "overlap_coefficient": [], "exact_match_count": 0}
        for pair in pairs
    }
    seen_ids: set[str] = set()
    n_rows = 0
    n_steps_values: list[int] = []
    selected_count_values: list[int] = []

    for row in rows:
        problem_id = row.get("problem_id")
        if problem_id in seen_ids:
            raise ValueError(f"duplicate problem_id: {problem_id}")
        seen_ids.add(problem_id)
        selections = build_selection_sets(row, seed=seed)
        n_rows += 1
        n_steps_values.append(row["n_steps"])
        selected_count_values.append(selected_count(row["n_steps"]))
        for pair in pairs:
            metrics = pair_metrics(selections[pair[0]], selections[pair[1]])
            accumulator = accumulators[pair]
            accumulator["jaccard"].append(metrics["jaccard"])
            accumulator["overlap_coefficient"].append(metrics["overlap_coefficient"])
            accumulator["exact_match_count"] += int(metrics["exact_match"])

    if n_rows == 0:
        raise ValueError("input has no rows")

    pairwise: dict[str, Any] = {}
    for left, right in pairs:
        accumulator = accumulators[(left, right)]
        key = f"{left}__{right}"
        pairwise[key] = {
            "left": left,
            "right": right,
            "jaccard": summarize(accumulator["jaccard"]),
            "overlap_coefficient": summarize(accumulator["overlap_coefficient"]),
            "exact_match_count": accumulator["exact_match_count"],
            "exact_match_fraction": accumulator["exact_match_count"] / n_rows,
        }

    def matrix(metric: str) -> dict[str, dict[str, float]]:
        result = {signal: {other: 1.0 for other in SIGNALS} for signal in SIGNALS}
        for entry in pairwise.values():
            value = entry[metric]["mean"]
            result[entry["left"]][entry["right"]] = value
            result[entry["right"]][entry["left"]] = value
        return result

    exact_matrix = {signal: {other: 1.0 for other in SIGNALS} for signal in SIGNALS}
    for entry in pairwise.values():
        value = entry["exact_match_fraction"]
        exact_matrix[entry["left"]][entry["right"]] = value
        exact_matrix[entry["right"]][entry["left"]] = value

    return {
        "schema_version": 1,
        "n_trajectories": n_rows,
        "signals": list(SIGNALS),
        "random_seed": seed,
        "random_selection_method": "lowest SHA-256 ranks of seed:problem_id:step_index",
        "selection_definition": {
            "uniform": "all steps (the actual pause_uniform arm)",
            "other_signals": "max(1, ceil(0.25 * n_steps))",
        },
        "metric_definition": {
            "jaccard": "|A intersection B| / |A union B|",
            "overlap_coefficient": "|A intersection B| / min(|A|, |B|)",
            "exact_match_fraction": "fraction of trajectories where A == B",
        },
        "n_steps": summarize(float(value) for value in n_steps_values),
        "selected_count": summarize(float(value) for value in selected_count_values),
        "mean_jaccard_matrix": matrix("jaccard"),
        "mean_overlap_coefficient_matrix": matrix("overlap_coefficient"),
        "exact_match_fraction_matrix": exact_matrix,
        "pairwise": pairwise,
    }


def load_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from error
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            yield row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/stage1b_signals_qwen25_3b/signals_qwen25_3b.jsonl"),
    )
    parser.add_argument(
        "--output", type=Path, default=Path("results/signal_selection_overlap.json")
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    result = analyze(load_jsonl(args.input), seed=args.seed)
    result["input"] = str(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "n_trajectories": result["n_trajectories"],
                "random_seed": result["random_seed"],
            }
        )
    )


if __name__ == "__main__":
    main()
