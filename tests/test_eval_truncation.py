import json
from pathlib import Path

import pytest

from src.analyze_eval_truncation import (
    analyze_truncation_summaries,
    consolidate_generation_files,
)


CELLS = ("cell_a", "cell_b")
ARMS = ("base", "standard")
SEEDS = (20260802, 20260803)


def _summaries(*, max_new_tokens: int = 2048, truncated: int = 1):
    return [
        {
            "cell": cell,
            "arm": arm,
            "run_seed": seed,
            "max_new_tokens": max_new_tokens,
            "sample_count": 100,
            "outcome_counts": {"correct": 100 - truncated, "truncated": truncated},
        }
        for cell in CELLS
        for arm in ARMS
        for seed in SEEDS
    ]


def test_rejects_mixed_shared_max_new_tokens():
    summaries = _summaries()
    summaries[-1]["max_new_tokens"] = 4096
    with pytest.raises(ValueError, match="one shared max_new_tokens"):
        analyze_truncation_summaries(
            summaries,
            expected_cells=CELLS,
            expected_seeds=SEEDS,
        )


def test_exactly_two_percent_fails_strict_gate():
    payload = analyze_truncation_summaries(
        _summaries(truncated=2),
        expected_cells=CELLS,
        expected_seeds=SEEDS,
    )
    assert payload["all_arms_below_2pct"] is False
    assert all(arm["pooled_truncation_rate"] == 0.02 for arm in payload["arms"])
    assert all(arm["passed"] is False for arm in payload["arms"])


def test_all_pooled_arms_below_two_percent_pass_and_keep_seed_rates():
    payload = analyze_truncation_summaries(
        _summaries(truncated=1),
        expected_cells=CELLS,
        expected_seeds=SEEDS,
    )
    assert payload["shared_max_new_tokens"] == 2048
    assert payload["all_arms_below_2pct"] is True
    assert len(payload["arms"]) == 4
    assert all(arm["seed_truncation_rates"] == {"20260802": 0.01, "20260803": 0.01} for arm in payload["arms"])


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def test_consolidation_validates_keys_and_prunes_run_files(tmp_path: Path):
    inputs = []
    for seed in SEEDS:
        path = tmp_path / f"seed_{seed}" / "generations.jsonl"
        _write_jsonl(
            path,
            [
                {
                    "cell": "cell_a",
                    "arm": "base",
                    "run_seed": seed,
                    "problem_id": f"p{problem}",
                    "sample_index": sample,
                }
                for problem in range(2)
                for sample in range(3)
            ],
        )
        inputs.append(path)
    output = tmp_path / "all_generations.jsonl"
    result = consolidate_generation_files(
        inputs,
        output,
        expected_rows_per_file=6,
        prune_inputs=True,
    )
    assert result["row_count"] == 12
    assert result["input_file_count"] == 2
    assert output.read_text().count("\n") == 12
    assert not any(path.exists() for path in inputs)


def test_consolidation_rejects_duplicate_generation_keys(tmp_path: Path):
    first = tmp_path / "a.jsonl"
    second = tmp_path / "b.jsonl"
    row = {
        "cell": "cell_a",
        "arm": "base",
        "run_seed": 20260802,
        "problem_id": "p0",
        "sample_index": 0,
    }
    _write_jsonl(first, [row])
    _write_jsonl(second, [row])
    with pytest.raises(ValueError, match="duplicate generation key"):
        consolidate_generation_files([first, second], tmp_path / "out.jsonl")
