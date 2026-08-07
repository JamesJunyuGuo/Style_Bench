from __future__ import annotations

import json

import pytest

from src import pause_probe
from src.aggregate_pause_probe_multiseed import TRAINING_SEEDS, WEIGHTS, aggregate


def test_selects_smallest_reliable_weight_without_using_accuracy():
    function = getattr(pause_probe, "select_min_reliable_weight", None)
    if function is None:
        pytest.fail("select_min_reliable_weight is not implemented")
    summaries = [
        {"pause_token_weight": 0.2, "reliable_emission": True, "accuracy": 0.0},
        {"pause_token_weight": 0.01, "reliable_emission": False, "accuracy": 1.0},
        {"pause_token_weight": 0.05, "reliable_emission": True, "accuracy": 0.0},
    ]

    selected = function(summaries)

    assert selected["pause_token_weight"] == 0.05


def test_returns_none_when_no_weight_is_reliable():
    function = getattr(pause_probe, "select_min_reliable_weight", None)
    if function is None:
        pytest.fail("select_min_reliable_weight is not implemented")

    assert function([{"pause_token_weight": 1.0, "reliable_emission": False}]) is None


def test_multiseed_summary_reports_mean_range_and_requires_every_seed():
    summaries = [
        {
            "pause_token_weight": 0.01,
            "training_seed": 3,
            "sample_emission_rate": 0.95,
            "mean_pause_tokens_per_step": 6.0,
            "mean_to_training_k_ratio": 0.75,
            "cap_activated_samples": 0,
            "reliable_emission": True,
        },
        {
            "pause_token_weight": 0.01,
            "training_seed": 1,
            "sample_emission_rate": 1.0,
            "mean_pause_tokens_per_step": 8.0,
            "mean_to_training_k_ratio": 1.0,
            "cap_activated_samples": 0,
            "reliable_emission": False,
        },
    ]

    summary = pause_probe.summarize_weight_across_seeds(summaries)

    assert summary["training_seeds"] == [1, 3]
    assert summary["sample_emission_rate"] == {
        "mean": 0.975,
        "min": 0.95,
        "max": 1.0,
        "range": pytest.approx(0.05),
    }
    assert summary["mean_to_training_k_ratio"]["mean"] == pytest.approx(0.875)
    assert not summary["all_seeds_reliable"]


def test_selects_smallest_weight_reliable_for_every_seed():
    selected = pause_probe.select_min_robust_weight(
        [
            {"pause_token_weight": 0.01, "all_seeds_reliable": False},
            {"pause_token_weight": 0.2, "all_seeds_reliable": True},
            {"pause_token_weight": 0.05, "all_seeds_reliable": True},
        ]
    )

    assert selected["pause_token_weight"] == 0.05


def test_multiseed_aggregation_validates_compacts_and_prunes(tmp_path):
    results_dir = tmp_path / "results"
    manifest_path = tmp_path / "manifest.json"
    eval_ids = ["p1", "p2"]
    manifest_path.write_text(
        json.dumps(
            {
                "seed": 20260802,
                "training_k": 8,
                "p_max": 328,
                "eval_problem_ids": eval_ids,
            }
        ),
        encoding="utf-8",
    )
    for weight in WEIGHTS:
        tag = str(weight).replace(".", "p")
        for seed in TRAINING_SEEDS:
            run_dir = results_dir / "runs" / f"seed_{seed}" / f"wp_{tag}"
            run_dir.mkdir(parents=True)
            summary = {
                "pause_token_weight": weight,
                "training_seed": seed,
                "data_split_seed": 20260802,
                "generation_mode": "greedy",
                "sample_count": 2,
                "sample_emission_rate": 1.0,
                "mean_pause_tokens_per_step": 8.0,
                "mean_to_training_k_ratio": 1.0,
                "cap_activated_samples": 0,
                "reliable_emission": True,
            }
            (run_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
            with (run_dir / "generations.jsonl").open("w", encoding="utf-8") as handle:
                for problem_id in eval_ids:
                    handle.write(
                        json.dumps(
                            {
                                "problem_id": problem_id,
                                "pause_token_weight": weight,
                                "training_seed": seed,
                                "data_split_seed": 20260802,
                            }
                        )
                        + "\n"
                    )

    payload = aggregate(results_dir, manifest_path, prune_run_results=True)

    assert payload["selected"]["pause_token_weight"] == 0.01
    assert payload["generation_row_count"] == 30
    assert len((results_dir / "all_generations.jsonl").read_text().splitlines()) == 30
    assert (results_dir / "summary.json").is_file()
    assert not (results_dir / "runs").exists()
