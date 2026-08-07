from src.analyze_signal_overlap import (
    build_selection_sets,
    pair_metrics,
    stable_random_selection,
    summarize,
)


def test_stable_random_selection_is_deterministic_and_matched_count() -> None:
    first = stable_random_selection("trace-a", n_steps=10, count=3, seed=20260802)
    second = stable_random_selection("trace-a", n_steps=10, count=3, seed=20260802)

    assert first == second
    assert len(first) == 3
    assert all(0 <= index < 10 for index in first)


def test_build_selection_sets_uses_actual_uniform_arm_and_top_quarter() -> None:
    row = {
        "problem_id": "trace-a",
        "n_steps": 8,
        "selected_step_indices_nll": [0, 7],
        "selected_step_indices_excess": [3, 5],
        "selected_step_indices_depth": [0, 2],
    }

    selections = build_selection_sets(row, seed=20260802)

    assert selections["uniform"] == frozenset(range(8))
    assert len(selections["random"]) == 2
    assert selections["nll"] == frozenset({0, 7})
    assert selections["excess_nll"] == frozenset({3, 5})
    assert selections["depth_sat"] == frozenset({0, 2})


def test_pair_metrics_reports_jaccard_smaller_overlap_and_exact_match() -> None:
    metrics = pair_metrics(frozenset({0, 1}), frozenset({1, 2}))

    assert metrics == {
        "jaccard": 1 / 3,
        "overlap_coefficient": 1 / 2,
        "exact_match": False,
    }


def test_summarize_includes_quantiles_histogram_and_exact_distribution() -> None:
    summary = summarize([0.0, 0.5, 0.5, 1.0])

    assert summary["mean"] == 0.5
    assert summary["median"] == 0.5
    assert summary["quantiles"]["p25"] == 0.375
    assert summary["histogram"]["exact_0"] == 1
    assert summary["histogram"]["exact_1"] == 1
    assert summary["exact_value_counts"]["0.500000000000"] == 2
