from src.analyze_base_headroom import summarize_correct_counts


def test_summarize_correct_counts_groups_stable_and_stochastic_errors() -> None:
    counts = {"a": 0, "b": 2, "c": 3, "d": 5, "e": 6}

    result = summarize_correct_counts(counts, samples_per_problem=6)

    assert result["exact_correct_count_distribution"] == {
        "0": 1,
        "1": 0,
        "2": 1,
        "3": 1,
        "4": 0,
        "5": 1,
        "6": 1,
    }
    assert result["stable_hard_0_of_6"] == 1
    assert result["ceiling_6_of_6"] == 1
    assert result["stochastic_1_to_5_of_6"] == 3
