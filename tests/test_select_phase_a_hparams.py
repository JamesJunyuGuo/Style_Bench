from src.select_phase_a_hparams import select_best


def test_select_best_uses_mean_and_prefers_smaller_value_on_tie() -> None:
    summaries = [
        {"value": 2, "seed": 1, "accuracy": 0.6},
        {"value": 2, "seed": 2, "accuracy": 0.8},
        {"value": 4, "seed": 1, "accuracy": 0.7},
        {"value": 4, "seed": 2, "accuracy": 0.7},
        {"value": 8, "seed": 1, "accuracy": 0.6},
        {"value": 8, "seed": 2, "accuracy": 0.6},
    ]

    result = select_best(summaries, expected_values=(2, 4, 8), expected_seeds=(1, 2))

    assert result["selected_value"] == 2
    assert result["selection_rule"] == "highest mean dev accuracy; smaller value breaks exact ties"
