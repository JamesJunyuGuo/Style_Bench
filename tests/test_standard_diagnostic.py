from src.analyze_standard_diagnostic import decide


def test_decide_calls_artifact_when_any_setting_reaches_base() -> None:
    result = decide(
        base_accuracies=[0.7, 0.8],
        configurations=[
            {"tag": "a", "lr": 2e-5, "steps": 38, "accuracies": [0.6, 0.7]},
            {"tag": "b", "lr": 2e-6, "steps": 114, "accuracies": [0.8, 0.8]},
        ],
    )

    assert result["diagnosis"] == "hyperparameter_artifact"
    assert result["selected_configuration"]["tag"] == "b"


def test_decide_calls_real_when_every_setting_is_below_base() -> None:
    result = decide(
        base_accuracies=[0.8, 0.8],
        configurations=[
            {"tag": "a", "lr": 2e-5, "steps": 38, "accuracies": [0.7, 0.7]},
            {"tag": "b", "lr": 2e-6, "steps": 114, "accuracies": [0.79, 0.79]},
        ],
    )

    assert result["diagnosis"] == "real_degradation_across_reasonable_grid"
    assert result["release_rule"] == "change efficacy gate to pause_* > base"
