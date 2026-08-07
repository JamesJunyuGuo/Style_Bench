from src.analyze_math500_power import decide_power_result


def _cell(*, eligible: bool, low: float) -> dict:
    return {
        "eligible": eligible,
        "standard_minus_base": {
            "point_difference": 0.03,
            "ci95_low": low,
            "ci95_high": 0.05,
        },
        "criteria": {
            "2_base_accuracy_25_to_60pct": {
                "passed": False,
                "advisory": True,
                "binding": False,
            },
            "5_standard_minus_base_ci_strictly_positive": {
                "passed": low > 0,
                "binding": True,
            },
        },
    }


def test_power_decision_selects_math_when_revised_cell_is_eligible():
    result = decide_power_result(
        _cell(eligible=True, low=0.01),
        previous_interval={"ci95_low": 0.0, "ci95_high": 0.04},
    )
    assert result["criterion_5_changed"] is False
    assert result["new_ci_width"] == 0.04
    assert result["previous_ci_width"] == 0.04
    assert result["selection_priority_decision"] == "select_1p5b_math"


def test_power_decision_falls_back_to_gsm_when_math_is_ineligible():
    result = decide_power_result(
        _cell(eligible=False, low=-0.01),
        previous_interval={"ci95_low": 0.0, "ci95_high": 0.06},
    )
    assert result["criterion_5_passed"] is False
    assert result["selection_priority_decision"] == "consider_1p5b_gsm8k"
