from src.build_setting_revision_report import render_decision, select_predeclared_setting


def test_powered_math_has_first_priority():
    assert (
        select_predeclared_setting(
            powered_math_eligible=True,
            fallback_gsm_eligible=True,
        )
        == "qwen25_1p5b_math500"
    )


def test_gsm_is_considered_only_when_powered_math_fails():
    assert (
        select_predeclared_setting(
            powered_math_eligible=False,
            fallback_gsm_eligible=True,
        )
        == "qwen25_1p5b_gsm8k"
    )
    assert (
        select_predeclared_setting(
            powered_math_eligible=False,
            fallback_gsm_eligible=False,
        )
        is None
    )


def test_decision_text_discloses_c2_correction_and_priority():
    text = render_decision("qwen25_1p5b_math500")
    assert "C2 is advisory" in text
    assert "borderline 1.5B/GSM8K" in text
    assert "1.5B/MATH" in text
    assert "0.5B" in text
