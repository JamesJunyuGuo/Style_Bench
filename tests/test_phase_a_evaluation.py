from decimal import Decimal

from src.analyze_phase_a_gate import paired_problem_bootstrap
from src.evaluate_phase_a_gsm8k import classify_gsm8k_output


def test_classify_gsm8k_output_covers_four_outcomes() -> None:
    correct = classify_gsm8k_output("Work\nFinal answer: 12", "12", truncated=False)
    wrong = classify_gsm8k_output("Final answer: 11", "12", truncated=False)
    unparseable = classify_gsm8k_output("I cannot answer.", "12", truncated=False)
    truncated = classify_gsm8k_output("Final answer: 12", "12", truncated=True)

    assert correct["outcome"] == "correct"
    assert correct["parsed_answer"] == Decimal("12")
    assert wrong["outcome"] == "wrong"
    assert unparseable["outcome"] == "unparseable"
    assert truncated["outcome"] == "truncated"


def test_paired_problem_bootstrap_detects_clear_positive_margin() -> None:
    base = {f"p{index}": 0.0 for index in range(20)}
    standard = {f"p{index}": 1.0 for index in range(20)}

    result = paired_problem_bootstrap(base, standard, seed=20260802, replicates=1000)

    assert result["point_difference"] == 1.0
    assert result["ci95_low"] == 1.0
    assert result["ci95_high"] == 1.0
    assert result["standard_significantly_better"] is True
