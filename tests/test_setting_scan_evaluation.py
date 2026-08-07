import sys
from decimal import Decimal

import src.evaluate_setting_scan as setting_eval
from src.evaluate_setting_scan import classify_math_grade


def test_classify_math_grade_preserves_four_way_outcomes():
    correct = classify_math_grade(
        {"is_correct": True, "parsed": True, "grade_status": "ok"}, truncated=False
    )
    wrong = classify_math_grade(
        {"is_correct": False, "parsed": True, "grade_status": "ok"}, truncated=False
    )
    unparseable = classify_math_grade(
        {"is_correct": False, "parsed": False, "grade_status": "ok"}, truncated=False
    )
    truncated = classify_math_grade(None, truncated=True)
    assert [correct, wrong, unparseable, truncated] == [
        "correct",
        "wrong",
        "unparseable",
        "truncated",
    ]


def test_cli_maps_input_flag_to_input_path(monkeypatch, tmp_path):
    captured = {}
    monkeypatch.setattr(setting_eval, "evaluate", lambda **kwargs: captured.update(kwargs))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate_setting_scan.py",
            "--model-path",
            str(tmp_path / "model"),
            "--input",
            str(tmp_path / "input.jsonl"),
            "--output-dir",
            str(tmp_path / "output"),
            "--cell",
            "test-cell",
            "--arm",
            "base",
            "--benchmark",
            "gsm8k",
            "--run-seed",
            "1",
        ],
    )
    assert setting_eval.main() == 0
    assert captured["input_path"] == tmp_path / "input.jsonl"
    assert "input" not in captured


def test_cli_accepts_pause_arm_and_budget(monkeypatch, tmp_path):
    captured = {}
    monkeypatch.setattr(setting_eval, "evaluate", lambda **kwargs: captured.update(kwargs))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate_setting_scan.py",
            "--model-path",
            str(tmp_path / "model"),
            "--input",
            str(tmp_path / "input.jsonl"),
            "--output-dir",
            str(tmp_path / "output"),
            "--cell",
            "test-cell",
            "--arm",
            "pause_uniform",
            "--training-pause-budget",
            "64",
            "--benchmark",
            "math",
            "--run-seed",
            "1",
        ],
    )
    assert setting_eval.main() == 0
    assert captured["arm"] == "pause_uniform"
    assert captured["training_pause_budget"] == 64


def test_json_safe_converts_decimal_without_hiding_other_values():
    assert setting_eval.json_safe(Decimal("1.25")) == "1.25"
    assert setting_eval.json_safe(7) == 7
