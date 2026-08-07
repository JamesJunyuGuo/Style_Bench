import json
from pathlib import Path

from src.analyze_setting_scan import qualify_cell, summarize_arm


def _write(path: Path, outcomes: dict[str, list[str]]) -> None:
    with path.open("w") as handle:
        for problem_id, values in outcomes.items():
            for sample_index, outcome in enumerate(values):
                handle.write(
                    json.dumps(
                        {
                            "problem_id": problem_id,
                            "sample_index": sample_index,
                            "outcome": outcome,
                        }
                    )
                    + "\n"
                )


def test_summarize_arm_uses_all_samples_for_ceiling(tmp_path: Path):
    path = tmp_path / "rows.jsonl"
    _write(
        path,
        {
            "a": ["correct", "correct", "correct"],
            "b": ["correct", "wrong", "unparseable"],
        },
    )
    result = summarize_arm([path])
    assert result["accuracy"] == 4 / 6
    assert result["unparseable_rate"] == 1 / 6
    assert result["all_samples_correct_problem_count"] == 1
    assert result["all_samples_correct_problem_fraction"] == 0.5


def test_qualification_reports_every_criterion(tmp_path: Path):
    base = tmp_path / "base.jsonl"
    standard = tmp_path / "standard.jsonl"
    _write(base, {str(i): ["correct", "wrong"] for i in range(20)})
    _write(standard, {str(i): ["correct", "correct"] for i in range(20)})
    cell = qualify_cell(
        name="synthetic",
        benchmark="test",
        teacher_retention=0.9,
        teacher_first_attempt_accuracy=0.8,
        base_paths=[base],
        standard_paths=[standard],
    )
    assert len(cell["criteria"]) == 6
    assert all(item["passed"] for item in cell["criteria"].values())
    assert cell["eligible"] is True


def test_c2_is_reported_but_does_not_veto_revised_eligibility(tmp_path: Path):
    base = tmp_path / "base.jsonl"
    standard = tmp_path / "standard.jsonl"
    _write(base, {str(i): ["correct"] * 7 + ["wrong"] * 3 for i in range(20)})
    _write(standard, {str(i): ["correct"] * 9 + ["wrong"] for i in range(20)})
    cell = qualify_cell(
        name="revised",
        benchmark="test",
        teacher_retention=0.99,
        teacher_first_attempt_accuracy=0.99,
        base_paths=[base],
        standard_paths=[standard],
        c2_advisory=True,
    )
    criterion = cell["criteria"]["2_base_accuracy_25_to_60pct"]
    assert criterion["passed"] is False
    assert criterion["advisory"] is True
    assert criterion["binding"] is False
    assert cell["binding_criteria"] == [1, 3, 4, 5, 6]
    assert cell["eligible"] is True
