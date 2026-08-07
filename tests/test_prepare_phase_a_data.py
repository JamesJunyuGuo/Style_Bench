import math

from src.prepare_phase_a_data import (
    insert_pause_at_selected_steps,
    split_train_dev,
    validate_signal_row,
)


def test_insert_pause_at_selected_steps_only_changes_requested_positions() -> None:
    trace = "first step\nsecond step\nthird step"
    spans = [[0, 10], [11, 22], [23, 33]]

    result = insert_pause_at_selected_steps(trace, spans, {0, 2}, k=2)

    assert result == "<pause><pause>first step\nsecond step\n<pause><pause>third step"


def test_split_train_dev_is_deterministic_disjoint_and_complete() -> None:
    rows = [{"problem_id": f"p{index}"} for index in range(10)]

    train_a, dev_a = split_train_dev(rows, dev_count=3, seed=20260802)
    train_b, dev_b = split_train_dev(rows, dev_count=3, seed=20260802)

    assert [row["problem_id"] for row in train_a] == [row["problem_id"] for row in train_b]
    assert [row["problem_id"] for row in dev_a] == [row["problem_id"] for row in dev_b]
    assert len(train_a) == 7
    assert len(dev_a) == 3
    assert {row["problem_id"] for row in train_a}.isdisjoint(
        {row["problem_id"] for row in dev_a}
    )


def test_validate_signal_row_requires_ceiling_top_quarter_count() -> None:
    row = {
        "problem_id": "p0",
        "status": "ok",
        "n_steps": 9,
        "selected_step_indices_nll": [0, 1, 2],
        "selected_step_indices_excess": [3, 4, 5],
        "selected_step_indices_depth": [6, 7, 8],
    }

    validate_signal_row(row)
    assert len(row["selected_step_indices_nll"]) == math.ceil(0.25 * 9)
