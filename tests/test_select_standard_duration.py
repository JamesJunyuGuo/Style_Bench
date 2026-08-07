from src.select_standard_duration_1p5b_math import select


def test_duration_selection_prefers_accuracy():
    rows = [
        {"optimizer_steps": 114, "pooled_accuracy": 0.50},
        {"optimizer_steps": 228, "pooled_accuracy": 0.52},
        {"optimizer_steps": 342, "pooled_accuracy": 0.51},
    ]
    assert select(rows)["optimizer_steps"] == 228


def test_duration_selection_breaks_tie_toward_fewer_steps():
    rows = [
        {"optimizer_steps": 114, "pooled_accuracy": 0.52},
        {"optimizer_steps": 228, "pooled_accuracy": 0.52},
        {"optimizer_steps": 342, "pooled_accuracy": 0.51},
    ]
    assert select(rows)["optimizer_steps"] == 114
