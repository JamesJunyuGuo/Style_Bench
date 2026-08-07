from src.select_phase_a_family_lrs import select_lr


def test_select_lr_prefers_dev_accuracy():
    rows = [
        {"lr": 1e-5, "pooled_accuracy": 0.51},
        {"lr": 2e-5, "pooled_accuracy": 0.53},
    ]
    assert select_lr(rows, anchor_lr=2e-5)["lr"] == 2e-5


def test_select_lr_exact_tie_retains_declared_anchor():
    rows = [
        {"lr": 1e-5, "pooled_accuracy": 0.52},
        {"lr": 2e-5, "pooled_accuracy": 0.52},
    ]
    assert select_lr(rows, anchor_lr=2e-5)["lr"] == 2e-5
