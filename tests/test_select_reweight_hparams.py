from src.select_reweight_lambda import select as select_lambda
from src.select_reweight_lr import select as select_lr


def test_reweight_lr_tie_retains_anchor():
    rows = [{"lr": 2e-6, "pooled_accuracy": 0.5}, {"lr": 4e-6, "pooled_accuracy": 0.5}]
    assert select_lr(rows)["lr"] == 2e-6


def test_reweight_lambda_tie_prefers_smaller_value():
    rows = [{"lambda": 2, "pooled_accuracy": 0.5}, {"lambda": 4, "pooled_accuracy": 0.5}, {"lambda": 8, "pooled_accuracy": 0.4}]
    assert select_lambda(rows)["lambda"] == 2
