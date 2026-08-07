import json

import torch
from tensordict import TensorDict

from src.pause_diagnostic_sft_trainer import PauseCurveTracking, _numeric_sum
from src.pause_diagnostic_sft_trainer import pause_diagnostic_sft_loss
from verl.utils import tensordict_utils as tu
from verl.utils.dataset.dataset_utils import DatasetPadMode
from verl.workers.utils.losses import sft_loss


def test_numeric_sum_flattens_gathered_microbatch_values():
    assert _numeric_sum([[[1.0, 2.0]], [3.0]]) == 6.0


def test_curve_tracking_writes_weighted_position_nll(tmp_path):
    path = tmp_path / "curve.jsonl"
    data = {
        "pause_nll_sum": [[8.0, 4.0]],
        "pause_target_count": [[2, 1]],
        "non_pause_nll_sum": [[10.0]],
        "non_pause_target_count": [[5]],
    }
    PauseCurveTracking(path).consume(data, 7)
    row = json.loads(path.read_text())
    assert row["step"] == 7
    assert row["pause_nll"] == 4.0
    assert row["non_pause_nll"] == 2.0
    assert data["train/pause_nll"] == 4.0


def test_diagnostic_loss_preserves_original_objective_and_splits_targets():
    log_probs = torch.nested.as_nested_tensor(
        [torch.tensor([-9.0, -1.0, -2.0, -3.0])], layout=torch.jagged
    )
    loss_mask = torch.nested.as_nested_tensor(
        [torch.tensor([0.0, 1.0, 1.0, 1.0], dtype=torch.float32)], layout=torch.jagged
    )
    input_ids = torch.nested.as_nested_tensor(
        [torch.tensor([10, 3, 20, 21])], layout=torch.jagged
    )
    data = TensorDict(
        {
            "loss_mask": loss_mask,
            "input_ids": input_ids,
            "batch_num_tokens": torch.tensor(3.0),
            "dp_size": torch.tensor(1.0),
        },
        batch_size=[],
    )
    tu.assign_non_tensor(data, pad_mode=DatasetPadMode.NO_PADDING)
    baseline, _ = sft_loss(None, {"log_probs": log_probs}, data)
    diagnostic, metrics = pause_diagnostic_sft_loss(
        None, {"log_probs": log_probs}, data, pause_token_id=3
    )
    assert diagnostic == baseline
    assert metrics["pause_target_count"] == 1
    assert metrics["pause_nll_sum"] == 9.0
    assert metrics["non_pause_target_count"] == 2
