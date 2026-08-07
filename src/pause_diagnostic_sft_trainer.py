#!/usr/bin/env python3
"""Project-local verl SFT entrypoint with online pause/non-pause NLL metrics."""

from __future__ import annotations

import json
import os
from functools import partial
from pathlib import Path
from typing import Any

import hydra
import torch

from verl.trainer.sft_trainer import SFTTrainer
from verl.utils import tensordict_utils as tu
from verl.utils.dataset.dataset_utils import DatasetPadMode
from verl.utils.device import auto_set_device
from verl.utils.distributed import destroy_global_process_group, initialize_global_process_group
from verl.utils.torch_functional import masked_sum
from verl.utils.tracking import Tracking


def pause_diagnostic_sft_loss(
    config, model_output, data, dp_group=None, *, pause_token_id: int
):
    del config, dp_group
    pad_mode = tu.get_non_tensor_data(data=data, key="pad_mode", default=DatasetPadMode.NO_PADDING)
    if pad_mode != DatasetPadMode.NO_PADDING:
        raise AssertionError("pause diagnostic loss requires no_padding")
    loss_mask = data["loss_mask"]
    if loss_mask.dtype != torch.float32:
        raise TypeError(f"loss_mask must be torch.float32, got {loss_mask.dtype}")
    log_prob = model_output["log_probs"].values()
    shifted_mask = torch.roll(loss_mask.values(), shifts=-1, dims=0)
    shifted_targets = torch.roll(data["input_ids"].values(), shifts=-1, dims=0)
    supervised = shifted_mask.gt(0)
    pause_positions = supervised & shifted_targets.eq(pause_token_id)
    non_pause_positions = supervised & ~pause_positions
    if not pause_positions.any() or not non_pause_positions.any():
        raise ValueError("each diagnostic microbatch must contain pause and non-pause targets")

    dp_size = data["dp_size"]
    batch_num_tokens = data["batch_num_tokens"]
    loss = -masked_sum(log_prob, shifted_mask) / batch_num_tokens * dp_size
    nll = -log_prob.detach()
    metrics = {
        "pause_nll_sum": float(nll[pause_positions].sum().item()),
        "pause_target_count": int(pause_positions.sum().item()),
        "non_pause_nll_sum": float(nll[non_pause_positions].sum().item()),
        "non_pause_target_count": int(non_pause_positions.sum().item()),
    }
    return loss, metrics


def _numeric_sum(value: Any) -> float:
    if isinstance(value, (list, tuple)):
        return sum(_numeric_sum(item) for item in value)
    if isinstance(value, torch.Tensor):
        return float(value.detach().cpu().sum().item())
    return float(value)


class PauseCurveTracking:
    """Patch Tracking.log so raw sum/count metrics become one JSONL row per step."""

    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def consume(self, data: dict[str, Any], step: int) -> None:
        keys = (
            "pause_nll_sum",
            "pause_target_count",
            "non_pause_nll_sum",
            "non_pause_target_count",
        )
        if not all(key in data for key in keys):
            return
        values = {key: _numeric_sum(data.pop(key)) for key in keys}
        row = {
            "step": int(step),
            **values,
            "pause_nll": values["pause_nll_sum"] / values["pause_target_count"],
            "non_pause_nll": values["non_pause_nll_sum"] / values["non_pause_target_count"],
        }
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        data["train/pause_nll"] = row["pause_nll"]
        data["train/non_pause_nll"] = row["non_pause_nll"]


class PauseDiagnosticSFTTrainer(SFTTrainer):
    def _build_engine(self):
        super()._build_engine()
        tokenizer = self.model_config.tokenizer
        pause_id = tokenizer.convert_tokens_to_ids("<pause>")
        if tokenizer("<pause>", add_special_tokens=False)["input_ids"] != [pause_id]:
            raise ValueError("<pause> must be exactly one tokenizer token")
        self.loss_fn = partial(
            pause_diagnostic_sft_loss, config=None, pause_token_id=pause_id
        )
        self.training_client.set_loss_fn(loss_fn=self.loss_fn)


def run(config) -> None:
    curve_path = os.environ.get("PAUSE_CURVE_PATH")
    if not curve_path:
        raise ValueError("PAUSE_CURVE_PATH is required")
    curve = PauseCurveTracking(Path(curve_path))
    original_log = Tracking.log

    def diagnostic_log(self, data, step, backend=None):
        curve.consume(data, step)
        return original_log(self, data, step, backend=backend)

    Tracking.log = diagnostic_log
    initialize_global_process_group()
    try:
        trainer = PauseDiagnosticSFTTrainer(config=config)
        trainer.fit()
    finally:
        destroy_global_process_group()
        Tracking.log = original_log


@hydra.main(
    config_path="../verl/verl/trainer/config",
    config_name="sft_trainer_engine",
    version_base=None,
)
def main(config):
    auto_set_device(config)
    run(config)


if __name__ == "__main__":
    main()
