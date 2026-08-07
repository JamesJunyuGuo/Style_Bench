"""Project-local weighted dataset for verl's model-engine SFT trainer.

Each optional ``loss_weights`` row contains one non-negative multiplier per
token returned by ``MultiTurnSFTDataset``. Multipliers are applied only where
the base dataset already supervises a token. The resulting ``loss_mask`` is
always float32 and is valid only with verl's no-padding SFT loss path.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from verl.utils.dataset.dataset_utils import DatasetPadMode
from verl.utils.dataset.multiturn_sft_dataset import MultiTurnSFTDataset


def seeded_dataset_order(length: int, *, seed: int) -> list[int]:
    """Return a deterministic full permutation for a training-run seed."""

    if length < 0:
        raise ValueError(f"length must be non-negative, got {length}")
    return np.random.default_rng(int(seed)).permutation(length).tolist()


def apply_pause_gradient_correction(
    loss_mask: torch.Tensor,
    input_ids: torch.Tensor,
    *,
    pause_token_id: int,
    pause_total_weight: float,
) -> torch.Tensor:
    """Give all supervised pause tokens a fixed total loss-weight mass.

    For ``P`` pause tokens and fixed mass ``C``, each pause receives ``C / P``.
    Real supervised tokens retain unit weight, so their analytic dilution is
    ``N / (N + C)`` regardless of the number of pause tokens.
    """

    if loss_mask.shape != input_ids.shape:
        raise ValueError(f"loss_mask shape {loss_mask.shape} != input_ids shape {input_ids.shape}")
    if loss_mask.dtype != torch.float32:
        raise TypeError(f"loss_mask must be torch.float32, got {loss_mask.dtype}")
    if pause_total_weight <= 0:
        raise ValueError(f"pause_total_weight must be positive, got {pause_total_weight}")

    supervised = loss_mask > 0
    pause_positions = supervised & input_ids.eq(pause_token_id)
    real_positions = supervised & ~pause_positions
    n_real = int(real_positions.sum().item())
    n_pause = int(pause_positions.sum().item())

    if n_pause == 0:
        return loss_mask.clone()
    if n_real == 0:
        raise ValueError("pause correction requires at least one supervised real token")
    if not torch.allclose(loss_mask[real_positions], torch.ones(n_real, device=loss_mask.device)):
        raise ValueError("pause correction expects unit weights on supervised real tokens")

    corrected = loss_mask.clone()
    corrected[pause_positions] = pause_total_weight / n_pause
    return corrected


def apply_pause_token_weight(
    loss_mask: torch.Tensor,
    input_ids: torch.Tensor,
    *,
    pause_token_id: int,
    pause_token_weight: float,
) -> torch.Tensor:
    """Assign a direct probe weight to supervised pause positions only."""

    if loss_mask.shape != input_ids.shape:
        raise ValueError(f"loss_mask shape {loss_mask.shape} != input_ids shape {input_ids.shape}")
    if loss_mask.dtype != torch.float32:
        raise TypeError(f"loss_mask must be torch.float32, got {loss_mask.dtype}")
    if pause_token_weight <= 0:
        raise ValueError(f"pause_token_weight must be positive, got {pause_token_weight}")

    supervised_pause = loss_mask.gt(0) & input_ids.eq(pause_token_id)
    weighted = loss_mask.clone()
    weighted[supervised_pause] = pause_token_weight
    return weighted


def _as_1d_float_tensor(value: Any, *, field: str) -> torch.Tensor:
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise TypeError(f"{field} must be a one-dimensional sequence")
    weights = torch.as_tensor(value, dtype=torch.float32)
    if weights.ndim != 1:
        raise ValueError(f"{field} must be one-dimensional, got shape {tuple(weights.shape)}")
    if not torch.isfinite(weights).all():
        raise ValueError(f"{field} contains non-finite values")
    if (weights < 0).any():
        raise ValueError(f"{field} contains negative values")
    return weights


class WeightedSFTDataset(MultiTurnSFTDataset):
    """Multi-turn SFT dataset that emits a numeric per-token loss mask."""

    def __init__(self, parquet_files, tokenizer, config, processor=None, max_samples=-1):
        pad_mode = config.get("pad_mode", None) if config is not None else None
        if pad_mode != DatasetPadMode.NO_PADDING:
            raise AssertionError(
                f"WeightedSFTDataset requires pad_mode == no_padding, got {pad_mode!r}"
            )

        self.loss_weights_key = config.get("loss_weights_key", "loss_weights")
        self.apply_pause_correction = bool(config.get("apply_pause_gradient_correction", False))
        self.pause_token = config.get("pause_token", "<pause>")
        self.pause_total_weight = config.get("pause_total_weight", None)
        self.pause_token_weight = config.get("pause_token_weight", None)
        self.dataset_order_seed = config.get("dataset_order_seed", None)

        if self.apply_pause_correction and self.pause_token_weight is not None:
            raise ValueError("pause_token_weight and pause gradient correction are mutually exclusive")

        super().__init__(
            parquet_files=parquet_files,
            tokenizer=tokenizer,
            config=config,
            processor=processor,
            max_samples=max_samples,
        )
        assert self.pad_mode == DatasetPadMode.NO_PADDING

        if self.dataset_order_seed is not None:
            order = seeded_dataset_order(len(self.dataframe), seed=int(self.dataset_order_seed))
            self.dataframe = self.dataframe.iloc[order].reset_index(drop=True)
            self.messages = [self.messages[index] for index in order]
            if self.tools is not None:
                self.tools = [self.tools[index] for index in order]
            if self.enable_thinking is not None:
                self.enable_thinking = [self.enable_thinking[index] for index in order]

        if self.apply_pause_correction or self.pause_token_weight is not None:
            if self.pause_total_weight is None:
                if self.apply_pause_correction:
                    raise ValueError("pause_total_weight is required when pause correction is enabled")
            vocabulary = self.tokenizer.get_vocab()
            if self.pause_token not in vocabulary:
                raise ValueError(f"pause token {self.pause_token!r} is not in the tokenizer vocabulary")
            self.pause_token_id = vocabulary[self.pause_token]

    def __getitem__(self, item):
        sample = super().__getitem__(item)
        loss_mask = sample["loss_mask"].to(dtype=torch.float32)

        if self.loss_weights_key in self.dataframe.columns:
            raw_weights = self.dataframe.iloc[item][self.loss_weights_key]
            if raw_weights is not None:
                weights = _as_1d_float_tensor(raw_weights, field=self.loss_weights_key)
                if weights.numel() != loss_mask.numel():
                    raise ValueError(
                        f"{self.loss_weights_key} has {weights.numel()} entries but tokenized sample "
                        f"has {loss_mask.numel()} tokens"
                    )
                loss_mask = loss_mask * weights

        if self.pause_token_weight is not None:
            loss_mask = apply_pause_token_weight(
                loss_mask,
                sample["input_ids"],
                pause_token_id=self.pause_token_id,
                pause_token_weight=float(self.pause_token_weight),
            )
        elif self.apply_pause_correction:
            loss_mask = apply_pause_gradient_correction(
                loss_mask,
                sample["input_ids"],
                pause_token_id=self.pause_token_id,
                pause_total_weight=float(self.pause_total_weight),
            )

        sample["loss_mask"] = loss_mask
        assert self.pad_mode == DatasetPadMode.NO_PADDING
        assert sample["loss_mask"].dtype == torch.float32
        return sample
