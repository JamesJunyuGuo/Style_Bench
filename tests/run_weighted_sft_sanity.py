#!/usr/bin/env python3
"""Run the three pre-training checks required by SPEC_01 section 2.3."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import pandas as pd
import torch
from omegaconf import OmegaConf
from tensordict import TensorDict
from transformers import AutoTokenizer

from src.data.weighted_sft_dataset import WeightedSFTDataset, apply_pause_gradient_correction
from src.local_models import resolve_local_hf_snapshot
from verl.utils import tensordict_utils as tu
from verl.utils.dataset.dataset_utils import DatasetPadMode
from verl.workers.utils.losses import sft_loss


def _loss(logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    token_log_probs = logits.log_softmax(dim=-1).gather(1, targets[:, None]).squeeze(1)
    nested_log_probs = torch.nested.as_nested_tensor([token_log_probs], layout=torch.jagged)
    nested_mask = torch.nested.as_nested_tensor([mask], layout=torch.jagged)
    data = TensorDict(
        {
            "loss_mask": nested_mask,
            "batch_num_tokens": mask.sum(),
            "dp_size": torch.tensor(1.0),
        },
        batch_size=[],
    )
    tu.assign_non_tensor(data, pad_mode=DatasetPadMode.NO_PADDING)
    loss, _ = sft_loss(config=None, model_output={"log_probs": nested_log_probs}, data=data)
    return loss


def _dataset_dtype_check(model_name: str) -> dict:
    tokenizer_path = resolve_local_hf_snapshot(model_name)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    messages = [
        {"role": "user", "content": "What is 2 + 3?"},
        {"role": "assistant", "content": "2 + 3 = 5."},
    ]
    config = OmegaConf.create(
        {
            "pad_mode": "no_padding",
            "max_length": 256,
            "truncation": "error",
            "messages_key": "messages",
            "apply_chat_template_kwargs": {},
        }
    )
    with tempfile.TemporaryDirectory(prefix="weighted_sft_sanity_") as temp_dir:
        path = Path(temp_dir) / "tiny.parquet"
        pd.DataFrame([{"messages": messages}]).to_parquet(path)
        dataset = WeightedSFTDataset(str(path), tokenizer, config)
        sample = dataset[0]
        supervised_indices = sample["loss_mask"].nonzero().flatten()
        reweighted_index = int(supervised_indices[len(supervised_indices) // 2].item())
        weights = torch.ones(sample["input_ids"].numel(), dtype=torch.float32)
        weights[reweighted_index] = 3.0
        weighted_path = Path(temp_dir) / "tiny_weighted.parquet"
        pd.DataFrame([{"messages": messages, "loss_weights": weights.tolist()}]).to_parquet(weighted_path)
        weighted_dataset = WeightedSFTDataset(str(weighted_path), tokenizer, config)
        weighted_sample = weighted_dataset[0]
    assert dataset.pad_mode == DatasetPadMode.NO_PADDING
    assert sample["loss_mask"].dtype == torch.float32
    assert weighted_sample["loss_mask"].dtype == torch.float32
    assert weighted_sample["loss_mask"][reweighted_index].item() == 3.0
    return {
        "pad_mode": str(dataset.pad_mode),
        "loss_mask_dtype": str(sample["loss_mask"].dtype),
        "sequence_tokens": int(sample["input_ids"].numel()),
        "supervised_tokens": int((sample["loss_mask"] > 0).sum().item()),
        "injected_weight_index": reweighted_index,
        "injected_weight_value": weighted_sample["loss_mask"][reweighted_index].item(),
        "tokenizer_model": model_name,
        "tokenizer_resolved": tokenizer_path,
    }


def run(model_name: str, pause_total_weight: float = 1.0, c_rationale: str | None = None) -> dict:
    if pause_total_weight <= 0:
        raise ValueError("pause_total_weight must be positive")
    torch.manual_seed(20260801)
    dataset_check = _dataset_dtype_check(model_name)

    logits = torch.randn(7, 11, dtype=torch.float64)
    targets = torch.tensor([1, 2, 3, 4, 5, 6, 7])
    integer_mask = torch.tensor([0, 1, 1, 1, 1, 1, 1], dtype=torch.int64)
    float_mask = integer_mask.to(torch.float32)

    integer_loss = _loss(logits, targets, integer_mask)
    float_loss = _loss(logits, targets, float_mask)
    uniform_abs_diff = abs(float_loss.item() - integer_loss.item())

    nonuniform_mask = float_mask.clone()
    nonuniform_mask[3] = 4.0
    nonuniform_loss = _loss(logits, targets, nonuniform_mask)
    nonuniform_abs_diff = abs(nonuniform_loss.item() - float_loss.item())

    n_real = 64
    n_pause_sites = 4
    pause_token_id = 99
    vocab_size = 13
    real_logits = torch.randn(n_real, vocab_size, dtype=torch.float64)
    real_targets = torch.arange(n_real) % vocab_size

    standard_logits = torch.cat([real_logits, torch.zeros(1, vocab_size, dtype=torch.float64)]).requires_grad_()
    standard_targets = torch.cat([real_targets, torch.zeros(1, dtype=torch.long)])
    standard_mask = torch.cat([torch.zeros(1), torch.ones(n_real)]).to(torch.float32)
    standard_loss = _loss(standard_logits, standard_targets, standard_mask)
    standard_loss.backward()
    standard_real_grad = standard_logits.grad[:n_real].norm(dim=-1).mean().item()

    analytic_dilution = n_real / (n_real + pause_total_weight)
    pause_results = {}
    measured_dilutions = []
    for k in (2, 4, 8):
        n_pause = n_pause_sites * k
        pause_logits = torch.randn(n_pause, vocab_size, dtype=torch.float64)
        pause_targets = torch.full((n_pause,), 1, dtype=torch.long)
        pause_input_ids = torch.tensor(
            [0] + [10] * n_real + [pause_token_id] * n_pause,
            dtype=torch.long,
        )
        uncorrected_pause_mask = torch.cat([torch.zeros(1), torch.ones(n_real + n_pause)]).to(torch.float32)
        corrected_mask = apply_pause_gradient_correction(
            uncorrected_pause_mask,
            pause_input_ids,
            pause_token_id=pause_token_id,
            pause_total_weight=pause_total_weight,
        )
        mixed_logits = torch.cat(
            [real_logits, pause_logits, torch.zeros(1, vocab_size, dtype=torch.float64)]
        ).requires_grad_()
        mixed_targets = torch.cat([real_targets, pause_targets, torch.zeros(1, dtype=torch.long)])
        mixed_loss = _loss(mixed_logits, mixed_targets, corrected_mask)
        mixed_loss.backward()
        mixed_real_grad = mixed_logits.grad[:n_real].norm(dim=-1).mean().item()
        measured_dilution = mixed_real_grad / standard_real_grad
        analytic_relative_error = abs(measured_dilution - analytic_dilution) / analytic_dilution
        measured_dilutions.append(measured_dilution)
        pause_results[str(k)] = {
            "n_pause": n_pause,
            "pause_token_weight": float(corrected_mask[-1].item()),
            "pause_total_weight": float(corrected_mask[-n_pause:].sum().item()),
            "mask_sum": float(corrected_mask.sum().item()),
            "mean_real_grad_norm": mixed_real_grad,
            "measured_dilution_factor": measured_dilution,
            "analytic_dilution_factor": analytic_dilution,
            "analytic_relative_error": analytic_relative_error,
            "analytic_match_pass": analytic_relative_error < 0.01,
        }
    cross_k_relative_spread = (max(measured_dilutions) - min(measured_dilutions)) / analytic_dilution

    results = {
        "dataset_runtime_assertions": dataset_check,
        "sanity_1_uniform_float_vs_integer": {
            "integer_loss": integer_loss.item(),
            "float_loss": float_loss.item(),
            "absolute_diff": uniform_abs_diff,
            "pass": uniform_abs_diff <= 1e-12,
        },
        "sanity_2_nonuniform_changes_loss": {
            "uniform_loss": float_loss.item(),
            "nonuniform_loss": nonuniform_loss.item(),
            "absolute_diff": nonuniform_abs_diff,
            "pass": nonuniform_abs_diff > 1e-8,
        },
        "sanity_3_pause_real_token_gradient": {
            "n_real": n_real,
            "n_pause_sites": n_pause_sites,
            "pause_total_weight_C": pause_total_weight,
            "C_rationale": c_rationale
            or "One real-token-equivalent of total pause loss mass per sequence",
            "cross_k_relative_tolerance": 0.01,
            "analytic_relative_tolerance": 0.01,
            "standard_mean_real_grad_norm": standard_real_grad,
            "analytic_dilution_factor": analytic_dilution,
            "cross_k_relative_spread": cross_k_relative_spread,
            "by_k": pause_results,
            "pass": cross_k_relative_spread < 0.01
            and all(item["analytic_match_pass"] for item in pause_results.values()),
        },
    }
    results["all_pass"] = all(
        [
            results["sanity_1_uniform_float_vs_integer"]["pass"],
            results["sanity_2_nonuniform_changes_loss"]["pass"],
            results["sanity_3_pause_real_token_gradient"]["pass"],
        ]
    )
    return results


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--pause-total-weight", type=float, default=1.0)
    parser.add_argument("--c-rationale")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    results = run(args.model, args.pause_total_weight, args.c_rationale)
    rendered = json.dumps(results, indent=2, sort_keys=True)
    print(rendered)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    return 0 if results["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
