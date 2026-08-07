#!/usr/bin/env python3
"""Validate frozen Phase A parquet artifacts before any training submission."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any

import pandas as pd
from omegaconf import OmegaConf
from transformers import AutoTokenizer

from src.data.weighted_sft_dataset import WeightedSFTDataset


def _messages(value: Any) -> list[dict[str, str]]:
    if hasattr(value, "tolist"):
        value = value.tolist()
    return [dict(message) for message in value]


def validate(data_dir: Path, model_path: Path, output: Path) -> dict[str, Any]:
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    parquet_paths = sorted(data_dir.glob("train_*.parquet"))
    if len(parquet_paths) != 7:
        raise ValueError(f"expected 7 core parquet files before shared-k selection, got {len(parquet_paths)}")
    standard = pd.read_parquet(data_dir / "train_standard.parquet")
    canonical_ids = standard["problem_id"].tolist()
    if len(canonical_ids) != manifest["train_count"] or len(set(canonical_ids)) != len(canonical_ids):
        raise ValueError("standard problem IDs are incomplete or duplicated")

    files: dict[str, Any] = {}
    overall_max = 0
    for path in parquet_paths:
        frame = pd.read_parquet(path)
        if frame["problem_id"].tolist() != canonical_ids:
            raise ValueError(f"{path}: problem IDs/order differ from standard")
        max_length = 0
        total_pauses = 0
        for row in frame.to_dict(orient="records"):
            messages = _messages(row["messages"])
            token_ids = tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=False
            )
            length = len(token_ids)
            max_length = max(max_length, length)
            if length > manifest["max_length"]:
                raise ValueError(f"{path}: {row['problem_id']} has {length} tokens")
            answer = messages[-1]["content"]
            pause_count = answer.count("<pause>")
            total_pauses += pause_count
            if "pause_" in path.name:
                selected = row["selected_step_indices"]
                if hasattr(selected, "tolist"):
                    selected = selected.tolist()
                expected = len(selected) * int(row["k"])
                if pause_count != expected:
                    raise ValueError(
                        f"{path}: {row['problem_id']} pause count {pause_count} != {expected}"
                    )
            elif pause_count:
                raise ValueError(f"{path}: non-pause arm contains <pause>")
            if "reweight_nll" in path.name:
                weights = row["loss_weights"]
                if hasattr(weights, "tolist"):
                    weights = weights.tolist()
                if len(weights) != length:
                    raise ValueError(
                        f"{path}: {row['problem_id']} weight length {len(weights)} != {length}"
                    )
                expected_lambda = float(path.stem.rsplit("_", maxsplit=1)[-1])
                if max(weights) != expected_lambda or min(weights) != 1.0:
                    raise ValueError(f"{path}: invalid weight values")
        config = OmegaConf.create(
            {
                "pad_mode": "no_padding",
                "max_length": manifest["max_length"],
                "truncation": "error",
                "messages_key": "messages",
                "num_workers": 0,
            }
        )
        if "pause_" in path.name:
            config.apply_pause_gradient_correction = True
            config.pause_total_weight = 16.4
            config.pause_token = "<pause>"
        dataset = WeightedSFTDataset(str(path), tokenizer, config)
        for index in {0, len(dataset) // 2, len(dataset) - 1}:
            sample = dataset[index]
            if str(sample["loss_mask"].dtype) != "torch.float32":
                raise TypeError(f"{path}: loss_mask is not float32")
        files[path.name] = {
            "row_count": len(frame),
            "max_token_length": max_length,
            "total_pause_tokens": total_pauses,
            "weighted_dataset_samples_checked": 3,
        }
        overall_max = max(overall_max, max_length)

    result = {
        "status": "ok",
        "data_dir": str(data_dir.resolve()),
        "model_path": str(model_path.resolve()),
        "pad_mode": "no_padding",
        "loss_mask_dtype": "torch.float32",
        "max_length": manifest["max_length"],
        "overall_observed_max_token_length": overall_max,
        "files": files,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, output)
    print(json.dumps(result, indent=2))
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/phase_a"))
    parser.add_argument(
        "--model-path", type=Path, default=Path("checkpoints/pause_probe/base_mean_initialized")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("results/phase_a_data_validation.json")
    )
    args = parser.parse_args()
    validate(args.data_dir, args.model_path, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
