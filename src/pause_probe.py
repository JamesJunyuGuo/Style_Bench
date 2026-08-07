"""Shared pause-emission metrics and generation safeguards."""

from __future__ import annotations

from typing import Any

import torch
from transformers import LogitsProcessor


class ConsecutivePauseCapLogitsProcessor(LogitsProcessor):
    """Forbid a pause token after ``max_consecutive`` trailing pauses."""

    def __init__(self, pause_token_id: int, max_consecutive: int = 32):
        if max_consecutive < 1:
            raise ValueError("max_consecutive must be positive")
        self.pause_token_id = int(pause_token_id)
        self.max_consecutive = int(max_consecutive)
        self.cap_activated: list[bool] = []

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        batch_size = input_ids.shape[0]
        if not self.cap_activated:
            self.cap_activated = [False] * batch_size
        elif len(self.cap_activated) != batch_size:
            raise ValueError("Generation batch size changed while applying the pause cap")

        processed = scores.clone()
        for row_index, row in enumerate(input_ids):
            trailing = 0
            for token_id in reversed(row.tolist()):
                if token_id != self.pause_token_id:
                    break
                trailing += 1
            if trailing >= self.max_consecutive:
                processed[row_index, self.pause_token_id] = -torch.inf
                self.cap_activated[row_index] = True
        return processed


def compute_emission_metrics(records: list[dict[str, Any]], training_k: int) -> dict[str, Any]:
    """Aggregate the preregistered emission-only diagnostics."""

    if not records:
        raise ValueError("At least one generation record is required")
    if training_k < 1:
        raise ValueError("training_k must be positive")

    emitted_samples = sum(int(record["pause_count"] > 0) for record in records)
    cap_activated_samples = sum(int(bool(record["cap_activated"])) for record in records)
    parsed_records = [record for record in records if int(record["step_count"]) > 0]
    total_steps = sum(int(record["step_count"]) for record in parsed_records)
    total_pauses = sum(int(record["pause_count"]) for record in parsed_records)
    mean_per_step = total_pauses / total_steps if total_steps else None

    return {
        "sample_count": len(records),
        "parsed_sample_count": len(parsed_records),
        "unparsed_sample_count": len(records) - len(parsed_records),
        "training_k": int(training_k),
        "sample_emission_rate": emitted_samples / len(records),
        "mean_pause_tokens_per_step": mean_per_step,
        "mean_to_training_k_ratio": mean_per_step / training_k if mean_per_step is not None else None,
        "cap_activated_samples": cap_activated_samples,
        "cap_activation_rate": cap_activated_samples / len(records),
    }


def is_reliable_emission(
    metrics: dict[str, Any],
    *,
    min_sample_emission_rate: float = 0.95,
    min_k_ratio: float = 0.75,
    max_k_ratio: float = 1.25,
) -> bool:
    """Apply the emission-reliability gate without consulting accuracy."""

    ratio = metrics.get("mean_to_training_k_ratio")
    return bool(
        metrics.get("sample_emission_rate", 0.0) >= min_sample_emission_rate
        and ratio is not None
        and min_k_ratio <= ratio <= max_k_ratio
        and metrics.get("cap_activated_samples", 0) == 0
    )


def select_min_reliable_weight(summaries: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Return the smallest probe weight that passes the emission-only gate."""

    reliable = [summary for summary in summaries if bool(summary.get("reliable_emission"))]
    if not reliable:
        return None
    return min(reliable, key=lambda summary: float(summary["pause_token_weight"]))


def summarize_weight_across_seeds(summaries: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize one weight and require every seed to pass the reliability gate."""

    if not summaries:
        raise ValueError("At least one seed summary is required")
    weights = {float(summary["pause_token_weight"]) for summary in summaries}
    if len(weights) != 1:
        raise ValueError("All summaries must use the same pause_token_weight")
    seeds = [int(summary["training_seed"]) for summary in summaries]
    if len(set(seeds)) != len(seeds):
        raise ValueError("training_seed values must be unique within a weight")

    def metric_range(key: str) -> dict[str, float]:
        values = [float(summary[key]) for summary in summaries]
        return {
            "mean": sum(values) / len(values),
            "min": min(values),
            "max": max(values),
            "range": max(values) - min(values),
        }

    return {
        "pause_token_weight": weights.pop(),
        "training_seeds": sorted(seeds),
        "seed_count": len(seeds),
        "sample_emission_rate": metric_range("sample_emission_rate"),
        "mean_pause_tokens_per_step": metric_range("mean_pause_tokens_per_step"),
        "mean_to_training_k_ratio": metric_range("mean_to_training_k_ratio"),
        "cap_activated_samples_total": sum(
            int(summary["cap_activated_samples"]) for summary in summaries
        ),
        "all_seeds_reliable": all(bool(summary["reliable_emission"]) for summary in summaries),
        "per_seed": sorted(summaries, key=lambda summary: int(summary["training_seed"])),
    }


def select_min_robust_weight(weight_summaries: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Return the smallest weight whose emission gate passes for every seed."""

    robust = [summary for summary in weight_summaries if summary.get("all_seeds_reliable")]
    if not robust:
        return None
    return min(robust, key=lambda summary: float(summary["pause_token_weight"]))
