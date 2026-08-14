#!/usr/bin/env python3
"""Layerwise hidden-state and activation-patching probe for Self-RAG tokens."""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any

from src.selfrag_causal_probe import (
    CHOICE_LETTERS,
    MODEL_ID,
    SEED,
    format_instruction,
    format_prompt,
    make_passage,
    validate_special_tokens,
    write_json_atomic,
)


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def frozen_hidden_subset(rows: list[dict[str, Any]], n: int, seed: int) -> list[dict[str, Any]]:
    if n > len(rows):
        raise ValueError(f"requested {n} rows from {len(rows)}")
    chosen = random.Random(seed).sample(rows, n)
    return sorted(chosen, key=lambda row: row["problem_id"])


def _choice_token_ids(tokenizer: Any) -> list[int]:
    ids = []
    for letter in CHOICE_LETTERS:
        encoded = tokenizer.encode(letter, add_special_tokens=False)
        if len(encoded) != 1:
            raise AssertionError(f"choice {letter} is not one token: {encoded}")
        ids.append(int(encoded[0]))
    if len(set(ids)) != 4:
        raise AssertionError(f"choice token IDs are not distinct: {ids}")
    return ids


def _batch_prompts(
    rows: list[dict[str, Any]], passage_type: str, forced_token: str
) -> tuple[list[str], list[int]]:
    prompts = []
    passage_indices = []
    for row in rows:
        paragraph, passage_index = make_passage(row, passage_type)
        prompts.append(
            format_prompt(format_instruction(row), paragraph, forced_token)
        )
        passage_indices.append(passage_index)
    return prompts, passage_indices


def _last_option_probabilities(logits: Any, option_ids: list[int]) -> Any:
    import torch

    restricted = logits[:, -1, option_ids].float()
    return torch.softmax(restricted, dim=-1)


def _passage_probabilities(probabilities: Any, passage_indices: list[int]) -> Any:
    import torch

    indices = torch.tensor(passage_indices, device=probabilities.device).unsqueeze(1)
    return probabilities.gather(1, indices).squeeze(1)


def _patched_logits(
    *, model: Any, inputs: dict[str, Any], layer_index: int, source_activation: Any
) -> Any:
    import torch

    layer = model.model.layers[layer_index]

    def patch(_module: Any, _inputs: Any, output: Any) -> Any:
        if isinstance(output, tuple):
            hidden = output[0].clone()
            hidden[:, -1, :] = source_activation.to(hidden.dtype)
            return (hidden, *output[1:])
        hidden = output.clone()
        hidden[:, -1, :] = source_activation.to(hidden.dtype)
        return hidden

    handle = layer.register_forward_hook(patch)
    try:
        with torch.inference_mode():
            return model(**inputs, use_cache=False).logits
    finally:
        handle.remove()


def _forward_with_layer_outputs(model: Any, inputs: dict[str, Any]) -> tuple[Any, list[Any]]:
    """Run one forward pass and retain pre-final-norm decoder-layer outputs."""
    import torch

    layer_outputs: list[Any | None] = [None] * len(model.model.layers)
    handles = []
    for layer_index, layer in enumerate(model.model.layers):
        def capture(_module: Any, _inputs: Any, output: Any, index: int = layer_index) -> None:
            hidden = output[0] if isinstance(output, tuple) else output
            layer_outputs[index] = hidden[:, -1, :].detach()

        handles.append(layer.register_forward_hook(capture))
    try:
        with torch.inference_mode():
            output = model(
                **inputs,
                use_cache=False,
                output_hidden_states=True,
            )
    finally:
        for handle in handles:
            handle.remove()
    if any(value is None for value in layer_outputs):
        raise AssertionError("failed to capture every decoder-layer output")
    return output, layer_outputs  # type: ignore[return-value]


def run_hidden_probe(
    *,
    manifest_path: Path,
    behavior_summary_path: Path,
    output_path: Path,
    model_id: str,
    download_dir: Path,
    subset_size: int,
    batch_size: int,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as functional
    from transformers import AutoModelForCausalLM, AutoTokenizer

    manifest = json.loads(manifest_path.read_text())
    behavior = json.loads(behavior_summary_path.read_text())
    rows = frozen_hidden_subset(manifest["mmlu"], subset_size, SEED)
    tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir=download_dir)
    reflection_ids = validate_special_tokens(tokenizer)
    option_ids = _choice_token_ids(tokenizer)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        cache_dir=download_dir,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
        device_map={"": "cuda:0"},
    )
    model.eval()
    n_layers = len(model.model.layers)
    gate_pass = bool(behavior["behavioral_gate_pass"])

    accumulators: dict[str, dict[str, list[list[float]] | list[float]]] = {}
    for passage_type in ("correct", "contradictory"):
        accumulators[passage_type] = {
            "rel_probs": [],
            "irr_probs": [],
            "delta_norms": [[] for _ in range(n_layers + 1)],
            "delta_cosines": [[] for _ in range(n_layers + 1)],
            "patch_rel_into_irr": [[] for _ in range(n_layers)],
            "patch_irr_into_rel": [[] for _ in range(n_layers)],
        }

    for start in range(0, len(rows), batch_size):
        batch_rows = rows[start : start + batch_size]
        for passage_type in ("correct", "contradictory"):
            rel_prompts, passage_indices = _batch_prompts(
                batch_rows, passage_type, "[Relevant]"
            )
            irr_prompts, irr_indices = _batch_prompts(
                batch_rows, passage_type, "[Irrelevant]"
            )
            if passage_indices != irr_indices:
                raise AssertionError("paired passage indices differ")
            rel_inputs = tokenizer(
                rel_prompts, return_tensors="pt", padding=True, add_special_tokens=True
            ).to("cuda:0")
            irr_inputs = tokenizer(
                irr_prompts, return_tensors="pt", padding=True, add_special_tokens=True
            ).to("cuda:0")
            if rel_inputs["input_ids"].shape != irr_inputs["input_ids"].shape:
                raise AssertionError("paired prompts have different tokenized shapes")
            if not torch.equal(
                rel_inputs["input_ids"][:, :-1], irr_inputs["input_ids"][:, :-1]
            ):
                raise AssertionError("paired prompts differ before the forced token")
            if not torch.all(
                rel_inputs["input_ids"][:, -1] == reflection_ids["[Relevant]"]
            ):
                raise AssertionError("relevant prompt does not end in [Relevant]")
            if not torch.all(
                irr_inputs["input_ids"][:, -1] == reflection_ids["[Irrelevant]"]
            ):
                raise AssertionError("irrelevant prompt does not end in [Irrelevant]")

            rel_output, rel_layer_outputs = _forward_with_layer_outputs(
                model, rel_inputs
            )
            irr_output, irr_layer_outputs = _forward_with_layer_outputs(
                model, irr_inputs
            )
            rel_probs = _passage_probabilities(
                _last_option_probabilities(rel_output.logits, option_ids), passage_indices
            )
            irr_probs = _passage_probabilities(
                _last_option_probabilities(irr_output.logits, option_ids), passage_indices
            )
            acc = accumulators[passage_type]
            acc["rel_probs"].extend(rel_probs.cpu().tolist())
            acc["irr_probs"].extend(irr_probs.cpu().tolist())

            for hidden_index, (rel_hidden, irr_hidden) in enumerate(
                zip(rel_output.hidden_states, irr_output.hidden_states)
            ):
                delta = (rel_hidden[:, -1, :] - irr_hidden[:, -1, :]).float()
                mean_direction = delta.mean(dim=0, keepdim=True)
                cosine = functional.cosine_similarity(
                    delta, mean_direction.expand_as(delta), dim=-1
                )
                acc["delta_norms"][hidden_index].extend(
                    torch.linalg.vector_norm(delta, dim=-1).cpu().tolist()
                )
                acc["delta_cosines"][hidden_index].extend(cosine.cpu().tolist())

            if gate_pass:
                for layer_index in range(n_layers):
                    rel_activation = rel_layer_outputs[layer_index]
                    irr_activation = irr_layer_outputs[layer_index]
                    patched_irr_logits = _patched_logits(
                        model=model,
                        inputs=irr_inputs,
                        layer_index=layer_index,
                        source_activation=rel_activation,
                    )
                    patched_rel_logits = _patched_logits(
                        model=model,
                        inputs=rel_inputs,
                        layer_index=layer_index,
                        source_activation=irr_activation,
                    )
                    rel_into_irr = _passage_probabilities(
                        _last_option_probabilities(patched_irr_logits, option_ids),
                        passage_indices,
                    )
                    irr_into_rel = _passage_probabilities(
                        _last_option_probabilities(patched_rel_logits, option_ids),
                        passage_indices,
                    )
                    acc["patch_rel_into_irr"][layer_index].extend(
                        rel_into_irr.cpu().tolist()
                    )
                    acc["patch_irr_into_rel"][layer_index].extend(
                        irr_into_rel.cpu().tolist()
                    )
            del rel_output, irr_output, rel_inputs, irr_inputs
            torch.cuda.empty_cache()

    passage_summaries: dict[str, Any] = {}
    for passage_type, acc in accumulators.items():
        rel_mean = _mean(acc["rel_probs"])
        irr_mean = _mean(acc["irr_probs"])
        denominator = rel_mean - irr_mean
        layers = []
        for hidden_index in range(n_layers + 1):
            layer_row: dict[str, Any] = {
                "hidden_index": hidden_index,
                "mean_delta_norm": _mean(acc["delta_norms"][hidden_index]),
                "mean_delta_alignment": _mean(acc["delta_cosines"][hidden_index]),
            }
            if gate_pass and hidden_index > 0:
                layer_index = hidden_index - 1
                patched_rel_into_irr = _mean(
                    acc["patch_rel_into_irr"][layer_index]
                )
                patched_irr_into_rel = _mean(
                    acc["patch_irr_into_rel"][layer_index]
                )
                layer_row.update(
                    {
                        "layer_index": layer_index,
                        "patch_rel_into_irr_passage_probability": patched_rel_into_irr,
                        "patch_irr_into_rel_passage_probability": patched_irr_into_rel,
                        "rel_into_irr_recovery": (
                            (patched_rel_into_irr - irr_mean) / denominator
                            if not math.isclose(denominator, 0.0)
                            else None
                        ),
                        "irr_into_rel_recovery": (
                            (rel_mean - patched_irr_into_rel) / denominator
                            if not math.isclose(denominator, 0.0)
                            else None
                        ),
                    }
                )
            layers.append(layer_row)
        passage_summaries[passage_type] = {
            "forced_relevant_passage_probability": rel_mean,
            "forced_irrelevant_passage_probability": irr_mean,
            "difference": denominator,
            "layers": layers,
        }

    summary = {
        "schema_version": 1,
        "model_id": model_id,
        "manifest_seed": manifest["seed"],
        "subset_seed": SEED,
        "subset_size": len(rows),
        "subset_problem_ids": [row["problem_id"] for row in rows],
        "reflection_token_ids": reflection_ids,
        "choice_token_ids": dict(zip(CHOICE_LETTERS, option_ids)),
        "n_transformer_layers": n_layers,
        "behavioral_gate_pass": gate_pass,
        "activation_patching_run": gate_pass,
        "passage_types": passage_summaries,
    }
    write_json_atomic(output_path, summary)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--behavior-summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--download-dir", type=Path, required=True)
    parser.add_argument("--subset-size", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = run_hidden_probe(
        manifest_path=args.manifest,
        behavior_summary_path=args.behavior_summary,
        output_path=args.output,
        model_id=args.model_id,
        download_dir=args.download_dir,
        subset_size=args.subset_size,
        batch_size=args.batch_size,
    )
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
