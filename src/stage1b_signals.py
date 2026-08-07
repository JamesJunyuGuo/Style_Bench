#!/usr/bin/env python3
"""Compute resumable Stage 1b placement signals with local Qwen models."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import traceback
from pathlib import Path
from typing import Any, Iterable

import torch
import torch.nn.functional as F

from src.local_models import resolve_local_hf_snapshot


STUDENT_MODEL = "Qwen/Qwen2.5-3B-Instruct"
REFERENCE_MODEL = "Qwen/Qwen2.5-14B-Instruct"
SELECTION_FRACTION = 0.25
SIGNAL_SCHEMA_VERSION = 2


def validate_shared_max_length(value: int) -> int:
    """Enforce the Addendum-C context shared by Phase-A training and scoring."""

    if value != 4096:
        raise ValueError("Phase-A-on-1.5B/MATH requires shared max_length=4096")
    return value


def top_quarter_indices(scores: list[float]) -> list[int]:
    """Select top 25%, with ceiling and at least one step per non-empty trace."""

    if not scores:
        raise ValueError("scores must contain at least one step")
    if not all(math.isfinite(score) for score in scores):
        raise ValueError("scores must all be finite")
    count = max(1, math.ceil(SELECTION_FRACTION * len(scores)))
    ranked = sorted(range(len(scores)), key=lambda index: (-scores[index], index))
    return sorted(ranked[:count])


def earliest_stable_depth(layer_predictions: torch.Tensor) -> torch.Tensor:
    """Return earliest stable layer / layer count for each token.

    ``layer_predictions`` has shape ``[num_layers, num_tokens]``. A token that
    changes its top-1 prediction at the final layer receives depth 1.0.
    """

    if layer_predictions.ndim != 2 or layer_predictions.shape[0] < 1:
        raise ValueError("layer_predictions must have shape [positive num_layers, num_tokens]")
    num_layers = layer_predictions.shape[0]
    final_predictions = layer_predictions[-1]
    disagreements = layer_predictions.ne(final_predictions.unsqueeze(0))
    layer_numbers = torch.arange(
        1, num_layers + 1, device=layer_predictions.device, dtype=torch.long
    ).unsqueeze(1)
    last_disagreement = torch.where(disagreements, layer_numbers, 0).amax(dim=0)
    earliest_layer = torch.where(
        last_disagreement.eq(0),
        torch.ones_like(last_disagreement),
        last_disagreement + 1,
    )
    return earliest_layer.to(torch.float32) / float(num_layers)


def mean_values_by_step(values: torch.Tensor, step_value_indices: list[list[int]]) -> torch.Tensor:
    """Average flat per-token values for each step."""

    if values.ndim != 1:
        raise ValueError("values must be one-dimensional")
    means = []
    for step_index, indices in enumerate(step_value_indices):
        if not indices:
            raise ValueError(f"step {step_index} has no tokens")
        means.append(values[torch.as_tensor(indices, device=values.device)].mean())
    return torch.stack(means)


def _jsonl_rows(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(f"Invalid JSON at {path}:{line_number}") from error


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _write_jsonl_atomic(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    directory_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with temporary.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    directory_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def _latest_by_problem(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    return {row["problem_id"]: row for row in _jsonl_rows(path)}


def _input_fingerprint(row: dict[str, Any]) -> str:
    relevant = {
        "problem_id": row["problem_id"],
        "question": row["question"],
        "trace_text": row["trace_text"],
        "step_char_spans": row["step_char_spans"],
        "n_steps": row["n_steps"],
    }
    serialized = json.dumps(relevant, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _model_revision(resolved_model_path: str) -> str:
    path = Path(resolved_model_path)
    if path.parent.name == "snapshots":
        return path.name
    digest = hashlib.sha256()
    metadata_names = (
        "config.json",
        "model.safetensors.index.json",
        "pause_initialization.json",
        "tokenizer_config.json",
    )
    for name in metadata_names:
        file_path = path / name
        if file_path.exists():
            digest.update(name.encode("utf-8"))
            digest.update(file_path.read_bytes())
    weight_files = sorted(path.glob("model*.safetensors"))
    if not weight_files:
        raise FileNotFoundError(f"No safetensors weights under {path}")
    for weight_file in weight_files:
        stat = weight_file.stat()
        digest.update(f"{weight_file.name}:{stat.st_size}:{stat.st_mtime_ns}".encode("utf-8"))
    return digest.hexdigest()


def _checkpoint_metadata_matches(cached: dict[str, Any] | None, row: dict[str, Any],
                                 phase: str, model_name: str, model_revision: str,
                                 max_length: int) -> bool:
    return bool(
        cached
        and cached.get("signal_schema_version") == SIGNAL_SCHEMA_VERSION
        and cached.get("phase") == phase
        and cached.get("input_fingerprint") == _input_fingerprint(row)
        and cached.get("model") == model_name
        and cached.get("model_snapshot_revision") == model_revision
        and cached.get("max_length") == max_length
    )


def _checkpoint_is_current(cached: dict[str, Any] | None, row: dict[str, Any],
                           phase: str, model_name: str, model_revision: str,
                           max_length: int) -> bool:
    return bool(
        cached
        and cached.get("status") == "ok"
        and _checkpoint_metadata_matches(
            cached, row, phase, model_name, model_revision, max_length
        )
    )


def _render_and_align(row: dict[str, Any], tokenizer, max_length: int) -> dict[str, Any]:
    trace = row["trace_text"]
    prefix = tokenizer.apply_chat_template(
        [{"role": "user", "content": row["question"]}],
        tokenize=False,
        add_generation_prompt=True,
    )
    rendered = tokenizer.apply_chat_template(
        [
            {"role": "user", "content": row["question"]},
            {"role": "assistant", "content": trace},
        ],
        tokenize=False,
        add_generation_prompt=False,
    )
    if not rendered.startswith(prefix) or not rendered[len(prefix) :].startswith(trace):
        raise ValueError("chat template did not preserve the expected assistant prefix and trace")

    encoded = tokenizer(
        rendered,
        add_special_tokens=False,
        return_offsets_mapping=True,
        return_tensors="pt",
    )
    input_ids = encoded["input_ids"]
    if input_ids.shape[1] > max_length:
        raise ValueError(
            f"tokenized length {input_ids.shape[1]} exceeds max_length={max_length}; truncation=error"
        )

    offsets = encoded["offset_mapping"][0].tolist()
    trace_start = len(prefix)
    spans = row["step_char_spans"]
    if len(spans) != row["n_steps"]:
        raise ValueError("step_char_spans length does not match n_steps")

    token_positions_by_step: list[list[int]] = []
    claimed_positions: set[int] = set()
    for step_index, (char_start, char_end) in enumerate(spans):
        absolute_start = trace_start + char_start
        absolute_end = trace_start + char_end
        candidates = [
            token_index
            for token_index, (token_start, token_end) in enumerate(offsets)
            if token_index > 0 and token_end > absolute_start and token_start < absolute_end
        ]
        overlapping_positions = claimed_positions.intersection(candidates)
        if overlapping_positions:
            raise ValueError(f"step {step_index} overlaps a previous step in token alignment")
        positions = candidates
        if not positions:
            raise ValueError(f"step {step_index} has no aligned target tokens")
        token_positions_by_step.append(positions)
        claimed_positions.update(positions)

    flat_positions = [position for positions in token_positions_by_step for position in positions]
    step_value_indices: list[list[int]] = []
    cursor = 0
    for positions in token_positions_by_step:
        step_value_indices.append(list(range(cursor, cursor + len(positions))))
        cursor += len(positions)

    return {
        "input_ids": input_ids,
        "attention_mask": encoded["attention_mask"],
        "target_positions": torch.tensor(flat_positions, dtype=torch.long),
        "step_value_indices": step_value_indices,
        "token_count_by_step": [len(positions) for positions in token_positions_by_step],
        "overlapping_source_span_token_count": 0,
        "sequence_length": int(input_ids.shape[1]),
    }


def _token_nll(model, final_hidden: torch.Tensor, input_ids: torch.Tensor, target_positions: torch.Tensor,
               chunk_size: int) -> torch.Tensor:
    prediction_positions = target_positions - 1
    selected_hidden = final_hidden[0].index_select(0, prediction_positions)
    targets = input_ids[0].index_select(0, target_positions)
    values = []
    for start in range(0, selected_hidden.shape[0], chunk_size):
        logits = model.lm_head(selected_hidden[start : start + chunk_size]).float()
        values.append(F.cross_entropy(logits, targets[start : start + chunk_size], reduction="none"))
    return torch.cat(values)


def _token_depth_saturation(model, hidden_states: tuple[torch.Tensor, ...],
                            target_positions: torch.Tensor, chunk_size: int) -> torch.Tensor:
    num_layers = int(model.config.num_hidden_layers)
    if len(hidden_states) != num_layers + 1:
        raise ValueError(
            f"expected {num_layers + 1} hidden-state tensors, received {len(hidden_states)}"
        )
    prediction_positions = target_positions - 1
    predictions = []
    for layer_index in range(1, num_layers + 1):
        hidden = hidden_states[layer_index][0].index_select(0, prediction_positions)
        if layer_index < num_layers:
            hidden = model.model.norm(hidden)
        layer_predictions = []
        for start in range(0, hidden.shape[0], chunk_size):
            logits = model.lm_head(hidden[start : start + chunk_size])
            layer_predictions.append(logits.argmax(dim=-1).cpu())
        predictions.append(torch.cat(layer_predictions))
    return earliest_stable_depth(torch.stack(predictions))


def _validate_pause_tokenizer(tokenizer) -> int:
    pause_token = "<pause>"
    if tokenizer.additional_special_tokens.count(pause_token) != 1:
        raise ValueError("student tokenizer must contain <pause> exactly once as an additional special token")
    pause_token_id = tokenizer.convert_tokens_to_ids(pause_token)
    encoded = tokenizer(pause_token, add_special_tokens=False)["input_ids"]
    if encoded != [pause_token_id]:
        raise ValueError("<pause> must encode as exactly one token")
    return int(pause_token_id)


def _validate_local_model_snapshot(snapshot: Path) -> None:
    """Accept either a single-file or sharded safetensors checkpoint."""

    weight_manifests = (
        snapshot / "model.safetensors",
        snapshot / "model.safetensors.index.json",
    )
    if not any(path.is_file() for path in weight_manifests):
        raise FileNotFoundError(f"Local model snapshot is incomplete: {snapshot}")


def _load_model_and_tokenizer(model_name: str, *, require_pause_token: bool):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("Stage 1b model forward passes require a CUDA GPU")
    resolved = resolve_local_hf_snapshot(model_name)
    snapshot = Path(resolved)
    _validate_local_model_snapshot(snapshot)
    tokenizer = AutoTokenizer.from_pretrained(resolved, local_files_only=True)
    pause_token_id = _validate_pause_tokenizer(tokenizer) if require_pause_token else None
    model = AutoModelForCausalLM.from_pretrained(
        resolved,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
    ).to("cuda")
    model.eval()
    if pause_token_id is not None:
        input_vocab_size = model.get_input_embeddings().weight.shape[0]
        output_vocab_size = model.get_output_embeddings().weight.shape[0]
        if pause_token_id >= input_vocab_size or pause_token_id >= output_vocab_size:
            raise ValueError("student model embeddings were not resized for <pause>")
        initialization_path = snapshot / "pause_initialization.json"
        if not initialization_path.exists():
            raise FileNotFoundError("student model is missing pause_initialization.json provenance")
        initialization = json.loads(initialization_path.read_text(encoding="utf-8"))
        if (
            initialization.get("pause_token_id") != pause_token_id
            or initialization.get("initialization")
            != "exact mean of the pre-extension embedding matrix"
        ):
            raise ValueError("student <pause> initialization provenance is inconsistent")
    return model, tokenizer, resolved


def _student_signal(row: dict[str, Any], model, tokenizer, max_length: int,
                    projection_chunk_size: int) -> dict[str, Any]:
    aligned = _render_and_align(row, tokenizer, max_length)
    input_ids = aligned["input_ids"].to("cuda")
    attention_mask = aligned["attention_mask"].to("cuda")
    target_positions = aligned["target_positions"].to("cuda")
    with torch.inference_mode():
        outputs = model.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
        )
        token_nll = _token_nll(
            model, outputs.last_hidden_state, input_ids, target_positions, projection_chunk_size
        )
        token_depth = _token_depth_saturation(
            model, outputs.hidden_states, target_positions, projection_chunk_size
        )
        step_nll = mean_values_by_step(token_nll, aligned["step_value_indices"])
        step_depth = mean_values_by_step(token_depth, aligned["step_value_indices"])
    nll_values = step_nll.float().cpu().tolist()
    depth_values = step_depth.float().cpu().tolist()
    return {
        "problem_id": row["problem_id"],
        "status": "ok",
        "n_steps": row["n_steps"],
        "sequence_length": aligned["sequence_length"],
        "step_token_counts_student": aligned["token_count_by_step"],
        "overlapping_source_span_token_count_student": aligned[
            "overlapping_source_span_token_count"
        ],
        "step_nll": nll_values,
        "step_depth_sat": depth_values,
        "selected_step_indices_nll": top_quarter_indices(nll_values),
        "selected_step_indices_depth": top_quarter_indices(depth_values),
    }


def _reference_signal(row: dict[str, Any], model, tokenizer, max_length: int,
                      projection_chunk_size: int) -> dict[str, Any]:
    aligned = _render_and_align(row, tokenizer, max_length)
    input_ids = aligned["input_ids"].to("cuda")
    attention_mask = aligned["attention_mask"].to("cuda")
    target_positions = aligned["target_positions"].to("cuda")
    with torch.inference_mode():
        outputs = model.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=False,
            use_cache=False,
        )
        token_nll = _token_nll(
            model, outputs.last_hidden_state, input_ids, target_positions, projection_chunk_size
        )
        step_nll = mean_values_by_step(token_nll, aligned["step_value_indices"])
    return {
        "problem_id": row["problem_id"],
        "status": "ok",
        "n_steps": row["n_steps"],
        "sequence_length": aligned["sequence_length"],
        "step_token_counts_14b": aligned["token_count_by_step"],
        "overlapping_source_span_token_count_14b": aligned["overlapping_source_span_token_count"],
        "step_reference_nll": step_nll.float().cpu().tolist(),
    }


def _run_phase(phase: str, rows: list[dict[str, Any]], checkpoint: Path, model_name: str,
               max_length: int, projection_chunk_size: int) -> str:
    existing = _latest_by_problem(checkpoint)
    resolved = resolve_local_hf_snapshot(model_name)
    revision = _model_revision(resolved)
    pending = [
        row
        for row in rows
        if not _checkpoint_is_current(
            existing.get(row["problem_id"]), row, phase, model_name, revision, max_length
        )
    ]
    if not pending:
        return resolved

    model, tokenizer, loaded_resolved = _load_model_and_tokenizer(
        model_name, require_pause_token=phase == "student"
    )
    if loaded_resolved != resolved:
        raise RuntimeError("model snapshot changed between resume validation and model loading")
    compute = _student_signal if phase == "student" else _reference_signal
    try:
        for completed, row in enumerate(pending, start=1):
            try:
                result = compute(row, model, tokenizer, max_length, projection_chunk_size)
            except Exception as error:
                result = {
                    "problem_id": row["problem_id"],
                    "status": "error",
                    "error_type": type(error).__name__,
                    "error_message": str(error)[:500],
                    "error_traceback": traceback.format_exc()[-4000:],
                }
                torch.cuda.empty_cache()
            result.update(
                {
                    "signal_schema_version": SIGNAL_SCHEMA_VERSION,
                    "phase": phase,
                    "input_fingerprint": _input_fingerprint(row),
                    "model": model_name,
                    "model_snapshot_revision": revision,
                    "max_length": max_length,
                }
            )
            _append_jsonl(checkpoint, result)
            print(
                f"phase={phase} completed={completed}/{len(pending)} "
                f"problem_id={row['problem_id']} status={result['status']}",
                flush=True,
            )
    finally:
        del tokenizer
        del model
        gc.collect()
        torch.cuda.empty_cache()
    return resolved


def _merge_shard(rows: list[dict[str, Any]], student_checkpoint: Path,
                 reference_checkpoint: Path, output_path: Path, max_length: int,
                 student_model: str) -> None:
    student = _latest_by_problem(student_checkpoint)
    reference = _latest_by_problem(reference_checkpoint)
    student_revision = _model_revision(resolve_local_hf_snapshot(student_model))
    reference_revision = _model_revision(resolve_local_hf_snapshot(REFERENCE_MODEL))
    merged = []
    for row in rows:
        problem_id = row["problem_id"]
        student_row = student.get(problem_id)
        reference_row = reference.get(problem_id)
        if not student_row or not reference_row:
            raise RuntimeError(f"missing checkpoint result for {problem_id}")
        if not _checkpoint_metadata_matches(
            student_row, row, "student", student_model, student_revision, max_length
        ) or not _checkpoint_metadata_matches(
            reference_row, row, "reference", REFERENCE_MODEL, reference_revision, max_length
        ):
            raise RuntimeError(f"stale checkpoint metadata for {problem_id}")
        if student_row["status"] != "ok" or reference_row["status"] != "ok":
            merged.append(
                {
                    "problem_id": problem_id,
                    "status": "error",
                    "signal_schema_version": SIGNAL_SCHEMA_VERSION,
                    "input_fingerprint": _input_fingerprint(row),
                    "student_model": student_model,
                    "student_model_snapshot_revision": student_revision,
                    "reference_model": REFERENCE_MODEL,
                    "reference_model_snapshot_revision": reference_revision,
                    "max_length": max_length,
                    "student_error": student_row if student_row["status"] != "ok" else None,
                    "reference_error": reference_row if reference_row["status"] != "ok" else None,
                }
            )
            continue
        if student_row["n_steps"] != reference_row["n_steps"]:
            raise ValueError(f"student/reference step count mismatch for {problem_id}")
        excess = [
            student_nll - reference_nll
            for student_nll, reference_nll in zip(
                student_row["step_nll"], reference_row["step_reference_nll"], strict=True
            )
        ]
        merged.append(
            {
                "problem_id": problem_id,
                "status": "ok",
                "signal_schema_version": SIGNAL_SCHEMA_VERSION,
                "input_fingerprint": _input_fingerprint(row),
                "student_model": student_model,
                "student_model_snapshot_revision": student_revision,
                "reference_model": REFERENCE_MODEL,
                "reference_model_snapshot_revision": reference_revision,
                "max_length": max_length,
                "n_steps": student_row["n_steps"],
                "step_nll": student_row["step_nll"],
                "step_reference_nll": reference_row["step_reference_nll"],
                "step_excess_nll": excess,
                "step_depth_sat": student_row["step_depth_sat"],
                "selected_step_indices_nll": student_row["selected_step_indices_nll"],
                "selected_step_indices_excess": top_quarter_indices(excess),
                "selected_step_indices_depth": student_row["selected_step_indices_depth"],
                "step_token_counts_student": student_row["step_token_counts_student"],
                "step_token_counts_14b": reference_row["step_token_counts_14b"],
                "overlapping_source_span_token_count_student": student_row[
                    "overlapping_source_span_token_count_student"
                ],
                "overlapping_source_span_token_count_14b": reference_row[
                    "overlapping_source_span_token_count_14b"
                ],
                "sequence_length_student": student_row["sequence_length"],
                "sequence_length_14b": reference_row["sequence_length"],
            }
        )
    _write_jsonl_atomic(output_path, merged)


def _consolidate(output_dir: Path, num_shards: int, input_rows: list[dict[str, Any]],
                 prune_shards: bool, student_model: str, max_length: int,
                 consolidated_filename: str = "signals_qwen25_3b.jsonl",
                 student_label: str = "student") -> None:
    rows = []
    student_revision = _model_revision(resolve_local_hf_snapshot(student_model))
    reference_revision = _model_revision(resolve_local_hf_snapshot(REFERENCE_MODEL))
    expected_problem_ids = [row["problem_id"] for row in input_rows]
    if len(set(expected_problem_ids)) != len(expected_problem_ids):
        raise ValueError("input contains duplicate problem IDs")
    for shard_index in range(num_shards):
        shard_path = output_dir / "shards" / f"signals_shard_{shard_index:03d}.jsonl"
        if not shard_path.exists():
            raise FileNotFoundError(f"missing completed shard: {shard_path}")
        shard_rows = list(_jsonl_rows(shard_path))
        expected_shard_ids = expected_problem_ids[shard_index::num_shards]
        if [row["problem_id"] for row in shard_rows] != expected_shard_ids:
            raise ValueError(f"shard {shard_index} IDs or order do not match current input")
        for input_row, signal_row in zip(input_rows[shard_index::num_shards], shard_rows, strict=True):
            if (
                signal_row.get("signal_schema_version") != SIGNAL_SCHEMA_VERSION
                or signal_row.get("input_fingerprint") != _input_fingerprint(input_row)
                or signal_row.get("student_model") != student_model
                or signal_row.get("student_model_snapshot_revision") != student_revision
                or signal_row.get("reference_model") != REFERENCE_MODEL
                or signal_row.get("reference_model_snapshot_revision") != reference_revision
                or signal_row.get("max_length") != max_length
            ):
                raise ValueError(f"shard {shard_index} contains stale signal rows")
        rows.extend(shard_rows)
    rows_by_id = {row["problem_id"]: row for row in rows}
    if set(rows_by_id) != set(expected_problem_ids) or len(rows_by_id) != len(rows):
        raise ValueError("consolidated IDs do not exactly match current input")
    rows = [rows_by_id[problem_id] for problem_id in expected_problem_ids]
    if Path(consolidated_filename).name != consolidated_filename:
        raise ValueError("consolidated filename must be a basename")
    output_path = output_dir / consolidated_filename
    _write_jsonl_atomic(output_path, rows)
    ok_rows = [row for row in rows if row["status"] == "ok"]
    summary = {
        "input_problem_count": len(input_rows),
        "successful_problem_count": len(ok_rows),
        "failed_problem_count": len(rows) - len(ok_rows),
        "signal_schema_version": SIGNAL_SCHEMA_VERSION,
        "student_model": student_model,
        "student_model_snapshot_revision": student_revision,
        "reference_model": REFERENCE_MODEL,
        "reference_model_snapshot_revision": reference_revision,
        "max_length": max_length,
        "student_label": student_label,
        "excess_nll_definition": f"step_nll_{student_label} - step_nll_14b",
        "selection_rule": "max(1, ceil(0.25 * n_steps))",
        "minimum_selected_steps": min(
            (len(row["selected_step_indices_nll"]) for row in ok_rows), default=None
        ),
        "overlapping_source_span_rows": sum(
            row.get("overlapping_source_span_token_count_student", 0) > 0
            for row in ok_rows
        ),
        "overlapping_source_span_token_total": sum(
            row.get("overlapping_source_span_token_count_student", 0)
            for row in ok_rows
        ),
    }
    _write_json_atomic(output_dir / "summary.json", summary)
    if prune_shards:
        if len(ok_rows) != len(rows):
            raise RuntimeError("refusing to prune resumable checkpoints while signal rows contain errors")
        prune_targets = []
        for shard_index in range(num_shards):
            prune_targets.extend(
                (
                output_dir / "shards" / f"signals_shard_{shard_index:03d}.jsonl",
                output_dir / "checkpoints" / f"student_shard_{shard_index:03d}.jsonl",
                output_dir / "checkpoints" / f"reference_shard_{shard_index:03d}.jsonl",
                )
            )
        missing_targets = [str(path) for path in prune_targets if not path.exists()]
        if missing_targets:
            raise FileNotFoundError(f"refusing partial prune; missing files: {missing_targets}")
        for path in prune_targets:
            path.unlink()
        (output_dir / "shards").rmdir()
        (output_dir / "checkpoints").rmdir()
    print(json.dumps(summary, indent=2), flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/stage1_3000_seed20260801/retained_traces.jsonl"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("data/stage1b_signals_qwen25_3b"))
    parser.add_argument("--student-model-path", default=STUDENT_MODEL)
    parser.add_argument("--phase", choices=("student", "reference", "merge", "all", "consolidate"), default="all")
    parser.add_argument("--num-shards", type=int, default=16)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--projection-chunk-size", type=int, default=64)
    parser.add_argument(
        "--consolidated-filename", default="signals_qwen25_3b.jsonl"
    )
    parser.add_argument("--student-label", default="student")
    parser.add_argument("--prune-shards-after-consolidate", action="store_true")
    args = parser.parse_args()

    if args.num_shards < 1:
        raise ValueError("num_shards must be positive")
    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError("shard_index must be in [0, num_shards)")
    validate_shared_max_length(args.max_length)
    if args.projection_chunk_size < 1:
        raise ValueError("projection_chunk_size must be positive")

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    all_rows = list(_jsonl_rows(args.input))
    if args.phase == "consolidate":
        _consolidate(
            args.output_dir,
            args.num_shards,
            all_rows,
            args.prune_shards_after_consolidate,
            args.student_model_path,
            args.max_length,
            args.consolidated_filename,
            args.student_label,
        )
        return 0

    rows = all_rows[args.shard_index :: args.num_shards]
    checkpoint_dir = args.output_dir / "checkpoints"
    student_checkpoint = checkpoint_dir / f"student_shard_{args.shard_index:03d}.jsonl"
    reference_checkpoint = checkpoint_dir / f"reference_shard_{args.shard_index:03d}.jsonl"
    output_path = args.output_dir / "shards" / f"signals_shard_{args.shard_index:03d}.jsonl"

    student_resolved = None
    reference_resolved = None
    if args.phase in {"student", "all"}:
        student_resolved = _run_phase(
            "student", rows, student_checkpoint, args.student_model_path,
            args.max_length, args.projection_chunk_size,
        )
    if args.phase in {"reference", "all"}:
        reference_resolved = _run_phase(
            "reference", rows, reference_checkpoint, REFERENCE_MODEL,
            args.max_length, args.projection_chunk_size,
        )
    if args.phase in {"merge", "all"}:
        _merge_shard(
            rows,
            student_checkpoint,
            reference_checkpoint,
            output_path,
            args.max_length,
            args.student_model_path,
        )

    print(
        json.dumps(
            {
                "phase": args.phase,
                "shard_index": args.shard_index,
                "shard_problem_count": len(rows),
                "student_model_resolved": student_resolved,
                "reference_model_resolved": reference_resolved,
                "output": str(output_path) if output_path.exists() else None,
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
