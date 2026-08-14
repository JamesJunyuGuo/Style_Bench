"""Behavioral runner and gates for Addendum-N Gate 0-R."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Iterable, Mapping, Sequence

from src.controller_probe import cluster_bootstrap_ci
from src.controller_probe_tasks import SYMBOLS
from src.controller_probe_repair_tasks import (
    INDUCED_CELLS,
    build_repair_manifest,
    cell_name,
    manifest_sha256,
    render_repair_prompt,
    validate_repair_manifest,
    write_repair_manifest,
)


SYSTEM_PROMPT = (
    "Execute the requested transformation. Return only the required sequence of "
    "space-separated capital symbols after the provided ANSWER: prefix. Do not explain."
)


def build_prefilled_prompt(tokenizer, raw_prompt: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": raw_prompt},
        {"role": "assistant", "content": "ANSWER:"},
    ]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        continue_final_message=True,
    )


def parse_repair_completion(
    text: str,
    *,
    alphabet: Sequence[str],
    length: int,
) -> tuple[str, ...] | None:
    match = re.fullmatch(r"(?:ANSWER:\s*)?([A-Za-z](?:\s+[A-Za-z])*)", text.strip())
    if match is None:
        return None
    tokens = tuple(match.group(1).split())
    if len(tokens) != length or any(token not in alphabet for token in tokens):
        return None
    return tokens


def repair_request_key(row: Mapping[str, object]) -> str:
    fields = ("model_id", "item_id", "side", "serialization", "demonstration_order", "stage", "intervention")
    return "|".join(str(row[field]) for field in fields)


def iter_repair_requests(
    manifest: Mapping[str, object],
    *,
    split: str,
    model_id: str,
) -> Iterable[dict]:
    serialization = str(manifest["gate0_serialization"])
    for item in manifest["items"]:
        if item["split"] != split:
            continue
        induced = (item["task"], item["condition"]) in INDUCED_CELLS
        orders = manifest["induced_demonstration_orders"] if induced else ["not_applicable"]
        for side in ("a", "b"):
            other_side = "b" if side == "a" else "a"
            for order in orders:
                expected = [SYMBOLS[index] for index in item[f"answer_{side}"]]
                counterfactual = (
                    [SYMBOLS[index] for index in item[f"answer_{other_side}"]]
                    if item["has_counterfactual"]
                    else None
                )
                yield {
                    "model_id": model_id,
                    "item_id": item["item_id"],
                    "pair_id": item["pair_id"],
                    "cell": cell_name(item),
                    "task": item["task"],
                    "condition": item["condition"],
                    "side": side,
                    "serialization": serialization,
                    "demonstration_order": order,
                    "stage": "behavior",
                    "intervention": "none",
                    "raw_prompt": render_repair_prompt(
                        item,
                        side=side,
                        serialization=serialization,
                        demonstration_order=order,
                    ),
                    "expected": expected,
                    "counterfactual": counterfactual,
                    "alphabet_size": 4 if item["task"] == "finite_state" else 8,
                }


def expected_request_count(manifest: Mapping[str, object], *, split: str) -> int:
    return sum(1 for _ in iter_repair_requests(manifest, split=split, model_id="__count__"))


def categorize_invalid_completion(
    text: str,
    *,
    alphabet: Sequence[str],
    length: int,
) -> str:
    stripped = text.strip()
    if not stripped:
        return "blank"
    if stripped.startswith("ANSWER:"):
        stripped = stripped[len("ANSWER:") :].strip()
    tokens = stripped.split()
    if any(len(token) != 1 or not token.isalpha() for token in tokens):
        if any(len(token) > 1 and token.isalpha() for token in tokens):
            return "contains_explanation"
        return "non_symbol"
    if any(token not in alphabet for token in tokens):
        return "out_of_alphabet"
    if len(tokens) != length:
        return "wrong_length"
    return "valid"


def per_symbol_accuracy(expected: Sequence[str], predicted: Sequence[str]) -> float:
    if len(expected) != len(predicted):
        raise ValueError("expected and predicted lengths differ")
    if not expected:
        raise ValueError("symbol sequence cannot be empty")
    return mean(float(left == right) for left, right in zip(expected, predicted))


POSITIVE_CONTROL_CELLS = ("format_copy", "shift_explicit", "shift_induced")
COMPLEX_CELLS = ("program_explicit", "program_induced", "finite_state_explicit", "finite_state_induced")
ALL_GATE0R_CELLS = POSITIVE_CONTROL_CELLS + COMPLEX_CELLS


def _cell_gate(cell: str, metrics: Mapping[str, float | int | None]) -> dict:
    if cell == "format_copy":
        checks = {
            "parse_rate": float(metrics["parse_rate"]) >= 0.99,
            "exact_accuracy": float(metrics["exact_accuracy"]) >= 0.99,
        }
    else:
        exact_threshold = 0.90 if cell == "shift_explicit" else 0.80 if cell == "shift_induced" else 0.60
        checks = {
            "parse_rate": float(metrics["parse_rate"]) >= 0.95,
            "exact_accuracy": float(metrics["exact_accuracy"]) >= exact_threshold,
            "chance_margin_ci": float(metrics["chance_margin_ci_low"]) >= 0.20,
        }
    return {"pass": all(checks.values()), "checks": checks}


def _analyze_model(rows: Sequence[Mapping[str, object]], *, seed: int, draws: int) -> dict:
    grouped: dict[str, list[Mapping[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["cell"])].append(row)
    missing = [cell for cell in ALL_GATE0R_CELLS if cell not in grouped]
    if missing:
        raise ValueError(f"model rows missing Gate 0-R cells: {missing}")
    cells = {}
    for cell in ALL_GATE0R_CELLS:
        cell_rows = grouped[cell]
        parse_rate = mean(float(bool(row["parsed"])) for row in cell_rows)
        exact_accuracy = mean(float(row["exact"]) for row in cell_rows)
        margins = [
            {
                "pair_id": str(row["pair_id"]),
                "margin": float(row["exact"]) - float(row["chance"]),
            }
            for row in cell_rows
        ]
        interval = cluster_bootstrap_ci(margins, value_key="margin", seed=seed, draws=draws)
        symbol_values = [float(row["symbol_accuracy"]) for row in cell_rows if row.get("symbol_accuracy") is not None]
        preference_rows = [
            row
            for row in cell_rows
            if row.get("counterfactual_logprob") is not None and row.get("correct_logprob") is not None
        ]
        log_odds = [
            float(row["correct_logprob"]) - float(row["counterfactual_logprob"])
            for row in preference_rows
        ]
        metrics = {
            "n_rows": len(cell_rows),
            "n_pairs": int(interval["n_clusters"]),
            "parse_rate": parse_rate,
            "exact_accuracy": exact_accuracy,
            "symbol_accuracy_on_valid": mean(symbol_values) if symbol_values else None,
            "chance_margin": interval["estimate"],
            "chance_margin_ci_low": interval["ci_low"],
            "chance_margin_ci_high": interval["ci_high"],
            "mean_log_odds": mean(log_odds) if log_odds else None,
            "preference_accuracy": (
                mean(float(value > 0.0) for value in log_odds) if log_odds else None
            ),
        }
        cells[cell] = {"metrics": metrics, "gate": _cell_gate(cell, metrics)}
    positive_controls_pass = all(cells[cell]["gate"]["pass"] for cell in POSITIVE_CONTROL_CELLS)
    eligible_complex_cells = [cell for cell in COMPLEX_CELLS if cells[cell]["gate"]["pass"]]
    return {
        "cells": cells,
        "positive_controls_pass": positive_controls_pass,
        "eligible_complex_cells": eligible_complex_cells,
        "pass": positive_controls_pass and bool(eligible_complex_cells),
    }


def analyze_gate0r(
    rows: Sequence[Mapping[str, object]],
    *,
    model_order: Sequence[str],
    seed: int,
    draws: int = 10_000,
) -> dict:
    rows_by_model: dict[str, list[Mapping[str, object]]] = defaultdict(list)
    for row in rows:
        rows_by_model[str(row["model_id"])].append(row)
    if set(rows_by_model) != set(model_order):
        raise ValueError("row models differ from the frozen model ladder")
    models = {
        model_id: _analyze_model(rows_by_model[model_id], seed=seed, draws=draws)
        for model_id in model_order
    }
    selected_model = next((model_id for model_id in model_order if models[model_id]["pass"]), None)
    return {
        "models": models,
        "selected_model": selected_model,
        "status": "gate0r_pass" if selected_model is not None else "no_repaired_pretrained_substrate",
        "hidden_analysis_authorized": selected_model is not None,
    }


def build_scoring_batch(
    *,
    prompt_id_rows: Sequence[Sequence[int]],
    answer_id_rows: Sequence[Sequence[int]],
    pad_token_id: int,
    device,
):
    import torch

    if len(prompt_id_rows) != len(answer_id_rows) or not prompt_id_rows:
        raise ValueError("prompt and answer batches must have equal nonzero size")
    full_rows = []
    for prompt_ids, answer_ids in zip(prompt_id_rows, answer_id_rows):
        if not prompt_ids or not answer_ids:
            raise ValueError("prompt and answer token sequences must be nonempty")
        full_rows.append(list(prompt_ids) + list(answer_ids))
    padded_length = max(len(row) for row in full_rows)
    input_ids = torch.full(
        (len(full_rows), padded_length),
        int(pad_token_id),
        dtype=torch.long,
        device=device,
    )
    attention_mask = torch.zeros_like(input_ids)
    prediction_mask = torch.zeros(
        (len(full_rows), padded_length - 1),
        dtype=torch.bool,
        device=device,
    )
    for index, (prompt_ids, answer_ids, full_ids) in enumerate(zip(prompt_id_rows, answer_id_rows, full_rows)):
        left_pad = padded_length - len(full_ids)
        input_ids[index, left_pad:] = torch.tensor(full_ids, dtype=torch.long, device=device)
        attention_mask[index, left_pad:] = 1
        start = left_pad + len(prompt_ids) - 1
        stop = left_pad + len(full_ids) - 1
        prediction_mask[index, start:stop] = True
        if int(prediction_mask[index].sum()) != len(answer_ids):
            raise AssertionError("answer prediction mask has incorrect token count")
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "prediction_mask": prediction_mask,
    }


def parse_model_spec(value: str) -> tuple[str, str]:
    if "=" not in value:
        raise ValueError("model must use MODEL_ID=PATH")
    model_id, path = value.split("=", 1)
    if not model_id or not path:
        raise ValueError("model must use MODEL_ID=PATH")
    return model_id, path


def validate_existing_rows(
    rows: Sequence[Mapping[str, object]],
    *,
    manifest_sha: str,
    model_ids: Sequence[str],
    model_paths: Mapping[str, str] | None = None,
) -> None:
    keys: set[str] = set()
    allowed_models = set(model_ids)
    for row in rows:
        if row.get("manifest_sha256") != manifest_sha:
            raise ValueError("existing row manifest hash mismatch")
        if row.get("model_id") not in allowed_models:
            raise ValueError("existing row model is outside the frozen ladder")
        if model_paths is not None:
            expected_path = Path(model_paths[str(row["model_id"])]).resolve()
            actual_path = Path(str(row.get("model_path"))).resolve()
            if actual_path != expected_path:
                raise ValueError("existing row model path mismatch")
        key = repair_request_key(row)
        if key in keys:
            raise ValueError("duplicate existing repair request key")
        keys.add(key)


def validate_run_completeness(
    rows: Sequence[Mapping[str, object]],
    *,
    manifest: Mapping[str, object],
    split: str,
    model_ids: Sequence[str],
) -> None:
    expected = {
        repair_request_key(request)
        for model_id in model_ids
        for request in iter_repair_requests(manifest, split=split, model_id=model_id)
    }
    actual = {repair_request_key(row) for row in rows}
    if actual != expected:
        raise ValueError(
            f"incomplete Gate 0-R rows: expected={len(expected)} actual={len(actual)} "
            f"missing={len(expected - actual)} extra={len(actual - expected)}"
        )


def write_gate0r_report(
    path: Path,
    summary: Mapping[str, object],
    *,
    manifest_sha: str,
) -> None:
    lines = [
        "# Gate 0-R Behavioral Substrate Repair",
        "",
        f"- Manifest SHA256: `{manifest_sha}`",
        f"- Status: `{summary['status']}`",
        f"- Selected model: `{summary.get('selected_model')}`",
        "",
    ]
    for model_id, model_summary in summary["models"].items():
        lines.extend(
            [
                f"## {model_id}",
                "",
                f"- Positive controls pass: `{model_summary.get('positive_controls_pass')}`",
                f"- Eligible complex cells: `{model_summary.get('eligible_complex_cells')}`",
                "",
                "| Cell | Parse | Exact | Chance-margin 95% CI | Preference | Pass |",
                "|---|---:|---:|---:|---:|:---:|",
            ]
        )
        for cell, result in model_summary.get("cells", {}).items():
            metrics = result["metrics"]
            preference = metrics.get("preference_accuracy")
            preference_text = "n/a" if preference is None else f"{preference:.3f}"
            lines.append(
                f"| {cell} | {metrics['parse_rate']:.3f} | {metrics['exact_accuracy']:.3f} | "
                f"[{metrics['chance_margin_ci_low']:.3f}, {metrics['chance_margin_ci_high']:.3f}] | "
                f"{preference_text} | {result['gate']['pass']} |"
            )
        lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL at {path}:{line_number}") from exc
    return rows


def _atomic_json(path: Path, value: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _load_manifest(path: Path, expected_sha: str) -> tuple[dict, str]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    validate_repair_manifest(manifest)
    digest = manifest_sha256(manifest)
    if digest != expected_sha or hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha:
        raise ValueError(f"manifest SHA mismatch: expected {expected_sha}, found {digest}")
    return manifest, digest


def _answer_token_ids(tokenizer, answer: Sequence[str]) -> list[int]:
    ids = tokenizer.encode(" " + " ".join(answer), add_special_tokens=False)
    if not ids:
        raise ValueError("answer tokenization is empty")
    return list(ids)


def _sequence_logprobs_from_ids(
    model,
    *,
    prompt_id_rows: Sequence[Sequence[int]],
    answer_id_rows: Sequence[Sequence[int]],
    pad_token_id: int,
) -> list[float]:
    import torch

    device = next(model.parameters()).device
    batch = build_scoring_batch(
        prompt_id_rows=prompt_id_rows,
        answer_id_rows=answer_id_rows,
        pad_token_id=pad_token_id,
        device=device,
    )
    with torch.inference_mode():
        logits = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
        ).logits[:, :-1].float()
    targets = batch["input_ids"][:, 1:]
    token_logprobs = logits.log_softmax(-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return [float(value) for value in (token_logprobs * batch["prediction_mask"]).sum(-1).tolist()]


def _run_model(
    *,
    manifest: Mapping[str, object],
    manifest_sha: str,
    model_id: str,
    model_path: str,
    split: str,
    output_path: Path,
    batch_size: int,
    max_new_tokens: int,
    existing: list[dict],
) -> list[dict]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, use_fast=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    prefix_token_ids = tokenizer.encode("ANSWER:", add_special_tokens=False)
    if not prefix_token_ids:
        raise ValueError("assistant prefix tokenization is empty")
    for symbol in SYMBOLS:
        symbol_ids = tokenizer.encode(" " + symbol, add_special_tokens=False)
        if len(symbol_ids) != 1:
            raise ValueError(f"symbol is not one leading-space token: {symbol} -> {symbol_ids}")
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation="sdpa",
    )
    model.eval()
    completed = {repair_request_key(row) for row in existing}
    requests = [
        request
        for request in iter_repair_requests(manifest, split=split, model_id=model_id)
        if repair_request_key(request) not in completed
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("a", encoding="utf-8") as output:
        for start in range(0, len(requests), batch_size):
            batch_requests = requests[start : start + batch_size]
            prompts = [build_prefilled_prompt(tokenizer, request["raw_prompt"]) for request in batch_requests]
            prompt_id_rows = [tokenizer.encode(prompt, add_special_tokens=False) for prompt in prompts]
            encoded = tokenizer(
                prompts,
                add_special_tokens=False,
                padding=True,
                return_tensors="pt",
            ).to(next(model.parameters()).device)
            with torch.inference_mode():
                generated = model.generate(
                    **encoded,
                    do_sample=False,
                    max_new_tokens=max_new_tokens,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            continuation_ids = generated[:, encoded["input_ids"].shape[1] :]
            texts = tokenizer.batch_decode(continuation_ids, skip_special_tokens=True)
            correct_answer_ids = [_answer_token_ids(tokenizer, request["expected"]) for request in batch_requests]
            correct_logprobs = _sequence_logprobs_from_ids(
                model,
                prompt_id_rows=prompt_id_rows,
                answer_id_rows=correct_answer_ids,
                pad_token_id=tokenizer.pad_token_id,
            )
            rule_indices = [index for index, request in enumerate(batch_requests) if request["counterfactual"] is not None]
            counterfactual_by_index: dict[int, float] = {}
            if rule_indices:
                counter_values = _sequence_logprobs_from_ids(
                    model,
                    prompt_id_rows=[prompt_id_rows[index] for index in rule_indices],
                    answer_id_rows=[
                        _answer_token_ids(tokenizer, batch_requests[index]["counterfactual"])
                        for index in rule_indices
                    ],
                    pad_token_id=tokenizer.pad_token_id,
                )
                counterfactual_by_index = dict(zip(rule_indices, counter_values))
            for index, (request, prompt, text, token_ids, correct_logprob) in enumerate(
                zip(batch_requests, prompts, texts, continuation_ids.tolist(), correct_logprobs)
            ):
                alphabet = SYMBOLS[: int(request["alphabet_size"])]
                parsed = parse_repair_completion(text, alphabet=alphabet, length=len(request["expected"]))
                counterfactual_logprob = counterfactual_by_index.get(index)
                row = {
                    **{key: value for key, value in request.items() if key != "raw_prompt"},
                    "manifest_sha256": manifest_sha,
                    "model_path": str(Path(model_path).resolve()),
                    "rendered_prompt": prompt,
                    "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                    "prompt_token_count": len(prompt_id_rows[index]),
                    "assistant_prefix_token_ids": prefix_token_ids,
                    "completion": text,
                    "completion_token_ids": token_ids,
                    "parsed": parsed is not None,
                    "parsed_answer": list(parsed) if parsed is not None else None,
                    "exact": float(parsed == tuple(request["expected"])),
                    "symbol_accuracy": per_symbol_accuracy(request["expected"], parsed) if parsed is not None else None,
                    "invalid_category": categorize_invalid_completion(
                        text,
                        alphabet=alphabet,
                        length=len(request["expected"]),
                    ),
                    "chance": int(request["alphabet_size"]) ** (-len(request["expected"])),
                    "correct_logprob": correct_logprob,
                    "counterfactual_logprob": counterfactual_logprob,
                    "log_odds": (
                        correct_logprob - counterfactual_logprob
                        if counterfactual_logprob is not None
                        else None
                    ),
                }
                output.write(json.dumps(row, sort_keys=True) + "\n")
                output.flush()
                existing.append(row)
    del model
    torch.cuda.empty_cache()
    return existing


def command_prepare(args: argparse.Namespace) -> None:
    manifest = build_repair_manifest(
        seed=args.seed,
        sizes={"dev": args.dev, "discovery": args.discovery, "confirmation": args.confirmation},
    )
    digest = write_repair_manifest(args.output, manifest)
    print(json.dumps({"manifest": args.output, "sha256": digest, "n_items": len(manifest["items"])}))


def command_run(args: argparse.Namespace) -> None:
    manifest, digest = _load_manifest(Path(args.manifest), args.manifest_sha)
    model_specs = [parse_model_spec(value) for value in args.model]
    model_ids = [model_id for model_id, _ in model_specs]
    if len(set(model_ids)) != len(model_ids):
        raise ValueError("duplicate model ID in frozen ladder")
    output_dir = Path(args.output_dir)
    rows_path = output_dir / "rows.jsonl"
    rows = _read_jsonl(rows_path)
    validate_existing_rows(
        rows,
        manifest_sha=digest,
        model_ids=model_ids,
        model_paths=dict(model_specs),
    )
    for model_id, model_path in model_specs:
        rows = _run_model(
            manifest=manifest,
            manifest_sha=digest,
            model_id=model_id,
            model_path=model_path,
            split=args.split,
            output_path=rows_path,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
            existing=rows,
        )
    validate_run_completeness(rows, manifest=manifest, split=args.split, model_ids=model_ids)
    expected_total = expected_request_count(manifest, split=args.split) * len(model_ids)
    if args.expected_total is not None and expected_total != args.expected_total:
        raise ValueError(f"expected-total mismatch: computed={expected_total} declared={args.expected_total}")
    summary = analyze_gate0r(rows, model_order=model_ids, seed=args.seed, draws=args.bootstrap_draws)
    summary.update(
        {
            "manifest_sha256": digest,
            "split": args.split,
            "n_rows": len(rows),
            "expected_rows": expected_total,
            "model_order": model_ids,
        }
    )
    _atomic_json(output_dir / "summary.json", summary)
    write_gate0r_report(output_dir / "report.md", summary, manifest_sha=digest)
    print(json.dumps({"validated": True, "rows": len(rows), "status": summary["status"], "selected_model": summary["selected_model"]}))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare = subparsers.add_parser("prepare")
    prepare.add_argument("--output", required=True)
    prepare.add_argument("--seed", type=int, default=20260814)
    prepare.add_argument("--dev", type=int, default=96)
    prepare.add_argument("--discovery", type=int, default=128)
    prepare.add_argument("--confirmation", type=int, default=256)
    prepare.set_defaults(func=command_prepare)

    run = subparsers.add_parser("run")
    run.add_argument("--manifest", required=True)
    run.add_argument("--manifest-sha", required=True)
    run.add_argument("--output-dir", required=True)
    run.add_argument("--model", action="append", required=True, help="MODEL_ID=PATH")
    run.add_argument("--split", default="dev")
    run.add_argument("--batch-size", type=int, default=16)
    run.add_argument("--max-new-tokens", type=int, default=32)
    run.add_argument("--bootstrap-draws", type=int, default=10_000)
    run.add_argument("--seed", type=int, default=20260814)
    run.add_argument("--expected-total", type=int)
    run.set_defaults(func=command_run)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
