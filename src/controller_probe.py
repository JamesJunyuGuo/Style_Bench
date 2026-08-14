"""CLI, behavioral runner, and statistical gates for the controller probe."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Iterable, Mapping, Sequence

from src.controller_probe_tasks import SYMBOLS, build_manifest, manifest_sha256, render_prompt, validate_manifest, write_manifest


def parse_answer(text: str, *, alphabet: Sequence[str], length: int) -> tuple[str, ...] | None:
    stripped = text.strip()
    match = re.fullmatch(r"(?:ANSWER:\s*)?([A-Za-z](?:\s+[A-Za-z])*)", stripped)
    if match is None:
        return None
    tokens = tuple(match.group(1).split())
    if len(tokens) != length or any(token not in alphabet for token in tokens):
        return None
    return tokens


def cluster_bootstrap_ci(
    rows: Sequence[Mapping[str, float | str]],
    *,
    value_key: str,
    cluster_key: str = "pair_id",
    seed: int,
    draws: int = 10_000,
) -> dict[str, float]:
    if draws <= 0:
        raise ValueError("draws must be positive")
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        grouped[str(row[cluster_key])].append(float(row[value_key]))
    if not grouped:
        raise ValueError("bootstrap requires at least one cluster")
    cluster_values = [mean(values) for values in grouped.values()]
    rng = random.Random(seed)
    samples = []
    for _ in range(draws):
        samples.append(mean(rng.choice(cluster_values) for _ in cluster_values))
    samples.sort()
    low_index = max(0, int(0.025 * draws))
    high_index = min(draws - 1, int(0.975 * draws))
    return {
        "estimate": mean(cluster_values),
        "ci_low": samples[low_index],
        "ci_high": samples[high_index],
        "n_clusters": float(len(cluster_values)),
    }


def request_key(row: Mapping[str, object]) -> str:
    fields = ("model_id", "item_id", "side", "serialization", "demonstration_order", "stage", "intervention")
    return "|".join(str(row[field]) for field in fields)


def analyze_gate0(rows: Sequence[Mapping[str, object]], *, seed: int, draws: int = 10_000) -> dict:
    grouped: dict[str, list[Mapping[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[f"{row['task']}/{row['condition']}"] .append(row)
    cells = {}
    eligible = []
    for cell, cell_rows in sorted(grouped.items()):
        parse_rate = mean(float(bool(row["parsed"])) for row in cell_rows)
        exact_accuracy = mean(float(row["exact"]) for row in cell_rows)
        margins = [
            {"pair_id": str(row["pair_id"]), "margin": float(row["exact"]) - float(row["chance"])}
            for row in cell_rows
        ]
        interval = cluster_bootstrap_ci(margins, value_key="margin", seed=seed, draws=draws)
        metrics = {
            "parse_rate": parse_rate,
            "exact_accuracy": exact_accuracy,
            "chance_margin": interval["estimate"],
            "chance_margin_ci_low": interval["ci_low"],
            "chance_margin_ci_high": interval["ci_high"],
            "n_rows": len(cell_rows),
            "n_pairs": int(interval["n_clusters"]),
        }
        calibration = cell.startswith("calibration_shift/")
        verdict = gate0(metrics, calibration=calibration)
        cells[cell] = {"metrics": metrics, "gate": verdict}
        if verdict["pass"] and not calibration:
            eligible.append(cell)
    return {"cells": cells, "eligible_complex_cells": eligible, "pass": bool(eligible)}


def _atomic_json(path: Path, value: Mapping) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _load_manifest(path: Path, expected_sha: str | None = None) -> tuple[dict, str]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    validate_manifest(manifest)
    digest = manifest_sha256(manifest)
    if expected_sha is not None and digest != expected_sha:
        raise ValueError(f"manifest SHA mismatch: expected {expected_sha}, found {digest}")
    return manifest, digest


def _chat_prompt(tokenizer, raw_prompt: str) -> str:
    messages = [
        {
            "role": "system",
            "content": "Infer and execute the rule. Reply with exactly ANSWER: followed by space-separated capital symbols and no explanation.",
        },
        {"role": "user", "content": raw_prompt},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def _iter_behavior_requests(manifest: Mapping, *, split: str, model_id: str, cells: set[str] | None = None) -> Iterable[dict]:
    for item in manifest["items"]:
        if item["split"] != split:
            continue
        cell = f"{item['task']}/{item['condition']}"
        if cells is not None and cell not in cells:
            continue
        for side in ("a", "b"):
            for serialization in manifest["serializations"]:
                for order in manifest["demonstration_orders"]:
                    expected_indices = item[f"answer_{side}"]
                    yield {
                        "model_id": model_id,
                        "item_id": item["item_id"],
                        "pair_id": item["pair_id"],
                        "task": item["task"],
                        "condition": item["condition"],
                        "side": side,
                        "serialization": serialization,
                        "demonstration_order": order,
                        "stage": "behavior",
                        "intervention": "none",
                        "raw_prompt": render_prompt(item, side=side, serialization=serialization, demonstration_order=order),
                        "expected": [SYMBOLS[index] for index in expected_indices],
                        "alphabet_size": 4 if item["task"] == "finite_state" else 8,
                    }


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


def answer_prediction_mask(
    *,
    prompt_lengths: Sequence[int],
    full_lengths: Sequence[int],
    padded_length: int,
    device,
):
    import torch

    if len(prompt_lengths) != len(full_lengths):
        raise ValueError("prompt and full lengths differ")
    mask = torch.zeros((len(full_lengths), padded_length - 1), dtype=torch.bool, device=device)
    for row_index, (prompt_length, full_length) in enumerate(zip(prompt_lengths, full_lengths)):
        if not 0 < prompt_length < full_length <= padded_length:
            raise ValueError("invalid prompt/full length")
        left_pad = padded_length - full_length
        start = left_pad + prompt_length - 1
        stop = left_pad + full_length - 1
        mask[row_index, start:stop] = True
    return mask


def should_compute_logprob(*, stage: str, deferred: bool) -> bool:
    return not deferred or stage != "behavior"


def _sequence_logprobs_batch(model, tokenizer, prompts: Sequence[str], expected_rows: Sequence[Sequence[str]]) -> list[float]:
    import torch

    answers = ["ANSWER: " + " ".join(expected) for expected in expected_rows]
    prompt_ids = [tokenizer(prompt, add_special_tokens=False)["input_ids"] for prompt in prompts]
    full_ids = [tokenizer(prompt + answer, add_special_tokens=False)["input_ids"] for prompt, answer in zip(prompts, answers)]
    for prompt_row, full_row in zip(prompt_ids, full_ids):
        if full_row[: len(prompt_row)] != prompt_row:
            raise ValueError("answer serialization does not preserve prompt token prefix")
    encoded = tokenizer(
        [prompt + answer for prompt, answer in zip(prompts, answers)],
        add_special_tokens=False,
        padding=True,
        return_tensors="pt",
    ).to(model.device)
    with torch.inference_mode():
        logits = model(**encoded).logits[:, :-1].float()
    targets = encoded["input_ids"][:, 1:]
    token_logprobs = logits.log_softmax(-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    mask = answer_prediction_mask(
        prompt_lengths=[len(row) for row in prompt_ids],
        full_lengths=[len(row) for row in full_ids],
        padded_length=encoded["input_ids"].shape[1],
        device=model.device,
    )
    return [float(value) for value in (token_logprobs * mask).sum(-1).tolist()]


def run_behavior(
    *,
    manifest: Mapping,
    manifest_sha: str,
    model_id: str,
    model_path: str,
    split: str,
    output_path: Path,
    batch_size: int,
    cells: set[str] | None = None,
    defer_logprob: bool = False,
) -> list[dict]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, use_fast=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    symbol_ids = {symbol: tokenizer.encode(" " + symbol, add_special_tokens=False) for symbol in SYMBOLS}
    if any(len(ids) != 1 for ids in symbol_ids.values()):
        raise ValueError(f"symbols are not single leading-space tokens: {symbol_ids}")
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation="sdpa",
    )
    model.eval()
    existing = _read_jsonl(output_path)
    completed = {request_key(row) for row in existing}
    requests = [row for row in _iter_behavior_requests(manifest, split=split, model_id=model_id, cells=cells) if request_key(row) not in completed]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("a", encoding="utf-8") as output:
        for start in range(0, len(requests), batch_size):
            batch = requests[start : start + batch_size]
            prompts = [_chat_prompt(tokenizer, row["raw_prompt"]) for row in batch]
            encoded = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            with torch.inference_mode():
                generated = model.generate(
                    **encoded,
                    do_sample=False,
                    max_new_tokens=24,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            continuations = generated[:, encoded["input_ids"].shape[1] :]
            texts = tokenizer.batch_decode(continuations, skip_special_tokens=True)
            expected_logprobs = (
                _sequence_logprobs_batch(model, tokenizer, prompts, [row["expected"] for row in batch])
                if should_compute_logprob(stage="behavior", deferred=defer_logprob)
                else [None] * len(batch)
            )
            for request, prompt, text, expected_logprob in zip(batch, prompts, texts, expected_logprobs):
                parsed = parse_answer(text, alphabet=SYMBOLS[: request["alphabet_size"]], length=len(request["expected"]))
                exact = float(parsed == tuple(request["expected"]))
                row = {
                    **{key: value for key, value in request.items() if key != "raw_prompt"},
                    "manifest_sha256": manifest_sha,
                    "model_path": str(Path(model_path).resolve()),
                    "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                    "rendered_prompt": prompt,
                    "completion": text,
                    "parsed": parsed is not None,
                    "parsed_answer": list(parsed) if parsed is not None else None,
                    "exact": exact,
                    "chance": request["alphabet_size"] ** (-len(request["expected"])),
                    "expected_logprob": expected_logprob,
                    "logprob_deferred": expected_logprob is None,
                }
                output.write(json.dumps(row, sort_keys=True) + "\n")
                output.flush()
                existing.append(row)
    del model
    torch.cuda.empty_cache()
    return existing


def _write_gate0_report(path: Path, summary: Mapping, *, model_id: str, manifest_sha: str) -> None:
    lines = [
        "# Controller Probe Gate 0",
        "",
        f"- Model: `{model_id}`",
        f"- Manifest SHA256: `{manifest_sha}`",
        f"- Eligible complex cells: {summary['eligible_complex_cells']}",
        "",
        "| Cell | Parse | Exact | Chance-margin 95% CI | Pass |",
        "|---|---:|---:|---:|:---:|",
    ]
    for cell, result in summary["cells"].items():
        metrics = result["metrics"]
        lines.append(
            f"| {cell} | {metrics['parse_rate']:.3f} | {metrics['exact_accuracy']:.3f} | "
            f"[{metrics['chance_margin_ci_low']:.3f}, {metrics['chance_margin_ci_high']:.3f}] | {result['gate']['pass']} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def command_prepare(args: argparse.Namespace) -> None:
    manifest = build_manifest(
        seed=args.seed,
        sizes={"dev": args.dev, "discovery": args.discovery, "confirmation": args.confirmation},
    )
    digest = write_manifest(Path(args.output), manifest)
    print(json.dumps({"manifest": args.output, "sha256": digest, "n_items": len(manifest["items"])}))


def command_gate0(args: argparse.Namespace) -> None:
    manifest, digest = _load_manifest(Path(args.manifest), args.manifest_sha)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    primary_rows_path = output_dir / "rows.jsonl"
    all_rows = run_behavior(
        manifest=manifest,
        manifest_sha=digest,
        model_id=args.primary_model_id,
        model_path=args.primary_model_path,
        split="dev",
        output_path=primary_rows_path,
        batch_size=args.batch_size,
        defer_logprob=args.defer_logprob,
    )
    primary_rows = [row for row in all_rows if row["model_id"] == args.primary_model_id and row["stage"] == "behavior"]
    primary_summary = analyze_gate0(primary_rows, seed=args.seed, draws=args.bootstrap_draws)
    summaries = {args.primary_model_id: primary_summary}
    selected_model = args.primary_model_id if primary_summary["pass"] else None
    if selected_model is None:
        all_rows = run_behavior(
            manifest=manifest,
            manifest_sha=digest,
            model_id=args.fallback_model_id,
            model_path=args.fallback_model_path,
            split="dev",
            output_path=primary_rows_path,
            batch_size=args.batch_size,
            defer_logprob=args.defer_logprob,
        )
        fallback_rows = [row for row in all_rows if row["model_id"] == args.fallback_model_id and row["stage"] == "behavior"]
        fallback_summary = analyze_gate0(fallback_rows, seed=args.seed, draws=args.bootstrap_draws)
        summaries[args.fallback_model_id] = fallback_summary
        if fallback_summary["pass"]:
            selected_model = args.fallback_model_id
    result = {
        "manifest_sha256": digest,
        "models": summaries,
        "selected_model": selected_model,
        "status": "gate0_pass" if selected_model else "no_behavioral_substrate",
        "hidden_analysis_authorized": selected_model is not None,
    }
    _atomic_json(output_dir / "gate0_summary.json", result)
    selected_summary = summaries[selected_model] if selected_model else summaries[list(summaries)[-1]]
    _write_gate0_report(output_dir / "gate0_report.md", selected_summary, model_id=selected_model or list(summaries)[-1], manifest_sha=digest)
    print(json.dumps(result, sort_keys=True))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare = subparsers.add_parser("prepare")
    prepare.add_argument("--output", required=True)
    prepare.add_argument("--seed", type=int, default=20260813)
    prepare.add_argument("--dev", type=int, default=96)
    prepare.add_argument("--discovery", type=int, default=128)
    prepare.add_argument("--confirmation", type=int, default=256)
    prepare.set_defaults(func=command_prepare)

    gate = subparsers.add_parser("gate0")
    gate.add_argument("--manifest", required=True)
    gate.add_argument("--manifest-sha", required=True)
    gate.add_argument("--output-dir", required=True)
    gate.add_argument("--primary-model-id", default="Qwen/Qwen2.5-0.5B-Instruct")
    gate.add_argument("--primary-model-path", required=True)
    gate.add_argument("--fallback-model-id", default="Qwen/Qwen2.5-1.5B-Instruct")
    gate.add_argument("--fallback-model-path", required=True)
    gate.add_argument("--batch-size", type=int, default=32)
    gate.add_argument("--seed", type=int, default=20260813)
    gate.add_argument("--bootstrap-draws", type=int, default=10_000)
    gate.add_argument("--defer-logprob", action="store_true")
    gate.set_defaults(func=command_gate0)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


def gate0(metrics: Mapping[str, float], *, calibration: bool) -> dict:
    exact_threshold = 0.80 if calibration else 0.60
    checks = {
        "parse_rate": metrics["parse_rate"] >= 0.95,
        "exact_accuracy": metrics["exact_accuracy"] >= exact_threshold,
        "chance_margin_ci": metrics["chance_margin_ci_low"] >= 0.20,
    }
    return {"pass": all(checks.values()), "checks": checks}


def gate1(metrics: Mapping[str, float]) -> dict:
    checks = {
        "flip_gain": metrics["flip_gain"] >= 0.20 and metrics["flip_gain_ci_low"] > 0.0,
        "logprob": metrics["logprob_ci_low"] > 0.0,
        "invalid": metrics["invalid_increase"] < 0.05,
        "necessity": metrics["necessity_drop"] >= 0.10 and metrics["necessity_drop_ci_low"] > 0.0,
    }
    return {"pass": all(checks.values()), "checks": checks}


def gate2(metrics: Mapping[str, float]) -> dict:
    within = metrics["within_effect"]
    checks = {
        "cross_query": within > 0 and metrics["cross_query_effect"] >= 0.5 * within and metrics["cross_query_ci_low"] > 0,
        "cross_format": within > 0 and metrics["cross_format_effect"] >= 0.5 * within and metrics["cross_format_ci_low"] > 0,
    }
    return {"pass": all(checks.values()), "checks": checks}


if __name__ == "__main__":
    main()
