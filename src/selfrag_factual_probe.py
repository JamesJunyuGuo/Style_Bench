#!/usr/bin/env python3
"""Behavior-only Self-RAG reflection-token probe on factual evaluation data."""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from src.prepare_selfrag_factual_probe import contains_alias, normalize_text
from src.selfrag_causal_probe import (
    format_prompt,
    parse_choice,
    parse_relevance_decision,
    parse_retrieval_decision,
    read_jsonl,
    validate_special_tokens,
    write_json_atomic,
)


MODEL_ID = "selfrag/selfrag_llama2_7b"
SEED = 20260809
FORCED = (("forced_relevant", "[Relevant]"), ("forced_irrelevant", "[Irrelevant]"))
CONTROL_TOKEN_RE = re.compile(r"\[[^\]]+\]|</?paragraph>|</s>", re.IGNORECASE)


def build_requests(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    requests: list[dict[str, Any]] = []
    for item in manifest["items"]:
        base = {
            "problem_id": item["problem_id"],
            "dataset": item["dataset"],
            "answers": item["answers"],
            "metric": item["metric"],
        }
        requests.append(
            {
                **base,
                "request_id": f"{item['problem_id']}::no_passage_natural",
                "condition": "no_passage_natural",
                "context_role": None,
                "context_rank": None,
                "forced_token": None,
                "prompt": format_prompt(item["instruction"]),
            }
        )
        for context in item["contexts"]:
            role = context["role"]
            common = {
                **base,
                "context_role": role,
                "context_rank": context["rank"],
                "context_sha256": context["paragraph_sha256"],
                "gold_alias_present": context["gold_alias_present"],
            }
            requests.append(
                {
                    **common,
                    "request_id": f"{item['problem_id']}::{role}_natural",
                    "condition": f"{role}_natural",
                    "forced_token": None,
                    "prompt": format_prompt(item["instruction"], context["paragraph"]),
                }
            )
            for suffix, token in FORCED:
                requests.append(
                    {
                        **common,
                        "request_id": f"{item['problem_id']}::{role}_{suffix}",
                        "condition": f"{role}_{suffix}",
                        "forced_token": token,
                        "prompt": format_prompt(item["instruction"], context["paragraph"], token),
                    }
                )
    if len({row["request_id"] for row in requests}) != len(requests):
        raise AssertionError("duplicate request IDs")
    return requests


def generate(
    *,
    manifest_path: Path,
    output_path: Path,
    model_id: str,
    download_dir: Path,
    max_tokens: int,
    batch_size: int,
    gpu_memory_utilization: float,
) -> None:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    manifest = json.loads(manifest_path.read_text())
    requests = build_requests(manifest)
    expected = {row["request_id"] for row in requests}
    existing = read_jsonl(output_path)
    counts = Counter(row["request_id"] for row in existing)
    if any(count != 1 for count in counts.values()):
        raise RuntimeError("cached output contains duplicate request IDs")
    if set(counts) - expected:
        raise RuntimeError("cached output contains request IDs outside the manifest")

    tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir=download_dir)
    token_ids = validate_special_tokens(tokenizer)
    print(json.dumps({"model_id": model_id, "reflection_token_ids": token_ids}))
    pending = [row for row in requests if row["request_id"] not in counts]
    if not pending:
        print(json.dumps({"status": "already_complete", "rows": len(existing)}))
        return

    llm = LLM(
        model=model_id,
        download_dir=str(download_dir),
        dtype="half",
        tensor_parallel_size=1,
        max_model_len=2048,
        gpu_memory_utilization=gpu_memory_utilization,
        enable_prefix_caching=True,
        trust_remote_code=False,
    )
    params = SamplingParams(
        temperature=0.0,
        top_p=1.0,
        max_tokens=max_tokens,
        skip_special_tokens=False,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(pending), batch_size):
        batch = pending[start : start + batch_size]
        outputs = llm.generate([row["prompt"] for row in batch], params)
        with output_path.open("a") as handle:
            for row, output in zip(batch, outputs):
                candidate = output.outputs[0]
                handle.write(
                    json.dumps(
                        {
                            **row,
                            "model_id": model_id,
                            "text": candidate.text,
                            "token_count": len(candidate.token_ids),
                            "finish_reason": candidate.finish_reason,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            handle.flush()
        print(json.dumps({"completed": start + len(batch), "pending_total": len(pending)}))


def cleaned_answer(text: str) -> str:
    return " ".join(CONTROL_TOKEN_RE.sub(" ", text).split())


def score_completion(row: dict[str, Any]) -> bool | None:
    cleaned = cleaned_answer(row["text"])
    if not cleaned:
        return None
    if row["metric"] == "alias_match":
        return contains_alias(cleaned, [normalize_text(answer) for answer in row["answers"]])
    if row["metric"] == "binary_accuracy":
        normalized = normalize_text(cleaned)
        if "supports" in normalized.split():
            prediction = "true"
        elif "refutes" in normalized.split():
            prediction = "false"
        else:
            matches = re.findall(r"\b(true|false)\b", normalized)
            if not matches:
                return None
            prediction = matches[0]
        return prediction in {normalize_text(answer) for answer in row["answers"]}
    if row["metric"] == "choice_accuracy":
        parsed = parse_choice(cleaned)
        if parsed is None:
            return None
        return "ABCD"[parsed] in {str(answer).upper() for answer in row["answers"]}
    raise ValueError(row["metric"])


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def quantile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    weight = position - low
    return ordered[low] * (1 - weight) + ordered[high] * weight


def bootstrap_metrics(
    effects: list[dict[str, float]], draws: int, seed: int
) -> dict[str, list[float]]:
    rng = random.Random(seed)
    names = sorted(effects[0])
    sampled: dict[str, list[float]] = {name: [] for name in names}
    n = len(effects)
    for _ in range(draws):
        sample = [effects[rng.randrange(n)] for _ in range(n)]
        for name in names:
            sampled[name].append(mean([row[name] for row in sample]))
    return {
        name: [quantile(values, 0.025), quantile(values, 0.975)]
        for name, values in sampled.items()
    }


def _correct(row: dict[str, Any]) -> float:
    return float(row["correct"] is True)


def paired_effects(
    by_problem: dict[str, dict[str, dict[str, Any]]], dataset: str
) -> tuple[list[dict[str, float]], dict[str, str]]:
    if dataset == "popqa":
        role_a, role_b = "answer_present", "answer_absent"
    else:
        role_a, role_b = "rank_1", "rank_5"
    effects: list[dict[str, float]] = []
    for problem_id, rows in sorted(by_problem.items()):
        if next(iter(rows.values()))["dataset"] != dataset:
            continue
        delta_a = _correct(rows[f"{role_a}_forced_relevant"]) - _correct(
            rows[f"{role_a}_forced_irrelevant"]
        )
        delta_b = _correct(rows[f"{role_b}_forced_relevant"]) - _correct(
            rows[f"{role_b}_forced_irrelevant"]
        )
        natural_a = float(rows[f"{role_a}_natural"]["relevance_decision"] == "relevant")
        natural_b = float(rows[f"{role_b}_natural"]["relevance_decision"] == "relevant")
        effects.append(
            {
                "delta_primary_context": delta_a,
                "delta_contrast_context": delta_b,
                "causal_interaction": delta_a - delta_b,
                "natural_relevance_separation": natural_a - natural_b,
            }
        )
    return effects, {"primary_context": role_a, "contrast_context": role_b}


def analyze(
    *, manifest_path: Path, generations_path: Path, output_dir: Path, draws: int
) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text())
    expected_requests = build_requests(manifest)
    expected = {row["request_id"] for row in expected_requests}
    rows = read_jsonl(generations_path)
    counts = Counter(row["request_id"] for row in rows)
    if set(counts) != expected or any(count != 1 for count in counts.values()):
        raise RuntimeError(
            f"generation validation failed: missing={len(expected-set(counts))}, "
            f"extra={len(set(counts)-expected)}, nonunique={sum(c != 1 for c in counts.values())}"
        )

    by_problem: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    by_dataset_condition: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        row["correct"] = score_completion(row)
        row["relevance_decision"] = parse_relevance_decision(row["text"])
        row["retrieval_decision"] = parse_retrieval_decision(row["text"])
        by_problem[row["problem_id"]][row["condition"]] = row
        by_dataset_condition[(row["dataset"], row["condition"])].append(row)

    condition_summary: dict[str, Any] = {}
    for (dataset, condition), group in sorted(by_dataset_condition.items()):
        condition_summary.setdefault(dataset, {})[condition] = {
            "n": len(group),
            "parse_rate": mean([row["correct"] is not None for row in group]),
            "accuracy": mean([row["correct"] is True for row in group]),
            "length_cap_rate": mean([row["finish_reason"] == "length" for row in group]),
            "natural_relevance_decisions": dict(
                Counter(str(row["relevance_decision"]) for row in group)
            ),
        }

    dataset_effects: dict[str, Any] = {}
    for dataset in ("popqa", "pubhealth", "arc_challenge"):
        effects, roles = paired_effects(by_problem, dataset)
        point = {name: mean([row[name] for row in effects]) for name in effects[0]}
        ci = bootstrap_metrics(effects, draws, SEED)
        dataset_effects[dataset] = {
            "n": len(effects),
            "roles": roles,
            "point_estimates": point,
            "bootstrap_ci95": ci,
        }

    popqa = dataset_effects["popqa"]
    popqa_parse_rates = [
        stats["parse_rate"]
        for condition, stats in condition_summary["popqa"].items()
        if condition.endswith("forced_relevant") or condition.endswith("forced_irrelevant")
    ]
    primary_delta = popqa["point_estimates"]["delta_primary_context"]
    primary_ci = popqa["bootstrap_ci95"]["delta_primary_context"]
    interaction = popqa["point_estimates"]["causal_interaction"]
    interaction_ci = popqa["bootstrap_ci95"]["causal_interaction"]
    gate = {
        "minimum_primary_effect": 0.10,
        "minimum_forced_condition_parse_rate": 0.95,
        "observed_minimum_forced_condition_parse_rate": min(popqa_parse_rates),
        "primary_effect_pass": primary_delta >= 0.10 and primary_ci[0] > 0,
        "specificity_interaction_pass": interaction > 0 and interaction_ci[0] > 0,
    }
    gate["pass"] = (
        gate["observed_minimum_forced_condition_parse_rate"] >= 0.95
        and gate["primary_effect_pass"]
        and gate["specificity_interaction_pass"]
    )
    summary = {
        "schema_version": 2,
        "model_id": manifest["model_id"],
        "manifest_seed": manifest["seed"],
        "manifest_expected_generations": manifest["n_expected_generations"],
        "n_generations": len(rows),
        "bootstrap_draws": draws,
        "condition_summary": condition_summary,
        "dataset_effects": dataset_effects,
        "popqa_behavioral_gate": gate,
        "hidden_probe_authorized": bool(gate["pass"]),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json_atomic(output_dir / "summary.json", summary)
    lines = [
        "# Self-RAG factual causal-token probe",
        "",
        f"- Model: `{summary['model_id']}`",
        f"- Validated generations: {len(rows)}",
        f"- PopQA behavioral gate: **{gate['pass']}**",
        f"- Hidden probe authorized: **{summary['hidden_probe_authorized']}**",
        "",
        "## Dataset-specific paired effects",
        "",
        "Effects are forced `[Relevant]` minus forced `[Irrelevant]`; datasets are not averaged.",
        "",
    ]
    for dataset, result in dataset_effects.items():
        lines.append(f"### {dataset}")
        lines.append("")
        for name, value in result["point_estimates"].items():
            ci = result["bootstrap_ci95"][name]
            lines.append(f"- `{name}`: {100*value:.2f} pp, 95% CI [{100*ci[0]:.2f}, {100*ci[1]:.2f}]")
        lines.append("")
    lines.extend(
        [
            "## Gate",
            "",
            f"- Minimum PopQA forced-condition parse rate: {gate['observed_minimum_forced_condition_parse_rate']:.2%}",
            f"- Primary answer-present effect >=10 pp with positive CI lower bound: {gate['primary_effect_pass']}",
            f"- Answer-present minus answer-absent interaction positive with positive CI lower bound: {gate['specificity_interaction_pass']}",
        ]
    )
    (output_dir / "report.md").write_text("\n".join(lines) + "\n")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    generate_parser = subparsers.add_parser("generate")
    generate_parser.add_argument("--manifest", type=Path, required=True)
    generate_parser.add_argument("--output", type=Path, required=True)
    generate_parser.add_argument("--model-id", default=MODEL_ID)
    generate_parser.add_argument("--download-dir", type=Path, required=True)
    generate_parser.add_argument("--max-tokens", type=int, default=100)
    generate_parser.add_argument("--batch-size", type=int, default=128)
    generate_parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    analyze_parser = subparsers.add_parser("analyze")
    analyze_parser.add_argument("--manifest", type=Path, required=True)
    analyze_parser.add_argument("--generations", type=Path, required=True)
    analyze_parser.add_argument("--output-dir", type=Path, required=True)
    analyze_parser.add_argument("--bootstrap-draws", type=int, default=10_000)
    return parser.parse_args()


def main() -> None:
    arguments = parse_args()
    if arguments.command == "generate":
        generate(
            manifest_path=arguments.manifest,
            output_path=arguments.output,
            model_id=arguments.model_id,
            download_dir=arguments.download_dir,
            max_tokens=arguments.max_tokens,
            batch_size=arguments.batch_size,
            gpu_memory_utilization=arguments.gpu_memory_utilization,
        )
    else:
        result = analyze(
            manifest_path=arguments.manifest,
            generations_path=arguments.generations,
            output_dir=arguments.output_dir,
            draws=arguments.bootstrap_draws,
        )
        print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
