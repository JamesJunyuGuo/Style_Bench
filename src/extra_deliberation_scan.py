#!/usr/bin/env python3
"""Causal scan of where extra semantic deliberation helps an untrained student."""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import os
import random
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from statistics import mean, median
from typing import Any, Iterable

import numpy as np

from src.math_utils import grade_math_output_worker, initialize_math_grader_worker
from src.stage1_smoke import split_and_merge_steps


LEVELS = tuple(f"Level {index}" for index in range(1, 6))
ANCHOR_OUTCOMES = ("correct", "wrong")
REVIEW_INSTRUCTION = (
    "Before continuing the solution, use one short extra scratchpad to inspect the "
    "reasoning so far. Check calculations and assumptions, identify a possible error, "
    "and consider an alternative next step. Do not give the final answer in this "
    "scratchpad."
)
CONTINUE_INSTRUCTION = (
    "Continue solving the original problem from the partial solution above. Do not "
    "restart. Show the remaining reasoning and end with a boxed final answer."
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl_atomic(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(temporary, path)


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def eligible_boundaries(trace: str) -> list[dict[str, Any]]:
    """Return merged-step boundaries before the answer-bearing or final step."""
    steps, spans, _, raw_count, merged_count = split_and_merge_steps(trace)
    boundaries: list[dict[str, Any]] = []
    for step_index, (step, span) in enumerate(zip(steps, spans)):
        if step_index >= len(steps) - 1:
            break
        prefix = trace[: span[1]].strip()
        if r"\boxed" in prefix or r"\fbox" in prefix:
            break
        boundaries.append(
            {
                "boundary_index": step_index,
                "step_text": step,
                "step_char_span": span,
                "prefix": prefix,
                "relative_depth": (step_index + 1) / len(steps),
                "merged_step_count": len(steps),
                "raw_step_count": raw_count,
                "merged_fragment_count": merged_count,
            }
        )
    return boundaries


def select_stratified_anchors(
    rows: list[dict[str, Any]], *, per_stratum: int, seed: int
) -> list[dict[str, Any]]:
    """Select exact level/outcome strata independent of input ordering."""
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row.get("sample_index") != 0:
            continue
        level = row.get("level")
        outcome = row.get("outcome")
        if level not in LEVELS or outcome not in ANCHOR_OUTCOMES or row.get("truncated"):
            continue
        boundaries = eligible_boundaries(row["generation_without_pauses"])
        if not boundaries:
            continue
        grouped[(level, outcome)].append(
            {
                "problem_id": row["problem_id"],
                "source_index": row.get("source_index"),
                "level": level,
                "subject": row.get("subject"),
                "anchor_outcome": outcome,
                "anchor_run_seed": row.get("run_seed"),
                "anchor_sample_index": row["sample_index"],
                "question": row["question"],
                "gold_answer": row["gold_answer"],
                "anchor_generation": row["generation_without_pauses"],
                "boundaries": boundaries,
            }
        )

    rng = random.Random(seed)
    selected: list[dict[str, Any]] = []
    for level in LEVELS:
        for outcome in ANCHOR_OUTCOMES:
            key = (level, outcome)
            candidates = sorted(grouped[key], key=lambda row: row["problem_id"])
            if len(candidates) < per_stratum:
                raise ValueError(
                    f"stratum {level}/{outcome} has {len(candidates)} eligible anchors; "
                    f"need {per_stratum}"
                )
            selected.extend(rng.sample(candidates, per_stratum))
    return sorted(
        selected,
        key=lambda row: (LEVELS.index(row["level"]), ANCHOR_OUTCOMES.index(row["anchor_outcome"]), row["problem_id"]),
    )


def build_control_messages(question: str, prefix: str) -> list[dict[str, str]]:
    return [
        {"role": "user", "content": question},
        {"role": "assistant", "content": prefix},
        {"role": "user", "content": CONTINUE_INSTRUCTION},
    ]


def build_treatment_review_messages(question: str, prefix: str) -> list[dict[str, str]]:
    return [
        {"role": "user", "content": question},
        {"role": "assistant", "content": prefix},
        {"role": "user", "content": REVIEW_INSTRUCTION},
    ]


def build_treatment_continuation_messages(
    question: str, prefix: str, review: str
) -> list[dict[str, str]]:
    return [
        {"role": "user", "content": question},
        {"role": "assistant", "content": prefix},
        {"role": "user", "content": REVIEW_INSTRUCTION},
        {"role": "assistant", "content": review},
        {"role": "user", "content": CONTINUE_INSTRUCTION},
    ]


def flatten_requests(anchors: list[dict[str, Any]]) -> list[dict[str, Any]]:
    requests: list[dict[str, Any]] = []
    for anchor in anchors:
        for boundary in anchor["boundaries"]:
            request_id = f"{anchor['problem_id']}::b{boundary['boundary_index']:03d}"
            requests.append(
                {
                    "request_id": request_id,
                    "problem_id": anchor["problem_id"],
                    "level": anchor["level"],
                    "subject": anchor.get("subject"),
                    "anchor_outcome": anchor["anchor_outcome"],
                    "question": anchor["question"],
                    "gold_answer": anchor["gold_answer"],
                    **boundary,
                }
            )
    request_ids = [row["request_id"] for row in requests]
    if len(request_ids) != len(set(request_ids)):
        raise ValueError("request IDs are not unique")
    return requests


def macro_stratified_effect(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Average deltas within problem, then within strata, then across strata."""
    if not rows:
        raise ValueError("cannot aggregate zero paired rows")
    values_by_problem: dict[str, list[float]] = defaultdict(list)
    stratum_by_problem: dict[str, str] = {}
    for row in rows:
        problem_id = row["problem_id"]
        stratum = f"{row['level']}|{row['anchor_outcome']}"
        if problem_id in stratum_by_problem and stratum_by_problem[problem_id] != stratum:
            raise ValueError(f"problem {problem_id} appears in multiple strata")
        stratum_by_problem[problem_id] = stratum
        values_by_problem[problem_id].append(float(row["delta"]))
    problem_effects = {
        problem_id: mean(values) for problem_id, values in sorted(values_by_problem.items())
    }
    by_stratum: dict[str, list[float]] = defaultdict(list)
    for problem_id, effect in problem_effects.items():
        by_stratum[stratum_by_problem[problem_id]].append(effect)
    stratum_effects = {
        stratum: mean(values) for stratum, values in sorted(by_stratum.items())
    }
    return {
        "problem_effects": problem_effects,
        "problem_strata": dict(sorted(stratum_by_problem.items())),
        "stratum_effects": stratum_effects,
        "macro_effect": mean(stratum_effects.values()),
    }


def stratified_problem_bootstrap(
    aggregate: dict[str, Any], *, replicates: int, seed: int
) -> list[float]:
    by_stratum: dict[str, list[float]] = defaultdict(list)
    for problem_id, effect in aggregate["problem_effects"].items():
        by_stratum[aggregate["problem_strata"][problem_id]].append(effect)
    rng = random.Random(seed)
    draws: list[float] = []
    for _ in range(replicates):
        stratum_draws = []
        for values in by_stratum.values():
            stratum_draws.append(mean(rng.choice(values) for _ in range(len(values))))
        draws.append(mean(stratum_draws))
    return draws


def prepare_manifest(
    *, input_path: Path, output_path: Path, summary_path: Path, per_stratum: int, seed: int
) -> dict[str, Any]:
    anchors = select_stratified_anchors(read_jsonl(input_path), per_stratum=per_stratum, seed=seed)
    write_jsonl_atomic(output_path, anchors)
    requests = flatten_requests(anchors)
    boundary_counts = [len(row["boundaries"]) for row in anchors]
    stratum_counts: dict[str, int] = defaultdict(int)
    for row in anchors:
        stratum_counts[f"{row['level']}|{row['anchor_outcome']}"] += 1
    summary = {
        "schema_version": 1,
        "input": str(input_path.resolve()),
        "output": str(output_path.resolve()),
        "output_sha256": file_sha256(output_path),
        "selection_seed": seed,
        "per_stratum": per_stratum,
        "anchor_count": len(anchors),
        "stratum_counts": dict(sorted(stratum_counts.items())),
        "request_count_per_seed": len(requests),
        "paired_seed_count": 3,
        "total_continuation_generations": len(requests) * 3 * 2,
        "total_deliberation_generations": len(requests) * 3,
        "boundary_count": {
            "min": min(boundary_counts),
            "median": median(boundary_counts),
            "mean": mean(boundary_counts),
            "max": max(boundary_counts),
            "sum": sum(boundary_counts),
        },
    }
    write_json_atomic(summary_path, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


def _validated_stage(path: Path, request_ids: set[str], seed: int) -> list[dict[str, Any]] | None:
    if not path.exists():
        return None
    rows = read_jsonl(path)
    observed = {row["request_id"] for row in rows}
    if len(rows) != len(request_ids) or observed != request_ids:
        raise ValueError(f"incomplete or mismatched resumable stage: {path}")
    if any(row["run_seed"] != seed for row in rows):
        raise ValueError(f"seed mismatch in {path}")
    return rows


def _render(tokenizer, messages: list[dict[str, str]]) -> str:
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if "<pause>" in prompt:
        raise ValueError("constructed prompt contains forbidden <pause>")
    return prompt


def _generate_stage(llm, prompts: list[str], sampling_params, metadata: list[dict[str, Any]], seed: int):
    outputs = llm.generate(prompts, sampling_params, use_tqdm=True)
    if len(outputs) != len(metadata):
        raise RuntimeError("vLLM output count mismatch")
    rows = []
    for meta, output in zip(metadata, outputs):
        candidate = output.outputs[0]
        text = candidate.text
        rows.append(
            {
                **meta,
                "run_seed": seed,
                "text": text,
                "generated_token_count": len(candidate.token_ids),
                "finish_reason": candidate.finish_reason,
                "pause_string_count": text.count("<pause>"),
            }
        )
    return rows


def run_scan(
    *,
    model_path: Path,
    manifest_path: Path,
    output_dir: Path,
    seeds: list[int],
    temperature: float,
    top_p: float,
    review_max_tokens: int,
    continuation_max_tokens: int,
    max_model_len: int,
    gpu_memory_utilization: float,
) -> None:
    if not model_path.exists():
        raise FileNotFoundError(model_path)
    anchors = read_jsonl(manifest_path)
    requests = flatten_requests(anchors)
    request_ids = {row["request_id"] for row in requests}
    output_dir.mkdir(parents=True, exist_ok=True)

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    review_prompts = [
        _render(tokenizer, build_treatment_review_messages(row["question"], row["prefix"]))
        for row in requests
    ]
    control_prompts = [
        _render(tokenizer, build_control_messages(row["question"], row["prefix"]))
        for row in requests
    ]
    max_review_prompt = max(len(tokenizer(prompt, add_special_tokens=False)["input_ids"]) for prompt in review_prompts)
    max_control_prompt = max(len(tokenizer(prompt, add_special_tokens=False)["input_ids"]) for prompt in control_prompts)
    if max_review_prompt + review_max_tokens > max_model_len:
        raise ValueError("review request exceeds max_model_len")
    if max_control_prompt + continuation_max_tokens > max_model_len:
        raise ValueError("control request exceeds max_model_len")

    llm = LLM(
        model=str(model_path.resolve()),
        tensor_parallel_size=1,
        dtype="bfloat16",
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_memory_utilization,
        enable_prefix_caching=True,
        trust_remote_code=False,
    )
    base_metadata = [
        {key: row[key] for key in (
            "request_id", "problem_id", "level", "subject", "anchor_outcome",
            "question", "gold_answer", "boundary_index", "step_text", "prefix",
            "relative_depth", "merged_step_count"
        )}
        for row in requests
    ]
    for seed in seeds:
        review_path = output_dir / f"reviews_seed_{seed}.jsonl"
        control_path = output_dir / f"control_seed_{seed}.jsonl"
        treatment_path = output_dir / f"treatment_seed_{seed}.jsonl"
        reviews = _validated_stage(review_path, request_ids, seed)
        if reviews is None:
            params = SamplingParams(
                temperature=temperature, top_p=top_p, max_tokens=review_max_tokens, seed=seed
            )
            reviews = _generate_stage(llm, review_prompts, params, base_metadata, seed)
            write_jsonl_atomic(review_path, reviews)
        controls = _validated_stage(control_path, request_ids, seed)
        if controls is None:
            params = SamplingParams(
                temperature=temperature,
                top_p=top_p,
                max_tokens=continuation_max_tokens,
                seed=seed,
            )
            controls = _generate_stage(llm, control_prompts, params, base_metadata, seed)
            write_jsonl_atomic(control_path, controls)
        treatments = _validated_stage(treatment_path, request_ids, seed)
        if treatments is None:
            reviews_by_id = {row["request_id"]: row for row in reviews}
            treatment_prompts = [
                _render(
                    tokenizer,
                    build_treatment_continuation_messages(
                        row["question"], row["prefix"], reviews_by_id[row["request_id"]]["text"]
                    ),
                )
                for row in requests
            ]
            max_treatment_prompt = max(
                len(tokenizer(prompt, add_special_tokens=False)["input_ids"])
                for prompt in treatment_prompts
            )
            if max_treatment_prompt + continuation_max_tokens > max_model_len:
                raise ValueError("treatment request exceeds max_model_len")
            params = SamplingParams(
                temperature=temperature,
                top_p=top_p,
                max_tokens=continuation_max_tokens,
                seed=seed,
            )
            treatments = _generate_stage(llm, treatment_prompts, params, base_metadata, seed)
            write_jsonl_atomic(treatment_path, treatments)
        print(
            json.dumps(
                {
                    "seed_complete": seed,
                    "requests": len(request_ids),
                    "review": str(review_path),
                    "control": str(control_path),
                    "treatment": str(treatment_path),
                }
            ),
            flush=True,
        )


def _grade_records(tasks: list[tuple[str, str]], workers: int) -> list[dict[str, Any]]:
    results: list[dict[str, Any] | None] = [None] * len(tasks)
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=context,
        initializer=initialize_math_grader_worker,
    ) as executor:
        futures = {
            executor.submit(grade_math_output_worker, text, gold): index
            for index, (text, gold) in enumerate(tasks)
        }
        for future in as_completed(futures):
            results[futures[future]] = future.result()
    if any(result is None for result in results):
        raise RuntimeError("missing grading result")
    return [result for result in results if result is not None]


def _outcome(grade: dict[str, Any], finish_reason: str | None) -> str:
    if finish_reason == "length":
        return "truncated"
    if grade["is_correct"]:
        return "correct"
    if not grade["parsed"]:
        return "unparseable"
    return "wrong"


def analyze_scan(
    *, output_dir: Path, seeds: list[int], report_json: Path, report_md: Path, workers: int,
    bootstrap_replicates: int, bootstrap_seed: int
) -> dict[str, Any]:
    pairs = []
    for seed in seeds:
        reviews = {row["request_id"]: row for row in read_jsonl(output_dir / f"reviews_seed_{seed}.jsonl")}
        controls = {row["request_id"]: row for row in read_jsonl(output_dir / f"control_seed_{seed}.jsonl")}
        treatments = {row["request_id"]: row for row in read_jsonl(output_dir / f"treatment_seed_{seed}.jsonl")}
        if set(reviews) != set(controls) or set(controls) != set(treatments):
            raise ValueError(f"paired request mismatch for seed {seed}")
        for request_id in sorted(controls):
            control = controls[request_id]
            treatment = treatments[request_id]
            pairs.append(
                {
                    **{key: control[key] for key in (
                        "request_id", "problem_id", "level", "subject", "anchor_outcome",
                        "question", "gold_answer", "boundary_index", "step_text", "prefix",
                        "relative_depth", "merged_step_count"
                    )},
                    "run_seed": seed,
                    "review_text": reviews[request_id]["text"],
                    "review_token_count": reviews[request_id]["generated_token_count"],
                    "review_finish_reason": reviews[request_id]["finish_reason"],
                    "control_text": control["text"],
                    "control_token_count": control["generated_token_count"],
                    "control_finish_reason": control["finish_reason"],
                    "treatment_text": treatment["text"],
                    "treatment_token_count": treatment["generated_token_count"],
                    "treatment_finish_reason": treatment["finish_reason"],
                    "pause_string_count": reviews[request_id]["pause_string_count"]
                    + control["pause_string_count"] + treatment["pause_string_count"],
                }
            )

    tasks = []
    for pair in pairs:
        tasks.extend(
            [
                (pair["control_text"], pair["gold_answer"]),
                (pair["treatment_text"], pair["gold_answer"]),
            ]
        )
    grades = _grade_records(tasks, workers)
    for index, pair in enumerate(pairs):
        control_grade, treatment_grade = grades[2 * index : 2 * index + 2]
        control_outcome = _outcome(control_grade, pair["control_finish_reason"])
        treatment_outcome = _outcome(treatment_grade, pair["treatment_finish_reason"])
        control_correct = control_outcome == "correct"
        treatment_correct = treatment_outcome == "correct"
        pair.update(
            {
                "control_grade": control_grade,
                "treatment_grade": treatment_grade,
                "control_outcome": control_outcome,
                "treatment_outcome": treatment_outcome,
                "control_correct": control_correct,
                "treatment_correct": treatment_correct,
                "delta": int(treatment_correct) - int(control_correct),
                "rescue": (not control_correct) and treatment_correct,
                "harm": control_correct and (not treatment_correct),
            }
        )
    paired_path = output_dir / "graded_pairs.jsonl"
    write_jsonl_atomic(paired_path, pairs)

    aggregate = macro_stratified_effect(pairs)
    draws = stratified_problem_bootstrap(
        aggregate, replicates=bootstrap_replicates, seed=bootstrap_seed
    )
    relative_bins: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for pair in pairs:
        bin_index = min(3, int(pair["relative_depth"] * 4))
        relative_bins[("Q1", "Q2", "Q3", "Q4")[bin_index]].append(pair)
    by_relative_depth = {
        label: {
            "pair_count": len(rows),
            "control_accuracy": mean(row["control_correct"] for row in rows),
            "treatment_accuracy": mean(row["treatment_correct"] for row in rows),
            "paired_delta": mean(row["delta"] for row in rows),
            "rescue_rate": mean(row["rescue"] for row in rows),
            "harm_rate": mean(row["harm"] for row in rows),
        }
        for label, rows in sorted(relative_bins.items())
    }
    summary = {
        "schema_version": 1,
        "paired_seeds": seeds,
        "problem_count": len({row["problem_id"] for row in pairs}),
        "boundary_count": len({row["request_id"] for row in pairs}),
        "pair_count": len(pairs),
        "control_accuracy": mean(row["control_correct"] for row in pairs),
        "treatment_accuracy": mean(row["treatment_correct"] for row in pairs),
        "raw_paired_delta": mean(row["delta"] for row in pairs),
        "macro_stratified_paired_delta": aggregate["macro_effect"],
        "macro_stratified_bootstrap_95_ci": [
            float(np.quantile(draws, 0.025)),
            float(np.quantile(draws, 0.975)),
        ],
        "rescue_count": sum(row["rescue"] for row in pairs),
        "harm_count": sum(row["harm"] for row in pairs),
        "control_truncated": sum(row["control_outcome"] == "truncated" for row in pairs),
        "treatment_truncated": sum(row["treatment_outcome"] == "truncated" for row in pairs),
        "control_unparseable": sum(row["control_outcome"] == "unparseable" for row in pairs),
        "treatment_unparseable": sum(row["treatment_outcome"] == "unparseable" for row in pairs),
        "pause_string_contamination": sum(row["pause_string_count"] for row in pairs),
        "mean_review_tokens": mean(row["review_token_count"] for row in pairs),
        "mean_control_tokens": mean(row["control_token_count"] for row in pairs),
        "mean_treatment_tokens": mean(row["treatment_token_count"] for row in pairs),
        "stratum_effects": aggregate["stratum_effects"],
        "by_relative_depth": by_relative_depth,
        "bootstrap_replicates": bootstrap_replicates,
        "bootstrap_seed": bootstrap_seed,
        "graded_pairs": str(paired_path.resolve()),
    }
    write_json_atomic(report_json, summary)
    lines = [
        "# Extra-deliberation causal scan",
        "",
        "This is a balanced reconnaissance diagnostic, not a population accuracy estimate.",
        "It uses semantic extra deliberation and never injects `<pause>`.",
        "",
        f"- Problems: {summary['problem_count']}",
        f"- Unique boundaries: {summary['boundary_count']}",
        f"- Paired generations: {summary['pair_count']}",
        f"- Control accuracy: {summary['control_accuracy']:.4%}",
        f"- Treatment accuracy: {summary['treatment_accuracy']:.4%}",
        f"- Raw paired delta: {summary['raw_paired_delta']:+.4%}",
        f"- Macro-stratified paired delta: {summary['macro_stratified_paired_delta']:+.4%}",
        f"- Stratified problem-bootstrap 95% CI: [{summary['macro_stratified_bootstrap_95_ci'][0]:+.4%}, {summary['macro_stratified_bootstrap_95_ci'][1]:+.4%}]",
        f"- Rescue / harm: {summary['rescue_count']} / {summary['harm_count']}",
        f"- Truncated control / treatment: {summary['control_truncated']} / {summary['treatment_truncated']}",
        f"- Unparseable control / treatment: {summary['control_unparseable']} / {summary['treatment_unparseable']}",
        f"- `<pause>` string contamination: {summary['pause_string_contamination']}",
        "",
        "## Relative-depth profile",
        "",
        "| Bin | Pairs | Control | Treatment | Paired delta | Rescue | Harm |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, row in by_relative_depth.items():
        lines.append(
            f"| {label} | {row['pair_count']} | {row['control_accuracy']:.2%} | "
            f"{row['treatment_accuracy']:.2%} | {row['paired_delta']:+.2%} | "
            f"{row['rescue_rate']:.2%} | {row['harm_rate']:.2%} |"
        )
    report_md.parent.mkdir(parents=True, exist_ok=True)
    report_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


def parse_seeds(value: str) -> list[int]:
    seeds = [int(item) for item in value.split(",") if item]
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("seeds must be a non-empty unique comma-separated list")
    return seeds


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="phase", required=True)

    prepare = subparsers.add_parser("prepare")
    prepare.add_argument("--input", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--summary", type=Path, required=True)
    prepare.add_argument("--per-stratum", type=int, default=8)
    prepare.add_argument("--seed", type=int, default=20260807)

    run = subparsers.add_parser("run")
    run.add_argument("--model-path", type=Path, required=True)
    run.add_argument("--manifest", type=Path, required=True)
    run.add_argument("--output-dir", type=Path, required=True)
    run.add_argument("--seeds", default="20260802,20260803,20260804")
    run.add_argument("--temperature", type=float, default=0.7)
    run.add_argument("--top-p", type=float, default=1.0)
    run.add_argument("--review-max-tokens", type=int, default=64)
    run.add_argument("--continuation-max-tokens", type=int, default=4096)
    run.add_argument("--max-model-len", type=int, default=8192)
    run.add_argument("--gpu-memory-utilization", type=float, default=0.9)

    analyze = subparsers.add_parser("analyze")
    analyze.add_argument("--output-dir", type=Path, required=True)
    analyze.add_argument("--seeds", default="20260802,20260803,20260804")
    analyze.add_argument("--report-json", type=Path, required=True)
    analyze.add_argument("--report-md", type=Path, required=True)
    analyze.add_argument("--workers", type=int, default=16)
    analyze.add_argument("--bootstrap-replicates", type=int, default=5000)
    analyze.add_argument("--bootstrap-seed", type=int, default=20260807)

    args = parser.parse_args()
    if args.phase == "prepare":
        prepare_manifest(
            input_path=args.input,
            output_path=args.output,
            summary_path=args.summary,
            per_stratum=args.per_stratum,
            seed=args.seed,
        )
    elif args.phase == "run":
        run_scan(
            model_path=args.model_path,
            manifest_path=args.manifest,
            output_dir=args.output_dir,
            seeds=parse_seeds(args.seeds),
            temperature=args.temperature,
            top_p=args.top_p,
            review_max_tokens=args.review_max_tokens,
            continuation_max_tokens=args.continuation_max_tokens,
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
        )
    else:
        analyze_scan(
            output_dir=args.output_dir,
            seeds=parse_seeds(args.seeds),
            report_json=args.report_json,
            report_md=args.report_md,
            workers=args.workers,
            bootstrap_replicates=args.bootstrap_replicates,
            bootstrap_seed=args.bootstrap_seed,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
