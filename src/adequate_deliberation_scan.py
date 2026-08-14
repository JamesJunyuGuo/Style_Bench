#!/usr/bin/env python3
"""Adequate-budget local 1.5B deliberation scan reusing frozen controls."""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

from src.extra_deliberation_scan import (
    CONTINUE_INSTRUCTION,
    _generate_stage,
    _render,
    _validated_stage,
    analyze_scan,
    flatten_requests,
    read_jsonl,
    write_json_atomic,
    write_jsonl_atomic,
)


REVIEW_END_MARKER = "<END_REVIEW>"
STRUCTURED_REVIEW_INSTRUCTION = (
    "Pause before continuing the original solution. Use an extra scratchpad to inspect "
    "only the reasoning written so far. Write the three headings CURRENT SUBGOAL, CHECK, "
    "and NEXT ACTION. Recheck calculations and assumptions, identify a possible error, "
    "and decide the best next step. Do not give or guess the final answer. Keep the note "
    f"self-contained and end it with exactly {REVIEW_END_MARKER}."
)


def build_structured_review_messages(question: str, prefix: str) -> list[dict[str, str]]:
    return [
        {"role": "user", "content": question},
        {"role": "assistant", "content": prefix},
        {"role": "user", "content": STRUCTURED_REVIEW_INSTRUCTION},
    ]


def build_structured_treatment_messages(
    question: str, prefix: str, review: str
) -> list[dict[str, str]]:
    return [
        {"role": "user", "content": question},
        {"role": "assistant", "content": prefix},
        {"role": "user", "content": STRUCTURED_REVIEW_INSTRUCTION},
        {"role": "assistant", "content": review},
        {"role": "user", "content": CONTINUE_INSTRUCTION},
    ]


def generate_adequate_scan(
    *,
    model_path: Path,
    manifest_path: Path,
    control_dir: Path,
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
        _render(
            tokenizer,
            build_structured_review_messages(row["question"], row["prefix"]),
        )
        for row in requests
    ]
    max_review_prompt = max(
        len(tokenizer(prompt, add_special_tokens=False)["input_ids"])
        for prompt in review_prompts
    )
    if max_review_prompt + review_max_tokens > max_model_len:
        raise ValueError("review request exceeds max_model_len")

    for seed in seeds:
        controls = _validated_stage(
            control_dir / f"control_seed_{seed}.jsonl", request_ids, seed
        )
        if controls is None:
            raise FileNotFoundError(f"missing frozen control seed {seed}")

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
        {
            key: row[key]
            for key in (
                "request_id",
                "problem_id",
                "level",
                "subject",
                "anchor_outcome",
                "question",
                "gold_answer",
                "boundary_index",
                "step_text",
                "prefix",
                "relative_depth",
                "merged_step_count",
            )
        }
        for row in requests
    ]
    for seed in seeds:
        review_path = output_dir / f"reviews_seed_{seed}.jsonl"
        treatment_path = output_dir / f"treatment_seed_{seed}.jsonl"
        reviews = _validated_stage(review_path, request_ids, seed)
        if reviews is None:
            params = SamplingParams(
                temperature=temperature,
                top_p=top_p,
                max_tokens=review_max_tokens,
                seed=seed,
            )
            reviews = _generate_stage(llm, review_prompts, params, base_metadata, seed)
            write_jsonl_atomic(review_path, reviews)

        treatments = _validated_stage(treatment_path, request_ids, seed)
        if treatments is None:
            reviews_by_id = {row["request_id"]: row for row in reviews}
            treatment_prompts = [
                _render(
                    tokenizer,
                    build_structured_treatment_messages(
                        row["question"],
                        row["prefix"],
                        reviews_by_id[row["request_id"]]["text"],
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
            treatments = _generate_stage(
                llm, treatment_prompts, params, base_metadata, seed
            )
            write_jsonl_atomic(treatment_path, treatments)
        print(
            json.dumps(
                {
                    "seed_complete": seed,
                    "requests": len(request_ids),
                    "review": str(review_path),
                    "control_reused": str(
                        control_dir / f"control_seed_{seed}.jsonl"
                    ),
                    "treatment": str(treatment_path),
                }
            ),
            flush=True,
        )


def ensure_control_links(output_dir: Path, control_dir: Path, seeds: list[int]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        source = (control_dir / f"control_seed_{seed}.jsonl").resolve()
        target = output_dir / f"control_seed_{seed}.jsonl"
        if not source.is_file():
            raise FileNotFoundError(source)
        if target.is_symlink():
            if target.resolve() != source:
                raise ValueError(f"control link points to wrong source: {target}")
        elif target.exists():
            raise ValueError(f"refusing to replace existing non-link control: {target}")
        else:
            target.symlink_to(source)


def review_quality(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise ValueError("cannot assess zero reviews")
    marker_rate = mean(REVIEW_END_MARKER in row["review_text"] for row in rows)
    cap_rate = mean(row["review_finish_reason"] == "length" for row in rows)
    headings = ("CURRENT SUBGOAL", "CHECK", "NEXT ACTION")
    headings_rate = mean(
        all(heading in row["review_text"] for heading in headings) for row in rows
    )
    answer_leakage = mean(
        any(
            marker in row["review_text"].lower()
            for marker in (r"\boxed", r"\fbox", "final answer")
        )
        for row in rows
    )
    return {
        "mean_tokens": mean(row["review_token_count"] for row in rows),
        "max_tokens": max(row["review_token_count"] for row in rows),
        "end_marker_rate": marker_rate,
        "cap_rate": cap_rate,
        "all_headings_rate": headings_rate,
        "answer_leakage_rate": answer_leakage,
        "adequacy_gate": marker_rate >= 0.95 and cap_rate < 0.05,
        "gate_rule": "end_marker_rate >= 0.95 and cap_rate < 0.05",
    }


def cross_seed_position_selection(
    rows: list[dict[str, Any]], seeds: list[int]
) -> dict[str, Any]:
    by_problem: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_problem[row["problem_id"]].append(row)
    heldout = []
    for held_seed in seeds:
        selected_problem_effects = []
        unselected_problem_effects = []
        for problem_rows in by_problem.values():
            by_boundary: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for row in problem_rows:
                by_boundary[row["request_id"]].append(row)
            ranked = []
            for request_id, boundary_rows in by_boundary.items():
                train = [row["delta"] for row in boundary_rows if row["run_seed"] != held_seed]
                test = [row["delta"] for row in boundary_rows if row["run_seed"] == held_seed]
                if train and test:
                    ranked.append((mean(train), request_id, test[0]))
            if not ranked:
                continue
            selected_count = max(1, math.ceil(0.25 * len(ranked)))
            ranked.sort(key=lambda item: (-item[0], item[1]))
            selected = ranked[:selected_count]
            unselected = ranked[selected_count:]
            selected_problem_effects.append(mean(item[2] for item in selected))
            if unselected:
                unselected_problem_effects.append(
                    mean(item[2] for item in unselected)
                )
        heldout.append(
            {
                "heldout_seed": held_seed,
                "problem_count": len(selected_problem_effects),
                "selected_delta": mean(selected_problem_effects),
                "unselected_delta": mean(unselected_problem_effects)
                if unselected_problem_effects
                else None,
            }
        )
    pooled_selected = mean(row["selected_delta"] for row in heldout)
    return {
        "heldout": heldout,
        "pooled_selected_delta": pooled_selected,
        "stable_positive_tail": pooled_selected > 0
        and all(row["selected_delta"] > 0 for row in heldout),
        "rule": "pooled selected delta > 0 and every held-out seed selected delta > 0",
    }


def consolidate_generations(
    output_dir: Path, seeds: list[int], destination: Path
) -> int:
    rows = []
    for seed in seeds:
        for stage, stem in (
            ("review", "reviews"),
            ("control", "control"),
            ("treatment", "treatment"),
        ):
            for row in read_jsonl(output_dir / f"{stem}_seed_{seed}.jsonl"):
                rows.append({"stage": stage, **row})
    write_jsonl_atomic(destination, rows)
    return len(rows)


def analyze_adequate_scan(
    *,
    output_dir: Path,
    control_dir: Path,
    seeds: list[int],
    report_json: Path,
    report_md: Path,
    consolidated: Path,
    workers: int,
    bootstrap_replicates: int,
    bootstrap_seed: int,
    reuse_base_analysis: bool = False,
) -> dict[str, Any]:
    ensure_control_links(output_dir, control_dir, seeds)
    graded_pairs_path = output_dir / "graded_pairs.jsonl"
    if reuse_base_analysis:
        if not report_json.is_file() or not report_md.is_file() or not graded_pairs_path.is_file():
            raise FileNotFoundError("reuse requested but base analysis artifacts are incomplete")
        summary = json.loads(report_json.read_text(encoding="utf-8"))
        pairs = read_jsonl(graded_pairs_path)
        if summary.get("pair_count") != 4656 or len(pairs) != 4656:
            raise ValueError("base analysis reuse requires exactly 4,656 graded pairs")
        if "review_quality" in summary:
            raise ValueError("refusing to re-finalize an already augmented summary")
    else:
        summary = analyze_scan(
            output_dir=output_dir,
            seeds=seeds,
            report_json=report_json,
            report_md=report_md,
            workers=workers,
            bootstrap_replicates=bootstrap_replicates,
            bootstrap_seed=bootstrap_seed,
        )
        pairs = read_jsonl(graded_pairs_path)
    quality = review_quality(pairs)
    position_selection = cross_seed_position_selection(pairs, seeds)
    raw_count = consolidate_generations(output_dir, seeds, consolidated)
    ci = summary["macro_stratified_bootstrap_95_ci"]
    if not quality["adequacy_gate"]:
        verdict = "inadequate_intervention"
    elif ci[0] > 0:
        verdict = "positive_overall_effect"
    elif position_selection["stable_positive_tail"]:
        verdict = "positive_cross_seed_positional_tail"
    else:
        verdict = "no_positive_test_time_evidence"
    summary.update(
        {
            "schema_version": 2,
            "scope": "binding_local_1p5b_adequate_deliberation_diagnostic",
            "review_max_tokens": 512,
            "review_quality": quality,
            "cross_seed_position_selection": position_selection,
            "consolidated_generation_count": raw_count,
            "consolidated_generations": str(consolidated.resolve()),
            "verdict": verdict,
        }
    )
    write_json_atomic(report_json, summary)
    lines = report_md.read_text(encoding="utf-8").rstrip().splitlines()
    lines.extend(
        [
            "",
            "## 512-token adequacy and binding interpretation",
            "",
            f"- Review mean / max tokens: {quality['mean_tokens']:.2f} / "
            f"{quality['max_tokens']}",
            f"- End-marker rate: {quality['end_marker_rate']:.2%}",
            f"- Length-cap rate: {quality['cap_rate']:.2%}",
            f"- All-headings rate: {quality['all_headings_rate']:.2%}",
            f"- Explicit-answer leakage diagnostic: "
            f"{quality['answer_leakage_rate']:.2%}",
            f"- Adequacy gate: {'PASS' if quality['adequacy_gate'] else 'FAIL'}",
            f"- Binding verdict: `{verdict}`",
            "",
            "### Cross-seed top-quarter position selection",
            "",
            "| Held-out seed | Problems | Selected | Unselected |",
            "|---:|---:|---:|---:|",
        ]
    )
    for row in position_selection["heldout"]:
        unselected = (
            "n/a" if row["unselected_delta"] is None else f"{row['unselected_delta']:+.2%}"
        )
        lines.append(
            f"| {row['heldout_seed']} | {row['problem_count']} | "
            f"{row['selected_delta']:+.2%} | {unselected} |"
        )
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

    generate = subparsers.add_parser("generate")
    generate.add_argument("--model-path", type=Path, required=True)
    generate.add_argument("--manifest", type=Path, required=True)
    generate.add_argument("--control-dir", type=Path, required=True)
    generate.add_argument("--output-dir", type=Path, required=True)
    generate.add_argument("--seeds", default="20260802,20260803,20260804")
    generate.add_argument("--temperature", type=float, default=0.7)
    generate.add_argument("--top-p", type=float, default=1.0)
    generate.add_argument("--review-max-tokens", type=int, default=512)
    generate.add_argument("--continuation-max-tokens", type=int, default=4096)
    generate.add_argument("--max-model-len", type=int, default=12288)
    generate.add_argument("--gpu-memory-utilization", type=float, default=0.9)

    analyze = subparsers.add_parser("analyze")
    analyze.add_argument("--output-dir", type=Path, required=True)
    analyze.add_argument("--control-dir", type=Path, required=True)
    analyze.add_argument("--seeds", default="20260802,20260803,20260804")
    analyze.add_argument("--report-json", type=Path, required=True)
    analyze.add_argument("--report-md", type=Path, required=True)
    analyze.add_argument("--consolidated", type=Path, required=True)
    analyze.add_argument("--workers", type=int, default=16)
    analyze.add_argument("--bootstrap-replicates", type=int, default=5000)
    analyze.add_argument("--bootstrap-seed", type=int, default=20260809)
    analyze.add_argument("--reuse-base-analysis", action="store_true")

    args = parser.parse_args()
    if args.phase == "generate":
        if args.review_max_tokens != 512:
            raise ValueError("Addendum K freezes review_max_tokens=512")
        generate_adequate_scan(
            model_path=args.model_path,
            manifest_path=args.manifest,
            control_dir=args.control_dir,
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
        analyze_adequate_scan(
            output_dir=args.output_dir,
            control_dir=args.control_dir,
            seeds=parse_seeds(args.seeds),
            report_json=args.report_json,
            report_md=args.report_md,
            consolidated=args.consolidated,
            workers=args.workers,
            bootstrap_replicates=args.bootstrap_replicates,
            bootstrap_seed=args.bootstrap_seed,
            reuse_base_analysis=args.reuse_base_analysis,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
