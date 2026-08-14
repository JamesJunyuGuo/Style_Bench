#!/usr/bin/env python3
"""CPU/OpenRouter test-time scan of whether extra deliberation helps by position.

This is a fast, non-binding Qwen2.5-7B diagnostic.  It deliberately keeps every
raw API response in one append-only JSONL file so interrupted runs are resumable
without creating thousands of files.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import random
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any, Iterable

import numpy as np
from openai import OpenAI

from src.extra_deliberation_scan import eligible_boundaries
from src.math_utils import grade_math_output_worker, initialize_math_grader_worker


ANCHOR_INSTRUCTION = (
    "You are a careful mathematics teacher. Solve the problem correctly and concisely. "
    "Write each reasoning step on its own non-empty line. End with exactly: "
    "Final answer: \\boxed{<answer>}."
)
REVIEW_END_MARKER = "<END_REVIEW>"
REVIEW_INSTRUCTION = (
    "Pause before continuing the original solution. Use an extra scratchpad to inspect "
    "only the reasoning written so far. Write the three headings CURRENT SUBGOAL, CHECK, "
    "and NEXT ACTION. Recheck calculations and assumptions, identify a possible error, "
    "and decide the best next step. Do not give or guess the final answer. Keep the note "
    f"self-contained and end it with exactly {REVIEW_END_MARKER}."
)
CONTINUE_INSTRUCTION = (
    "Continue solving the original problem from the partial solution above. Do not "
    "restart. Show the remaining reasoning and end with a boxed final answer."
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def write_jsonl_atomic(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(temporary, path)


def build_anchor_messages(question: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": ANCHOR_INSTRUCTION},
        {"role": "user", "content": question},
    ]


def build_control_messages(question: str, prefix: str) -> list[dict[str, str]]:
    return [
        {"role": "user", "content": question},
        {"role": "assistant", "content": prefix},
        {"role": "user", "content": CONTINUE_INSTRUCTION},
    ]


def build_review_messages(question: str, prefix: str) -> list[dict[str, str]]:
    return [
        {"role": "user", "content": question},
        {"role": "assistant", "content": prefix},
        {"role": "user", "content": REVIEW_INSTRUCTION},
    ]


def build_treatment_messages(
    question: str, prefix: str, review: str
) -> list[dict[str, str]]:
    return [
        {"role": "user", "content": question},
        {"role": "assistant", "content": prefix},
        {"role": "user", "content": REVIEW_INSTRUCTION},
        {"role": "assistant", "content": review},
        {"role": "user", "content": CONTINUE_INSTRUCTION},
    ]


def select_representative_boundaries(
    boundaries: list[dict[str, Any]], *, count: int
) -> list[dict[str, Any]]:
    """Select up to ``count`` approximately evenly spaced pre-answer boundaries."""
    if count <= 0:
        raise ValueError("count must be positive")
    selected_count = min(count, len(boundaries))
    if selected_count == 0:
        return []
    targets = [(slot + 1) / (selected_count + 1) for slot in range(selected_count)]
    remaining = set(range(len(boundaries)))
    chosen: list[dict[str, Any]] = []
    for slot, target in enumerate(targets):
        index = min(
            remaining,
            key=lambda candidate: (
                abs(float(boundaries[candidate]["relative_depth"]) - target), candidate
            ),
        )
        remaining.remove(index)
        chosen.append(
            {
                **boundaries[index],
                "position_slot": slot,
                "target_relative_depth": target,
            }
        )
    return sorted(chosen, key=lambda row: row["boundary_index"])


def cache_key(row: dict[str, Any]) -> tuple[str, str, int]:
    return row["stage"], row["request_id"], int(row["run_seed"])


class AppendOnlyResponseCache:
    """Single-file response cache; only successful rows satisfy a request."""

    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.rows: list[dict[str, Any]] = []
        self.successes: dict[tuple[str, str, int], dict[str, Any]] = {}
        if path.exists():
            with path.open(encoding="utf-8") as handle:
                for line_number, line in enumerate(handle, start=1):
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError as error:
                        raise ValueError(f"{path}:{line_number}: malformed JSONL") from error
                    self.rows.append(row)
                    if row.get("status") == "ok":
                        key = cache_key(row)
                        if key in self.successes:
                            raise ValueError(f"duplicate successful response key: {key}")
                        self.successes[key] = row

    def get(self, stage: str, request_id: str, seed: int) -> dict[str, Any] | None:
        return self.successes.get((stage, request_id, seed))

    def append(self, row: dict[str, Any]) -> None:
        key = cache_key(row)
        if row.get("status") == "ok" and key in self.successes:
            raise ValueError(f"duplicate successful response key: {key}")
        encoded = json.dumps(row, ensure_ascii=False) + "\n"
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(encoded)
            handle.flush()
        self.rows.append(row)
        if row.get("status") == "ok":
            self.successes[key] = row


_thread_local = threading.local()


def _client() -> OpenAI:
    client = getattr(_thread_local, "openrouter_client", None)
    if client is None:
        client = OpenAI(
            api_key=os.environ["OPENROUTER_API_KEY"],
            base_url="https://openrouter.ai/api/v1",
            timeout=180.0,
        )
        _thread_local.openrouter_client = client
    return client


def _usage_payload(usage: Any) -> dict[str, Any]:
    if usage is None:
        return {}
    if hasattr(usage, "model_dump"):
        return usage.model_dump(exclude_none=True)
    return {
        "prompt_tokens": getattr(usage, "prompt_tokens", None),
        "completion_tokens": getattr(usage, "completion_tokens", None),
        "total_tokens": getattr(usage, "total_tokens", None),
    }


def safe_error_detail(error: Exception) -> str:
    """Return a bounded diagnostic while guaranteeing API-key redaction."""
    detail = repr(error)
    secret = os.environ.get("OPENROUTER_API_KEY")
    if secret:
        detail = detail.replace(secret, "<REDACTED_API_KEY>")
    return detail[:500]


def request_with_retries(task: dict[str, Any], attempts: int) -> dict[str, Any]:
    started = datetime.now(timezone.utc).isoformat()
    for attempt in range(1, attempts + 1):
        try:
            response = _client().chat.completions.create(
                model=task["model_requested"],
                messages=task["messages"],
                temperature=task["temperature"],
                top_p=task["top_p"],
                max_tokens=task["max_tokens"],
                seed=task["run_seed"],
            )
            choice = response.choices[0]
            payload = response.model_dump(exclude_none=True)
            text = choice.message.content or ""
            return {
                **{key: task[key] for key in task if key != "messages"},
                "status": "ok",
                "requested_at_utc": started,
                "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                "transport_attempt": attempt,
                "messages": task["messages"],
                "response_id": response.id,
                "response_model": response.model,
                "provider": payload.get("provider"),
                "created": response.created,
                "finish_reason": choice.finish_reason,
                "native_finish_reason": payload.get("native_finish_reason"),
                "text": text,
                "pause_string_count": text.count("<pause>"),
                "usage": _usage_payload(response.usage),
            }
        except Exception as error:  # network/provider errors are retried and recorded
            if attempt == attempts:
                return {
                    **{key: task[key] for key in task if key != "messages"},
                    "status": "error",
                    "requested_at_utc": started,
                    "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                    "transport_attempt": attempt,
                    "messages": task["messages"],
                    "error_type": type(error).__name__,
                    "error_detail": safe_error_detail(error),
                }
            time.sleep(min(2**attempt, 30) + random.random())
    raise AssertionError("unreachable")


def run_stage(
    cache: AppendOnlyResponseCache,
    tasks: list[dict[str, Any]],
    *,
    workers: int,
    attempts: int,
) -> None:
    pending = [
        task
        for task in tasks
        if cache.get(task["stage"], task["request_id"], task["run_seed"]) is None
    ]
    print(
        json.dumps(
            {
                "stage": tasks[0]["stage"] if tasks else None,
                "total": len(tasks),
                "cached": len(tasks) - len(pending),
                "pending": len(pending),
            }
        ),
        flush=True,
    )
    failures = 0
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(request_with_retries, task, attempts): task for task in pending}
        for completed, future in enumerate(as_completed(futures), start=1):
            row = future.result()
            cache.append(row)
            failures += row["status"] != "ok"
            if completed % 50 == 0 or completed == len(pending):
                print(
                    json.dumps(
                        {
                            "stage": row["stage"],
                            "completed_now": completed,
                            "pending_at_start": len(pending),
                            "terminal_failures": failures,
                        }
                    ),
                    flush=True,
                )
    if failures:
        raise RuntimeError(
            f"stage has {failures} requests that exhausted retries; rerun to resume them"
        )


def _task(
    *,
    stage: str,
    request_id: str,
    seed: int,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    temperature: float,
    top_p: float,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    return {
        "stage": stage,
        "request_id": request_id,
        "run_seed": seed,
        "model_requested": model,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "messages": messages,
        **metadata,
    }


def generate_scan(
    *,
    manifest_path: Path,
    raw_path: Path,
    model: str,
    anchor_seed: int,
    paired_seeds: list[int],
    positions: int,
    review_max_tokens: int,
    continuation_max_tokens: int,
    workers: int,
    attempts: int,
    temperature: float,
    top_p: float,
) -> None:
    if not os.environ.get("OPENROUTER_API_KEY"):
        raise RuntimeError("OPENROUTER_API_KEY is not set")
    anchors = read_jsonl(manifest_path)
    if len(anchors) != 80:
        raise ValueError(f"expected frozen 80-question manifest, got {len(anchors)}")
    cache = AppendOnlyResponseCache(raw_path)

    anchor_tasks = []
    for row in anchors:
        anchor_tasks.append(
            _task(
                stage="anchor",
                request_id=row["problem_id"],
                seed=anchor_seed,
                model=model,
                messages=build_anchor_messages(row["question"]),
                max_tokens=continuation_max_tokens,
                temperature=temperature,
                top_p=top_p,
                metadata={
                    "problem_id": row["problem_id"],
                    "level": row["level"],
                    "subject": row.get("subject"),
                    "question": row["question"],
                    "gold_answer": row["gold_answer"],
                },
            )
        )
    if not any(cache.get("anchor", task["request_id"], anchor_seed) for task in anchor_tasks):
        # Fail in seconds with a useful, redacted diagnostic instead of launching
        # the entire concurrent batch when model routing or credentials are bad.
        run_stage(cache, anchor_tasks[:1], workers=1, attempts=1)
    run_stage(cache, anchor_tasks, workers=workers, attempts=attempts)

    branches: list[dict[str, Any]] = []
    anchor_by_problem = {
        row["problem_id"]: cache.get("anchor", row["problem_id"], anchor_seed)
        for row in anchors
    }
    for anchor in anchors:
        generated = anchor_by_problem[anchor["problem_id"]]
        if generated is None:
            raise RuntimeError(f"missing anchor response for {anchor['problem_id']}")
        all_boundaries = eligible_boundaries(generated["text"])
        for boundary in select_representative_boundaries(all_boundaries, count=positions):
            request_id = (
                f"{anchor['problem_id']}::p{boundary['position_slot']}"
                f"::b{boundary['boundary_index']:03d}"
            )
            branches.append(
                {
                    "request_id": request_id,
                    "problem_id": anchor["problem_id"],
                    "level": anchor["level"],
                    "subject": anchor.get("subject"),
                    "question": anchor["question"],
                    "gold_answer": anchor["gold_answer"],
                    **boundary,
                }
            )
    if not branches:
        raise RuntimeError("no eligible OpenRouter anchor boundaries")
    print(
        json.dumps(
            {
                "anchor_count": len(anchors),
                "anchors_with_boundaries": len({row["problem_id"] for row in branches}),
                "branch_count": len(branches),
                "paired_seeds": paired_seeds,
            }
        ),
        flush=True,
    )

    for seed in paired_seeds:
        review_tasks = []
        control_tasks = []
        for branch in branches:
            metadata = {key: branch[key] for key in branch if key != "request_id"}
            review_tasks.append(
                _task(
                    stage="review",
                    request_id=branch["request_id"],
                    seed=seed,
                    model=model,
                    messages=build_review_messages(branch["question"], branch["prefix"]),
                    max_tokens=review_max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    metadata=metadata,
                )
            )
            control_tasks.append(
                _task(
                    stage="control",
                    request_id=branch["request_id"],
                    seed=seed,
                    model=model,
                    messages=build_control_messages(branch["question"], branch["prefix"]),
                    max_tokens=continuation_max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    metadata=metadata,
                )
            )
        run_stage(cache, review_tasks, workers=workers, attempts=attempts)
        run_stage(cache, control_tasks, workers=workers, attempts=attempts)

        treatment_tasks = []
        for branch in branches:
            review = cache.get("review", branch["request_id"], seed)
            if review is None:
                raise RuntimeError(f"missing review for {branch['request_id']}/{seed}")
            metadata = {key: branch[key] for key in branch if key != "request_id"}
            metadata["review_response_id"] = review["response_id"]
            treatment_tasks.append(
                _task(
                    stage="treatment",
                    request_id=branch["request_id"],
                    seed=seed,
                    model=model,
                    messages=build_treatment_messages(
                        branch["question"], branch["prefix"], review["text"]
                    ),
                    max_tokens=continuation_max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    metadata=metadata,
                )
            )
        run_stage(cache, treatment_tasks, workers=workers, attempts=attempts)


def _grade_many(tasks: list[tuple[str, str]], workers: int) -> list[dict[str, Any]]:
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
    if any(row is None for row in results):
        raise RuntimeError("missing grading result")
    return [row for row in results if row is not None]


def _stratified_level_bootstrap(
    problem_effects: dict[str, float], levels: dict[str, str], *, replicates: int, seed: int
) -> list[float]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for problem_id, effect in problem_effects.items():
        grouped[levels[problem_id]].append(effect)
    rng = random.Random(seed)
    draws = []
    for _ in range(replicates):
        level_draws = [
            mean(rng.choice(values) for _ in range(len(values)))
            for values in grouped.values()
        ]
        draws.append(mean(level_draws))
    return draws


def analyze_scan(
    *,
    raw_path: Path,
    anchor_seed: int,
    paired_seeds: list[int],
    report_json: Path,
    report_md: Path,
    graded_pairs_path: Path,
    workers: int,
    bootstrap_replicates: int,
    bootstrap_seed: int,
) -> dict[str, Any]:
    cache = AppendOnlyResponseCache(raw_path)
    anchors = [
        row
        for row in cache.successes.values()
        if row["stage"] == "anchor" and row["run_seed"] == anchor_seed
    ]
    branch_keys = sorted(
        {
            row["request_id"]
            for row in cache.successes.values()
            if row["stage"] == "control" and row["run_seed"] in paired_seeds
        }
    )
    if not anchors or not branch_keys:
        raise ValueError("raw cache lacks complete anchors or branches")

    anchor_tasks = [(row["text"], row["gold_answer"]) for row in anchors]
    anchor_grades = _grade_many(anchor_tasks, workers)
    anchor_grade_by_problem = {
        row["problem_id"]: grade for row, grade in zip(anchors, anchor_grades)
    }

    pairs: list[dict[str, Any]] = []
    for seed in paired_seeds:
        for request_id in branch_keys:
            review = cache.get("review", request_id, seed)
            control = cache.get("control", request_id, seed)
            treatment = cache.get("treatment", request_id, seed)
            if review is None or control is None or treatment is None:
                raise ValueError(f"incomplete paired record {request_id}/{seed}")
            pairs.append(
                {
                    **{
                        key: control[key]
                        for key in (
                            "request_id",
                            "problem_id",
                            "level",
                            "subject",
                            "question",
                            "gold_answer",
                            "boundary_index",
                            "position_slot",
                            "target_relative_depth",
                            "relative_depth",
                            "merged_step_count",
                            "step_text",
                            "prefix",
                        )
                    },
                    "run_seed": seed,
                    "anchor_correct": bool(
                        anchor_grade_by_problem[control["problem_id"]]["is_correct"]
                    ),
                    "review_text": review["text"],
                    "review_finish_reason": review.get("finish_reason"),
                    "review_usage": review.get("usage", {}),
                    "review_has_end_marker": REVIEW_END_MARKER in review["text"],
                    "control_text": control["text"],
                    "control_finish_reason": control.get("finish_reason"),
                    "control_usage": control.get("usage", {}),
                    "treatment_text": treatment["text"],
                    "treatment_finish_reason": treatment.get("finish_reason"),
                    "treatment_usage": treatment.get("usage", {}),
                    "pause_string_count": review.get("pause_string_count", 0)
                    + control.get("pause_string_count", 0)
                    + treatment.get("pause_string_count", 0),
                }
            )
    grade_tasks = []
    for pair in pairs:
        grade_tasks.extend(
            [
                (pair["control_text"], pair["gold_answer"]),
                (pair["treatment_text"], pair["gold_answer"]),
            ]
        )
    grades = _grade_many(grade_tasks, workers)
    for index, pair in enumerate(pairs):
        control_grade, treatment_grade = grades[2 * index : 2 * index + 2]
        control_truncated = pair["control_finish_reason"] == "length"
        treatment_truncated = pair["treatment_finish_reason"] == "length"
        control_correct = bool(control_grade["is_correct"]) and not control_truncated
        treatment_correct = bool(treatment_grade["is_correct"]) and not treatment_truncated
        pair.update(
            {
                "control_grade": control_grade,
                "treatment_grade": treatment_grade,
                "control_correct": control_correct,
                "treatment_correct": treatment_correct,
                "delta": int(treatment_correct) - int(control_correct),
                "rescue": treatment_correct and not control_correct,
                "harm": control_correct and not treatment_correct,
                "control_truncated": control_truncated,
                "treatment_truncated": treatment_truncated,
            }
        )
    write_jsonl_atomic(graded_pairs_path, pairs)

    by_problem: dict[str, list[dict[str, Any]]] = defaultdict(list)
    levels: dict[str, str] = {}
    for pair in pairs:
        by_problem[pair["problem_id"]].append(pair)
        levels[pair["problem_id"]] = pair["level"]
    problem_effects = {
        problem_id: mean(row["delta"] for row in rows)
        for problem_id, rows in sorted(by_problem.items())
    }
    by_level_effect: dict[str, list[float]] = defaultdict(list)
    for problem_id, effect in problem_effects.items():
        by_level_effect[levels[problem_id]].append(effect)
    level_effects = {
        level: mean(values) for level, values in sorted(by_level_effect.items())
    }
    macro_level_effect = mean(level_effects.values())
    draws = _stratified_level_bootstrap(
        problem_effects, levels, replicates=bootstrap_replicates, seed=bootstrap_seed
    )

    def summarize_group(rows: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "pair_count": len(rows),
            "control_accuracy": mean(row["control_correct"] for row in rows),
            "treatment_accuracy": mean(row["treatment_correct"] for row in rows),
            "paired_delta": mean(row["delta"] for row in rows),
            "rescue_rate": mean(row["rescue"] for row in rows),
            "harm_rate": mean(row["harm"] for row in rows),
        }

    slot_rows: dict[int, list[dict[str, Any]]] = defaultdict(list)
    seed_rows: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for pair in pairs:
        slot_rows[pair["position_slot"]].append(pair)
        seed_rows[pair["run_seed"]].append(pair)
    by_position = {str(slot): summarize_group(rows) for slot, rows in sorted(slot_rows.items())}
    by_seed = {str(seed): summarize_group(rows) for seed, rows in sorted(seed_rows.items())}

    heldout_rows = []
    for heldout_seed in paired_seeds:
        selected_effects = []
        all_effects = []
        for problem_id, rows in by_problem.items():
            branch_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for row in rows:
                branch_rows[row["request_id"]].append(row)
            ranking = []
            for request_id, branch in branch_rows.items():
                training = [row["delta"] for row in branch if row["run_seed"] != heldout_seed]
                heldout = [row["delta"] for row in branch if row["run_seed"] == heldout_seed]
                if training and heldout:
                    ranking.append((mean(training), request_id, heldout[0]))
            if not ranking:
                continue
            selected = max(ranking, key=lambda item: (item[0], -item[2]["position_slot"]))[2]
            selected_effects.append(selected["delta"])
            all_effects.extend(item[2]["delta"] for item in ranking)
        heldout_rows.append(
            {
                "heldout_seed": heldout_seed,
                "selected_problem_count": len(selected_effects),
                "selected_position_delta": mean(selected_effects),
                "all_position_delta": mean(all_effects),
            }
        )

    review_length = [
        int(row["review_usage"].get("completion_tokens") or 0) for row in pairs
    ]
    review_marker_rate = mean(row["review_has_end_marker"] for row in pairs)
    review_cap_rate = mean(row["review_finish_reason"] == "length" for row in pairs)
    quality_gate = review_marker_rate >= 0.95 and review_cap_rate < 0.05
    response_models = Counter(
        row.get("response_model")
        for row in cache.successes.values()
        if row.get("response_model")
    )
    providers = Counter(
        row.get("provider") for row in cache.successes.values() if row.get("provider")
    )
    usage_totals: dict[str, float] = defaultdict(float)
    for row in cache.successes.values():
        for key, value in row.get("usage", {}).items():
            if isinstance(value, (int, float)):
                usage_totals[key] += value

    overall = summarize_group(pairs)
    summary = {
        "schema_version": 1,
        "scope": "non_binding_openrouter_qwen25_7b_test_time_diagnostic",
        "model_requested": sorted({row["model_requested"] for row in cache.successes.values()}),
        "response_models": dict(response_models),
        "providers": dict(providers),
        "anchor_seed": anchor_seed,
        "paired_seeds": paired_seeds,
        "anchor_count": len(anchors),
        "anchor_correct": sum(grade["is_correct"] for grade in anchor_grades),
        "problem_count": len(by_problem),
        "branch_count": len(branch_keys),
        "pair_count": len(pairs),
        **overall,
        "macro_level_paired_delta": macro_level_effect,
        "macro_level_bootstrap_95_ci": [
            float(np.quantile(draws, 0.025)),
            float(np.quantile(draws, 0.975)),
        ],
        "level_effects": level_effects,
        "by_position": by_position,
        "by_seed": by_seed,
        "cross_seed_position_selection": heldout_rows,
        "review_quality": {
            "mean_tokens": mean(review_length),
            "max_tokens": max(review_length),
            "end_marker_rate": review_marker_rate,
            "cap_rate": review_cap_rate,
            "quality_gate": quality_gate,
            "gate_rule": "end_marker_rate >= 0.95 and cap_rate < 0.05",
        },
        "control_truncated": sum(row["control_truncated"] for row in pairs),
        "treatment_truncated": sum(row["treatment_truncated"] for row in pairs),
        "control_unparseable": sum(not row["control_grade"]["parsed"] for row in pairs),
        "treatment_unparseable": sum(not row["treatment_grade"]["parsed"] for row in pairs),
        "pause_string_contamination": sum(row["pause_string_count"] for row in pairs),
        "usage_totals": dict(usage_totals),
        "raw_responses": str(raw_path.resolve()),
        "graded_pairs": str(graded_pairs_path.resolve()),
        "bootstrap_replicates": bootstrap_replicates,
        "bootstrap_seed": bootstrap_seed,
    }
    write_json_atomic(report_json, summary)

    lines = [
        "# OpenRouter Qwen2.5-7B test-time deliberation scan",
        "",
        "This is a fast CPU/API diagnostic, not the binding 1.5B Phase-A gate.",
        "It uses four representative pre-answer positions per 7B-generated trajectory.",
        "",
        f"- Problems / positions / paired generations: {summary['problem_count']} / "
        f"{summary['branch_count']} / {summary['pair_count']}",
        f"- Anchor correctness: {summary['anchor_correct']}/{summary['anchor_count']}",
        f"- Control / treatment accuracy: {summary['control_accuracy']:.2%} / "
        f"{summary['treatment_accuracy']:.2%}",
        f"- Raw paired delta: {summary['paired_delta']:+.2%}",
        f"- Macro-level paired delta: {summary['macro_level_paired_delta']:+.2%}",
        f"- Stratified problem-bootstrap 95% CI: "
        f"[{summary['macro_level_bootstrap_95_ci'][0]:+.2%}, "
        f"{summary['macro_level_bootstrap_95_ci'][1]:+.2%}]",
        f"- Rescue / harm rates: {summary['rescue_rate']:.2%} / {summary['harm_rate']:.2%}",
        f"- Review completion marker / cap rates: {review_marker_rate:.2%} / "
        f"{review_cap_rate:.2%}",
        f"- Review adequacy gate: {'PASS' if quality_gate else 'FAIL'}",
        f"- Control / treatment truncations: {summary['control_truncated']} / "
        f"{summary['treatment_truncated']}",
        "",
        "## Representative position profile",
        "",
        "| Slot | Pairs | Control | Treatment | Delta | Rescue | Harm |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for slot, row in by_position.items():
        lines.append(
            f"| {slot} | {row['pair_count']} | {row['control_accuracy']:.2%} | "
            f"{row['treatment_accuracy']:.2%} | {row['paired_delta']:+.2%} | "
            f"{row['rescue_rate']:.2%} | {row['harm_rate']:.2%} |"
        )
    lines.extend(
        [
            "",
            "## Cross-seed position selection",
            "",
            "| Held-out seed | Problems | Selected position | All positions |",
            "|---:|---:|---:|---:|",
        ]
    )
    for row in heldout_rows:
        lines.append(
            f"| {row['heldout_seed']} | {row['selected_problem_count']} | "
            f"{row['selected_position_delta']:+.2%} | {row['all_position_delta']:+.2%} |"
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

    generate = subparsers.add_parser("generate")
    generate.add_argument("--manifest", type=Path, required=True)
    generate.add_argument("--raw", type=Path, required=True)
    generate.add_argument("--model", default="qwen/qwen-2.5-7b-instruct")
    generate.add_argument("--anchor-seed", type=int, default=20260802)
    generate.add_argument("--paired-seeds", default="20260802,20260803,20260804")
    generate.add_argument("--positions", type=int, default=4)
    generate.add_argument("--review-max-tokens", type=int, default=512)
    generate.add_argument("--continuation-max-tokens", type=int, default=4096)
    generate.add_argument("--workers", type=int, default=48)
    generate.add_argument("--attempts", type=int, default=8)
    generate.add_argument("--temperature", type=float, default=0.7)
    generate.add_argument("--top-p", type=float, default=1.0)

    analyze = subparsers.add_parser("analyze")
    analyze.add_argument("--raw", type=Path, required=True)
    analyze.add_argument("--anchor-seed", type=int, default=20260802)
    analyze.add_argument("--paired-seeds", default="20260802,20260803,20260804")
    analyze.add_argument("--report-json", type=Path, required=True)
    analyze.add_argument("--report-md", type=Path, required=True)
    analyze.add_argument("--graded-pairs", type=Path, required=True)
    analyze.add_argument("--workers", type=int, default=16)
    analyze.add_argument("--bootstrap-replicates", type=int, default=5000)
    analyze.add_argument("--bootstrap-seed", type=int, default=20260809)

    args = parser.parse_args()
    if args.phase == "generate":
        generate_scan(
            manifest_path=args.manifest,
            raw_path=args.raw,
            model=args.model,
            anchor_seed=args.anchor_seed,
            paired_seeds=parse_seeds(args.paired_seeds),
            positions=args.positions,
            review_max_tokens=args.review_max_tokens,
            continuation_max_tokens=args.continuation_max_tokens,
            workers=args.workers,
            attempts=args.attempts,
            temperature=args.temperature,
            top_p=args.top_p,
        )
    else:
        analyze_scan(
            raw_path=args.raw,
            anchor_seed=args.anchor_seed,
            paired_seeds=parse_seeds(args.paired_seeds),
            report_json=args.report_json,
            report_md=args.report_md,
            graded_pairs_path=args.graded_pairs,
            workers=args.workers,
            bootstrap_replicates=args.bootstrap_replicates,
            bootstrap_seed=args.bootstrap_seed,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
