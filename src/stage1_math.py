#!/usr/bin/env python3
"""Resumable, low-inode OpenRouter teacher-trace generation for full MATH train."""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import random
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from openai import OpenAI
from transformers import AutoTokenizer

from src.local_models import resolve_local_hf_snapshot
from src.math_utils import (
    extract_last_boxed_answer,
    grade_math_output_worker,
    initialize_math_grader_worker,
)
from src.stage1_smoke import (
    atomic_write_json,
    insert_pause_before_steps,
    percentile_summary,
    split_and_merge_steps,
    token_spans_from_chars,
    write_jsonl,
)


@dataclass(frozen=True)
class MathProblem:
    problem_id: str
    source_index: int
    question: str
    gold_solution: str
    gold_answer: str
    level: str
    subject: str


# Two source rows have an empty final box even though their solution text proves
# the multiple-choice answer is zero. Keep the rows and document the correction.
MATH_GOLD_OVERRIDES = {5341: "0", 5343: "0"}


class JsonlAttemptCache:
    """One append-only JSONL cache per shard, safe for worker threads and restarts."""

    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._rows: dict[tuple[str, int], dict[str, Any]] = {}
        if path.exists():
            with path.open(encoding="utf-8") as handle:
                for line_number, line in enumerate(handle, start=1):
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError as error:
                        raise ValueError(f"{path}:{line_number}: malformed cache JSON") from error
                    key = (row["problem_id"], int(row["attempt_number"]))
                    if key in self._rows:
                        raise ValueError(f"{path}: duplicate cache key {key}")
                    self._rows[key] = row

    def get(self, problem_id: str, attempt_number: int) -> dict[str, Any] | None:
        return self._rows.get((problem_id, attempt_number))

    def append(self, row: dict[str, Any]) -> None:
        key = (row["problem_id"], int(row["attempt_number"]))
        encoded = json.dumps(row, ensure_ascii=False) + "\n"
        with self._lock:
            if key in self._rows:
                raise ValueError(f"duplicate cache key {key}")
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(encoded)
                handle.flush()
            self._rows[key] = row


def build_math_prompt(question: str) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You are a careful mathematics teacher. Solve the problem correctly and concisely. "
                "Write each reasoning step on its own non-empty line. End with exactly: "
                "Final answer: \\boxed{<answer>}."
            ),
        },
        {"role": "user", "content": question},
    ]


def request_trace(client: OpenAI, model: str, question: str, max_tokens: int) -> dict[str, Any]:
    response = client.chat.completions.create(
        model=model,
        messages=build_math_prompt(question),
        temperature=0.7,
        max_tokens=max_tokens,
    )
    choice = response.choices[0]
    usage = response.usage
    return {
        "response_id": response.id,
        "response_model": response.model,
        "created": response.created,
        "finish_reason": choice.finish_reason,
        "trace_text": choice.message.content or "",
        "usage": {
            "prompt_tokens": getattr(usage, "prompt_tokens", None),
            "completion_tokens": getattr(usage, "completion_tokens", None),
            "total_tokens": getattr(usage, "total_tokens", None),
        },
    }


def call_with_transport_retries(
    client: OpenAI, model: str, question: str, max_tokens: int
) -> dict[str, Any]:
    max_transport_attempts = 10
    for transport_attempt in range(1, max_transport_attempts + 1):
        try:
            return request_trace(client, model, question, max_tokens)
        except Exception as error:
            if transport_attempt == max_transport_attempts:
                raise RuntimeError(
                    f"OpenRouter request failed after {max_transport_attempts} transport attempts: "
                    f"{type(error).__name__}"
                ) from error
            time.sleep(min(2**transport_attempt, 30) + random.random())
    raise AssertionError("unreachable")


def process_problem(
    problem: MathProblem,
    *,
    model: str,
    cache: JsonlAttemptCache,
    grader: ProcessPoolExecutor,
    max_answer_attempts: int,
    max_tokens: int,
    cache_only: bool,
) -> dict[str, Any]:
    client = None
    if not cache_only:
        client = OpenAI(
            api_key=os.environ["OPENROUTER_API_KEY"],
            base_url="https://openrouter.ai/api/v1",
        )
    attempts = []
    for attempt_number in range(1, max_answer_attempts + 1):
        attempt = cache.get(problem.problem_id, attempt_number)
        if attempt is None:
            if cache_only:
                raise FileNotFoundError(
                    f"missing cached attempt {problem.problem_id}/{attempt_number}"
                )
            try:
                assert client is not None
                response = call_with_transport_retries(
                    client, model, problem.question, max_tokens
                )
                grade = grader.submit(
                    grade_math_output_worker,
                    response["trace_text"],
                    problem.gold_answer,
                ).result()
                attempt = {
                    "problem_id": problem.problem_id,
                    "source_index": problem.source_index,
                    "level": problem.level,
                    "subject": problem.subject,
                    "attempt_number": attempt_number,
                    "teacher_model_requested": model,
                    "requested_at_utc": datetime.now(timezone.utc).isoformat(),
                    **response,
                    "gold_answer": problem.gold_answer,
                    **grade,
                }
            except Exception as error:
                attempt = {
                    "problem_id": problem.problem_id,
                    "source_index": problem.source_index,
                    "level": problem.level,
                    "subject": problem.subject,
                    "attempt_number": attempt_number,
                    "teacher_model_requested": model,
                    "requested_at_utc": datetime.now(timezone.utc).isoformat(),
                    "error_type": type(error).__name__,
                    "is_correct": False,
                    "parsed": False,
                    "grade_status": "request_or_grade_error",
                }
            cache.append(attempt)
        attempts.append(attempt)
        if attempt.get("is_correct"):
            return {"problem": problem, "retained": attempt, "attempts": attempts}
    return {"problem": problem, "retained": None, "attempts": attempts}


def load_math_problems(parquet_path: Path, limit: int | None) -> list[MathProblem]:
    frame = pd.read_parquet(parquet_path)
    required = {"problem", "solution", "level", "type"}
    if not required.issubset(frame.columns):
        raise ValueError(f"MATH parquet lacks columns {sorted(required - set(frame.columns))}")
    if limit is not None:
        if not 0 < limit <= len(frame):
            raise ValueError("limit must be within the MATH split")
        frame = frame.iloc[:limit]
    problems = []
    for index, row in frame.iterrows():
        source_index = int(index)
        if source_index in MATH_GOLD_OVERRIDES:
            gold_answer = MATH_GOLD_OVERRIDES[source_index]
        else:
            gold_answer = extract_last_boxed_answer(str(row["solution"]))
        problems.append(
            MathProblem(
                problem_id=f"math_train_{source_index:05d}",
                source_index=source_index,
                question=str(row["problem"]),
                gold_solution=str(row["solution"]),
                gold_answer=gold_answer,
                level=str(row["level"]),
                subject=str(row["type"]),
            )
        )
    return problems


def enrich_retained(problem: MathProblem, attempt: dict[str, Any], tokenizer) -> dict[str, Any]:
    trace = attempt["trace_text"]
    lines, char_spans, blank_lines, raw_step_count, merged_fragment_count = split_and_merge_steps(trace)
    token_spans = token_spans_from_chars(trace, char_spans, tokenizer)
    standard_messages = [
        {"role": "user", "content": problem.question},
        {"role": "assistant", "content": trace},
    ]
    pause_trace = insert_pause_before_steps(trace, char_spans, k=8)
    pause_messages = [
        {"role": "user", "content": problem.question},
        {"role": "assistant", "content": pause_trace},
    ]
    split_status = "merged_fragments" if merged_fragment_count else "ok"
    if len(lines) <= 1:
        split_status = "unbreakable_single_step"
    return {
        "problem_id": problem.problem_id,
        "source_index": problem.source_index,
        "source": "DigitalLearningGmbH/MATH-lighteval:data:train",
        "level": problem.level,
        "subject": problem.subject,
        "question": problem.question,
        "gold_answer": problem.gold_answer,
        "trace_text": trace,
        "step_lines": lines,
        "step_char_spans": char_spans,
        "step_token_spans": token_spans,
        "raw_step_count": raw_step_count,
        "n_steps": len(lines),
        "blank_line_count": blank_lines,
        "merged_fragment_count": merged_fragment_count,
        "split_status": split_status,
        "trace_token_length": len(tokenizer(trace, add_special_tokens=False)["input_ids"]),
        "sft_standard_token_length": len(
            tokenizer.apply_chat_template(standard_messages, add_generation_prompt=False)
        ),
        "sft_pause_uniform_k8_token_length": len(
            tokenizer.apply_chat_template(pause_messages, add_generation_prompt=False)
        ),
        "final_answer": attempt.get("extracted_answer_text"),
        "n_retries": int(attempt["attempt_number"]) - 1,
        "teacher_model_requested": attempt["teacher_model_requested"],
        "teacher_model_returned": attempt.get("response_model"),
        "finish_reason": attempt.get("finish_reason"),
        "usage": attempt.get("usage"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-parquet", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-answer-attempts", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--teacher-model", default="qwen/qwen-2.5-72b-instruct")
    parser.add_argument("--student-tokenizer", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--cache-only", action="store_true")
    parser.add_argument("--num-shards", type=int, default=25)
    parser.add_argument("--shard-index", type=int, required=True)
    args = parser.parse_args()
    if not 1 <= args.workers <= 8:
        raise ValueError("workers must be in [1, 8]")
    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError("shard index out of range")
    if not args.cache_only and not os.environ.get("OPENROUTER_API_KEY"):
        raise RuntimeError("OPENROUTER_API_KEY is not set")

    problems_all = load_math_problems(args.train_parquet, args.limit)
    problems = problems_all[args.shard_index :: args.num_shards]
    if not problems:
        raise ValueError("empty shard")
    tokenizer_path = resolve_local_hf_snapshot(args.student_tokenizer)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    tokenizer.add_special_tokens({"additional_special_tokens": ["<pause>"]})

    shard_dir = args.output_dir / "shards" / f"shard_{args.shard_index:03d}"
    cache_path = args.output_dir / "cache" / f"shard_{args.shard_index:03d}_raw_attempts.jsonl"
    shard_dir.mkdir(parents=True, exist_ok=True)
    cache = JsonlAttemptCache(cache_path)
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "DigitalLearningGmbH/MATH-lighteval",
        "train_parquet": str(args.train_parquet.resolve()),
        "selected_problem_count": len(problems_all),
        "num_shards": args.num_shards,
        "shard_index": args.shard_index,
        "shard_problem_count": len(problems),
        "workers": args.workers,
        "max_answer_attempts": args.max_answer_attempts,
        "max_tokens": args.max_tokens,
        "teacher_model": args.teacher_model,
        "student_tokenizer": args.student_tokenizer,
        "student_tokenizer_resolved": tokenizer_path,
        "gold_answer_overrides": {str(key): value for key, value in MATH_GOLD_OVERRIDES.items()},
        "problem_ids": [problem.problem_id for problem in problems],
    }
    atomic_write_json(shard_dir / "manifest.json", manifest)

    context = multiprocessing.get_context("spawn")
    results = []
    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=context,
        initializer=initialize_math_grader_worker,
    ) as grader:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {
                executor.submit(
                    process_problem,
                    problem,
                    model=args.teacher_model,
                    cache=cache,
                    grader=grader,
                    max_answer_attempts=args.max_answer_attempts,
                    max_tokens=args.max_tokens,
                    cache_only=args.cache_only,
                ): problem
                for problem in problems
            }
            for completed, future in enumerate(as_completed(futures), start=1):
                result = future.result()
                results.append(result)
                print(
                    f"completed={completed}/{len(problems)} "
                    f"problem_id={result['problem'].problem_id} "
                    f"level={result['problem'].level} retained={result['retained'] is not None}",
                    flush=True,
                )
    results.sort(key=lambda item: item["problem"].source_index)
    retained = [
        enrich_retained(item["problem"], item["retained"], tokenizer)
        for item in results
        if item["retained"] is not None
    ]
    failed = [
        {
            "problem_id": item["problem"].problem_id,
            "source_index": item["problem"].source_index,
            "level": item["problem"].level,
            "subject": item["problem"].subject,
            "question": item["problem"].question,
            "gold_answer": item["problem"].gold_answer,
            "attempts": len(item["attempts"]),
        }
        for item in results
        if item["retained"] is None
    ]
    write_jsonl(shard_dir / "retained_traces.jsonl", retained)
    write_jsonl(shard_dir / "failed_problems.jsonl", failed)
    levels = sorted({problem.level for problem in problems})
    summary = {
        **manifest,
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "attempted_problems": len(problems),
        "retained_problems": len(retained),
        "failed_problems": len(failed),
        "retention_rate": len(retained) / len(problems),
        "retention_by_level": {
            level: {
                "attempted": sum(problem.level == level for problem in problems),
                "retained": sum(row["level"] == level for row in retained),
            }
            for level in levels
        },
        "step_count_distribution": percentile_summary([row["n_steps"] for row in retained]),
        "sft_standard_token_length_distribution": percentile_summary(
            [row["sft_standard_token_length"] for row in retained]
        ),
        "cache_file": str(cache_path.resolve()),
    }
    for level_row in summary["retention_by_level"].values():
        level_row["retention_rate"] = level_row["retained"] / level_row["attempted"]
    atomic_write_json(shard_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
