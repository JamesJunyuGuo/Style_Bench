#!/usr/bin/env python3
"""Resumable GSM8K teacher-trace generation for the smoke and Stage 1 subsets."""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import numpy as np
from datasets import Dataset
from openai import OpenAI
from transformers import AutoTokenizer

from src.local_models import resolve_local_hf_snapshot


NUMBER_RE = re.compile(r"[-+]?\$?\d[\d,]*(?:\.\d+)?(?:/\d+)?")
FINAL_PATTERNS = (
    re.compile(r"(?im)^\s*final\s+answer\s*:\s*(.+?)\s*$"),
    re.compile(r"(?im)^\s*answer\s*:\s*(.+?)\s*$"),
    re.compile(r"####\s*(.+?)\s*$"),
    re.compile(r"\\boxed\{([^{}]+)\}"),
)


@dataclass(frozen=True)
class Problem:
    problem_id: str
    source_index: int
    question: str
    gold_answer_text: str


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def parse_number(text: str) -> Decimal | None:
    match = NUMBER_RE.search(text.replace("−", "-"))
    if match is None:
        return None
    value = match.group(0).replace("$", "").replace(",", "")
    try:
        if "/" in value:
            numerator, denominator = value.split("/", maxsplit=1)
            return Decimal(numerator) / Decimal(denominator)
        return Decimal(value)
    except (InvalidOperation, ZeroDivisionError):
        return None


def extract_answer(trace: str) -> tuple[str | None, Decimal | None, str]:
    for pattern in FINAL_PATTERNS:
        matches = list(pattern.finditer(trace))
        if matches:
            raw = matches[-1].group(1).strip()
            return raw, parse_number(raw), "explicit_final_marker"
    numbers = NUMBER_RE.findall(trace)
    if numbers:
        raw = numbers[-1]
        return raw, parse_number(raw), "last_number_fallback"
    return None, None, "unparseable"


def gold_number(answer_text: str) -> Decimal:
    raw = answer_text.rsplit("####", maxsplit=1)[-1]
    parsed = parse_number(raw)
    if parsed is None:
        raise ValueError(f"Could not parse GSM8K gold answer: {answer_text!r}")
    return parsed


OPENING_MATH_DELIMITERS = {r"\[", r"\("}
CLOSING_MATH_DELIMITERS = {r"\]", r"\)"}
SYMMETRIC_MATH_DELIMITERS = {"$$", "$"}


def math_delimiter_role(line: str) -> str | None:
    stripped = line.strip()
    if stripped in OPENING_MATH_DELIMITERS:
        return "opening"
    if stripped in CLOSING_MATH_DELIMITERS:
        return "closing"
    if stripped in SYMMETRIC_MATH_DELIMITERS:
        return "symmetric"
    if re.fullmatch(r"\\begin\{[^{}]+\}", stripped):
        return "opening"
    if re.fullmatch(r"\\end\{[^{}]+\}", stripped):
        return "closing"
    return None


def should_merge_line(line: str) -> bool:
    return math_delimiter_role(line) is not None or sum(character.isalnum() for character in line) < 3


def split_and_merge_steps(trace: str) -> tuple[list[str], list[list[int]], int, int, int]:
    raw_steps: list[dict[str, Any]] = []
    for match in re.finditer(r"[^\r\n]+", trace):
        raw = match.group(0)
        left_trim = len(raw) - len(raw.lstrip())
        stripped = raw.strip()
        if not stripped:
            continue
        start = match.start() + left_trim
        raw_steps.append({"text": stripped, "start": start, "end": start + len(stripped)})
    blank_lines = sum(1 for line in trace.splitlines() if not line.strip())
    merged_steps: list[dict[str, Any]] = []
    pending_prefixes: list[dict[str, Any]] = []
    merged_fragment_count = 0

    for step in raw_steps:
        if not should_merge_line(step["text"]):
            if pending_prefixes:
                step = {
                    "text": "\n".join([prefix["text"] for prefix in pending_prefixes] + [step["text"]]),
                    "start": pending_prefixes[0]["start"],
                    "end": step["end"],
                }
                pending_prefixes = []
            merged_steps.append(step)
            continue

        merged_fragment_count += 1
        role = math_delimiter_role(step["text"])
        symmetric_is_closing = (
            role == "symmetric"
            and merged_steps
            and merged_steps[-1]["text"].splitlines()[0] == step["text"]
            and merged_steps[-1]["text"].count(step["text"]) % 2 == 1
        )
        if (role == "opening" or role == "symmetric") and not symmetric_is_closing:
            pending_prefixes.append(step)
        elif role is None and pending_prefixes:
            # A short formula can be the content bracketed by a pending math
            # opener (for example ``\\[\nx = 1\n\\]``).  It must anchor a
            # new step here; attaching it to the preceding content while
            # leaving the opener pending creates overlapping character spans.
            merged_steps.append(
                {
                    "text": "\n".join([prefix["text"] for prefix in pending_prefixes] + [step["text"]]),
                    "start": pending_prefixes[0]["start"],
                    "end": step["end"],
                }
            )
            pending_prefixes = []
        elif merged_steps:
            merged_steps[-1]["text"] += "\n" + step["text"]
            merged_steps[-1]["end"] = step["end"]
        else:
            # A leading merge-only fragment has no left neighbor, so retain it
            # as a prefix for the next content line.
            pending_prefixes.append(step)

    if pending_prefixes:
        if merged_steps:
            merged_steps[-1]["text"] += "\n" + "\n".join(step["text"] for step in pending_prefixes)
            merged_steps[-1]["end"] = pending_prefixes[-1]["end"]
        else:
            merged_steps.extend(pending_prefixes)

    lines = [step["text"] for step in merged_steps]
    spans = [[step["start"], step["end"]] for step in merged_steps]
    return lines, spans, blank_lines, len(raw_steps), merged_fragment_count


def token_spans_from_chars(trace: str, char_spans: list[list[int]], tokenizer) -> list[list[int]]:
    encoded = tokenizer(trace, add_special_tokens=False, return_offsets_mapping=True)
    offsets = encoded["offset_mapping"]
    token_spans: list[list[int]] = []
    for char_start, char_end in char_spans:
        overlapping = [
            index
            for index, (token_start, token_end) in enumerate(offsets)
            if token_end > char_start and token_start < char_end
        ]
        if not overlapping:
            token_spans.append([0, 0])
        else:
            token_spans.append([overlapping[0], overlapping[-1] + 1])
    return token_spans


def insert_pause_before_steps(trace: str, char_spans: list[list[int]], k: int) -> str:
    pieces = []
    cursor = 0
    pause_prefix = "<pause>" * k
    for start, _ in char_spans:
        pieces.append(trace[cursor:start])
        pieces.append(pause_prefix)
        cursor = start
    pieces.append(trace[cursor:])
    return "".join(pieces)


def build_prompt(question: str) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You are a careful mathematics teacher. Solve the problem correctly. "
                "Write each reasoning step on its own non-empty line. Do not combine multiple "
                "steps on one line. End with exactly: Final answer: <number>."
            ),
        },
        {"role": "user", "content": question},
    ]


def request_trace(client: OpenAI, model: str, question: str, max_tokens: int) -> dict[str, Any]:
    response = client.chat.completions.create(
        model=model,
        messages=build_prompt(question),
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


def call_with_transport_retries(client: OpenAI, model: str, question: str, max_tokens: int) -> dict[str, Any]:
    for transport_attempt in range(1, 6):
        try:
            return request_trace(client, model, question, max_tokens)
        except Exception as error:
            if transport_attempt == 5:
                raise RuntimeError(
                    f"OpenRouter request failed after 5 transport attempts: {type(error).__name__}"
                ) from error
            time.sleep(min(2**transport_attempt, 30) + random.random())
    raise AssertionError("unreachable")


def process_problem(
    problem: Problem,
    *,
    model: str,
    cache_dir: Path,
    max_answer_attempts: int,
    max_tokens: int,
    cache_only: bool,
) -> dict[str, Any]:
    client = None
    if not cache_only:
        client = OpenAI(api_key=os.environ["OPENROUTER_API_KEY"], base_url="https://openrouter.ai/api/v1")
    expected = gold_number(problem.gold_answer_text)
    attempts = []
    for attempt_number in range(1, max_answer_attempts + 1):
        cache_path = cache_dir / problem.problem_id / f"attempt_{attempt_number}.json"
        if cache_path.exists():
            attempt = json.loads(cache_path.read_text(encoding="utf-8"))
        else:
            if cache_only:
                raise FileNotFoundError(f"Missing required cached attempt: {cache_path}")
            try:
                assert client is not None
                response = call_with_transport_retries(client, model, problem.question, max_tokens)
                raw_answer, parsed_answer, extraction = extract_answer(response["trace_text"])
                attempt = {
                    "problem_id": problem.problem_id,
                    "source_index": problem.source_index,
                    "attempt_number": attempt_number,
                    "teacher_model_requested": model,
                    "requested_at_utc": datetime.now(timezone.utc).isoformat(),
                    **response,
                    "extracted_answer_text": raw_answer,
                    "extracted_answer": str(parsed_answer) if parsed_answer is not None else None,
                    "gold_answer": str(expected),
                    "answer_extraction": extraction,
                    "is_correct": parsed_answer == expected,
                }
            except Exception as error:
                attempt = {
                    "problem_id": problem.problem_id,
                    "source_index": problem.source_index,
                    "attempt_number": attempt_number,
                    "teacher_model_requested": model,
                    "requested_at_utc": datetime.now(timezone.utc).isoformat(),
                    "error_type": type(error).__name__,
                    "is_correct": False,
                }
            atomic_write_json(cache_path, attempt)
        attempts.append(attempt)
        if attempt.get("is_correct"):
            return {"problem": problem, "retained": attempt, "attempts": attempts}
    return {"problem": problem, "retained": None, "attempts": attempts}


def find_cached_gsm8k_train() -> Path:
    cache_root = Path(os.environ.get("HF_DATASETS_CACHE", Path.home() / ".cache/huggingface/datasets"))
    candidates = list(cache_root.glob("openai___gsm8k/main/*/*/gsm8k-train.arrow"))
    if not candidates:
        raise FileNotFoundError(f"No cached GSM8K train Arrow file under {cache_root}")
    return max(candidates, key=lambda path: path.stat().st_mtime)


def load_problems(limit: int, seed: int) -> tuple[list[Problem], Path]:
    arrow_path = find_cached_gsm8k_train()
    dataset = Dataset.from_file(str(arrow_path))
    if limit > len(dataset):
        raise ValueError(f"Requested {limit} examples from dataset of length {len(dataset)}")
    rng = np.random.default_rng(seed)
    indices = sorted(int(index) for index in rng.choice(len(dataset), size=limit, replace=False))
    problems = [
        Problem(
            problem_id=f"gsm8k_train_{index:05d}",
            source_index=index,
            question=dataset[index]["question"],
            gold_answer_text=dataset[index]["answer"],
        )
        for index in indices
    ]
    return problems, arrow_path


def percentile_summary(values: list[int]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "min": None, "p50": None, "p90": None, "p95": None, "p99": None, "max": None}
    array = np.asarray(values)
    return {
        "count": len(values),
        "min": int(array.min()),
        "p50": float(np.percentile(array, 50)),
        "p90": float(np.percentile(array, 90)),
        "p95": float(np.percentile(array, 95)),
        "p99": float(np.percentile(array, 99)),
        "max": int(array.max()),
    }


def enrich_retained(problem: Problem, attempt: dict[str, Any], tokenizer) -> dict[str, Any]:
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
    trace_tokens = tokenizer(trace, add_special_tokens=False)["input_ids"]
    standard_sft_tokens = tokenizer.apply_chat_template(standard_messages, add_generation_prompt=False)
    pause_sft_tokens = tokenizer.apply_chat_template(pause_messages, add_generation_prompt=False)

    split_status = "merged_fragments" if merged_fragment_count else "ok"
    if len(lines) <= 1:
        split_status = "unbreakable_single_step"

    return {
        "problem_id": problem.problem_id,
        "source_index": problem.source_index,
        "source": "openai/gsm8k:main:train",
        "question": problem.question,
        "gold_answer": str(gold_number(problem.gold_answer_text)),
        "trace_text": trace,
        "step_lines": lines,
        "step_char_spans": char_spans,
        "step_token_spans": token_spans,
        "raw_step_count": raw_step_count,
        "n_steps": len(lines),
        "blank_line_count": blank_lines,
        "merged_fragment_count": merged_fragment_count,
        "split_status": split_status,
        "trace_token_length": len(trace_tokens),
        "sft_standard_token_length": len(standard_sft_tokens),
        "sft_pause_uniform_k8_token_length": len(pause_sft_tokens),
        "final_answer": attempt.get("extracted_answer"),
        "n_retries": int(attempt["attempt_number"]) - 1,
        "teacher_model_requested": attempt["teacher_model_requested"],
        "teacher_model_returned": attempt.get("response_model"),
        "finish_reason": attempt.get("finish_reason"),
        "usage": attempt.get("usage"),
    }


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(temporary, path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20260801)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-answer-attempts", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--teacher-model", default="qwen/qwen-2.5-72b-instruct")
    parser.add_argument("--student-tokenizer", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--output-dir", type=Path, default=Path("data/stage1_smoke_100"))
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--cache-only", action="store_true")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    args = parser.parse_args()

    if args.limit not in {100, 3000}:
        raise ValueError("limit must be exactly 100 (smoke) or 3000 (Stage 1 subset)")
    if args.workers < 1 or args.workers > 4:
        raise ValueError("workers must be between 1 and 4")
    if args.num_shards < 1:
        raise ValueError("num_shards must be positive")
    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError("shard_index must be in [0, num_shards)")

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    selected_problems, gsm8k_arrow_path = load_problems(args.limit, args.seed)
    problems = selected_problems[args.shard_index :: args.num_shards]
    if not problems:
        raise ValueError("The requested shard contains no problems")
    student_tokenizer_path = resolve_local_hf_snapshot(args.student_tokenizer)

    result_dir = args.output_dir
    if args.num_shards > 1:
        result_dir = args.output_dir / "shards" / f"shard_{args.shard_index:03d}"

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "limit": args.limit,
        "selected_problem_count": len(selected_problems),
        "seed": args.seed,
        "num_shards": args.num_shards,
        "shard_index": args.shard_index,
        "shard_problem_count": len(problems),
        "workers": args.workers,
        "max_answer_attempts": args.max_answer_attempts,
        "max_tokens": args.max_tokens,
        "teacher_model": args.teacher_model,
        "student_tokenizer": args.student_tokenizer,
        "student_tokenizer_resolved": student_tokenizer_path,
        "gsm8k_train_arrow": str(gsm8k_arrow_path),
        "problem_ids": [problem.problem_id for problem in problems],
    }
    atomic_write_json(result_dir / "manifest.json", manifest)
    if args.prepare_only:
        print(
            json.dumps(
                {
                    "selected": len(selected_problems),
                    "prepared_shard": len(problems),
                    "num_shards": args.num_shards,
                    "shard_index": args.shard_index,
                    "first_problem_id": problems[0].problem_id,
                },
                indent=2,
            )
        )
        return 0

    tokenizer = AutoTokenizer.from_pretrained(student_tokenizer_path, local_files_only=True)
    tokenizer.add_special_tokens({"additional_special_tokens": ["<pause>"]})

    if not args.cache_only and not os.environ.get("OPENROUTER_API_KEY"):
        raise RuntimeError("OPENROUTER_API_KEY is not set")

    results = []
    cache_dir = args.output_dir / "raw"
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        future_to_problem = {
            executor.submit(
                process_problem,
                problem,
                model=args.teacher_model,
                cache_dir=cache_dir,
                max_answer_attempts=args.max_answer_attempts,
                max_tokens=args.max_tokens,
                cache_only=args.cache_only,
            ): problem
            for problem in problems
        }
        for completed, future in enumerate(as_completed(future_to_problem), start=1):
            result = future.result()
            results.append(result)
            print(
                f"completed={completed}/{len(problems)} problem_id={result['problem'].problem_id} "
                f"retained={result['retained'] is not None}",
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
            "attempt_count": len(item["attempts"]),
            "error_types": [attempt.get("error_type") for attempt in item["attempts"] if attempt.get("error_type")],
        }
        for item in results
        if item["retained"] is None
    ]

    write_jsonl(result_dir / "retained_traces.jsonl", retained)
    write_jsonl(result_dir / "failed_problems.jsonl", failed)
    summary = {
        **manifest,
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "attempted_problems": len(results),
        "retained_problems": len(retained),
        "failed_problems": len(failed),
        "retention_rate": len(retained) / len(results),
        "total_api_attempts": sum(len(item["attempts"]) for item in results),
        "retry_count_distribution": percentile_summary([row["n_retries"] for row in retained]),
        "step_count_distribution": percentile_summary([row["n_steps"] for row in retained]),
        "raw_step_count_distribution": percentile_summary([row["raw_step_count"] for row in retained]),
        "merged_fragment_line_total": sum(row["merged_fragment_count"] for row in retained),
        "split_status_counts": {
            status: sum(row["split_status"] == status for row in retained)
            for status in sorted({row["split_status"] for row in retained})
        },
        "trace_token_length_distribution": percentile_summary([row["trace_token_length"] for row in retained]),
        "sft_standard_token_length_distribution": percentile_summary(
            [row["sft_standard_token_length"] for row in retained]
        ),
        "sft_pause_uniform_k8_token_length_distribution": percentile_summary(
            [row["sft_pause_uniform_k8_token_length"] for row in retained]
        ),
    }
    atomic_write_json(result_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
