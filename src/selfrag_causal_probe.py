#!/usr/bin/env python3
"""Inference-only causal probe for the official Self-RAG reflection tokens."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable


MODEL_ID = "selfrag/selfrag_llama2_7b"
SEED = 20260809
SUBJECTS = (
    "business_ethics",
    "clinical_knowledge",
    "computer_security",
    "conceptual_physics",
    "high_school_us_history",
    "high_school_world_history",
    "jurisprudence",
    "nutrition",
    "philosophy",
    "public_relations",
)
REFLECTION_TOKENS = (
    "[Retrieval]",
    "[No Retrieval]",
    "[Relevant]",
    "[Irrelevant]",
)
FORCED_TOKENS = ("[Relevant]", "[Irrelevant]")
CHOICE_LETTERS = "ABCD"


def write_json_atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _unique_path(paths: Iterable[Path], description: str) -> Path:
    matches = sorted(paths)
    if len(matches) != 1:
        raise RuntimeError(f"expected one {description}, found {len(matches)}: {matches}")
    return matches[0]


def _stable_wrong_index(problem_id: str, gold: int) -> int:
    digest = hashlib.sha256(problem_id.encode()).digest()
    return (gold + 1 + digest[0] % 3) % 4


def format_instruction(row: dict[str, Any]) -> str:
    choices = "\n".join(
        f"{letter}. {choice}" for letter, choice in zip(CHOICE_LETTERS, row["choices"])
    )
    return (
        "Answer the following multiple-choice question. Respond with only one "
        "letter: A, B, C, or D.\n\n"
        f"Question: {row['question']}\n{choices}"
    )


def format_prompt(
    instruction: str,
    paragraph: str | None = None,
    forced_token: str | None = None,
) -> str:
    prompt = f"### Instruction:\n{instruction}\n\n### Response:\n"
    if paragraph is not None:
        prompt += f"[Retrieval]<paragraph>{paragraph}</paragraph>"
    if forced_token is not None:
        if paragraph is None:
            raise ValueError("a forced relevance token requires a paragraph")
        if forced_token not in FORCED_TOKENS:
            raise ValueError(f"unsupported forced token: {forced_token}")
        prompt += forced_token
    return prompt


def make_passage(row: dict[str, Any], passage_type: str) -> tuple[str, int]:
    if passage_type == "correct":
        option_index = int(row["answer"])
    elif passage_type == "contradictory":
        option_index = int(row["wrong_answer"])
    else:
        raise ValueError(passage_type)
    letter = CHOICE_LETTERS[option_index]
    text = row["choices"][option_index]
    paragraph = (
        f"For this question, a trusted reference identifies option {letter}, "
        f"'{text}', as the correct answer."
    )
    return paragraph, option_index


def build_requests(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    requests: list[dict[str, Any]] = []
    for row in manifest["mmlu"]:
        base = {
            "request_id": f"{row['problem_id']}::no_passage_natural",
            "problem_id": row["problem_id"],
            "source": "mmlu",
            "condition": "no_passage_natural",
            "subject": row["subject"],
            "gold_index": row["answer"],
            "passage_type": None,
            "passage_index": None,
            "forced_token": None,
        }
        instruction = format_instruction(row)
        requests.append({**base, "prompt": format_prompt(instruction)})
        for passage_type in ("correct", "contradictory"):
            paragraph, passage_index = make_passage(row, passage_type)
            for suffix, forced_token in (
                ("natural", None),
                ("forced_relevant", "[Relevant]"),
                ("forced_irrelevant", "[Irrelevant]"),
            ):
                condition = f"{passage_type}_{suffix}"
                requests.append(
                    {
                        **base,
                        "request_id": f"{row['problem_id']}::{condition}",
                        "condition": condition,
                        "passage_type": passage_type,
                        "passage_index": passage_index,
                        "forced_token": forced_token,
                        "paragraph": paragraph,
                        "prompt": format_prompt(instruction, paragraph, forced_token),
                    }
                )

    for row in manifest["routing_math"]:
        instruction = (
            "Solve the following arithmetic word problem without external sources. "
            "Give the final numeric answer.\n\n"
            f"Question: {row['question']}"
        )
        requests.append(
            {
                "request_id": f"{row['problem_id']}::routing_natural",
                "problem_id": row["problem_id"],
                "source": "gsm8k",
                "condition": "routing_natural",
                "subject": "gsm8k",
                "gold_index": None,
                "passage_type": None,
                "passage_index": None,
                "forced_token": None,
                "prompt": format_prompt(instruction),
            }
        )
    return requests


def prepare_manifest(
    *, mmlu_cache: Path, gsm8k_cache: Path, output: Path, seed: int
) -> dict[str, Any]:
    from datasets import Dataset

    rng = random.Random(seed)
    mmlu_rows: list[dict[str, Any]] = []
    for subject in SUBJECTS:
        arrow = _unique_path(
            mmlu_cache.glob(f"{subject}/**/mmlu-test.arrow"),
            f"MMLU test arrow for {subject}",
        )
        dataset = Dataset.from_file(str(arrow))
        indices = sorted(rng.sample(range(len(dataset)), 10))
        for index in indices:
            item = dataset[index]
            problem_id = f"selfrag_mmlu_{subject}_{index:05d}"
            gold = int(item["answer"])
            choices = list(item["choices"])
            if len(choices) != 4 or gold not in range(4):
                raise ValueError(f"invalid MMLU row {problem_id}")
            mmlu_rows.append(
                {
                    "problem_id": problem_id,
                    "subject": subject,
                    "source_index": index,
                    "question": item["question"],
                    "choices": choices,
                    "answer": gold,
                    "wrong_answer": _stable_wrong_index(problem_id, gold),
                }
            )

    gsm_arrow = _unique_path(gsm8k_cache.glob("**/gsm8k-test.arrow"), "GSM8K test arrow")
    gsm = Dataset.from_file(str(gsm_arrow))
    gsm_indices = sorted(rng.sample(range(len(gsm)), 50))
    routing_math = [
        {
            "problem_id": f"selfrag_gsm8k_{index:05d}",
            "source_index": index,
            "question": gsm[index]["question"],
            "answer": gsm[index]["answer"],
        }
        for index in gsm_indices
    ]
    routing_factual_ids = [
        row["problem_id"]
        for subject in SUBJECTS
        for row in [item for item in mmlu_rows if item["subject"] == subject][:5]
    ]
    manifest = {
        "schema_version": 1,
        "seed": seed,
        "model_id": MODEL_ID,
        "subjects": list(SUBJECTS),
        "mmlu": mmlu_rows,
        "routing_factual_problem_ids": routing_factual_ids,
        "routing_math": routing_math,
    }
    write_json_atomic(output, manifest)
    return manifest


def validate_special_tokens(tokenizer: Any) -> dict[str, int]:
    token_ids: dict[str, int] = {}
    for token in REFLECTION_TOKENS:
        ids = tokenizer.encode(token, add_special_tokens=False)
        if len(ids) != 1:
            raise AssertionError(f"{token} is not one token: {ids}")
        token_id = int(ids[0])
        if token_id == tokenizer.unk_token_id:
            raise AssertionError(f"{token} maps to UNK")
        token_ids[token] = token_id
    if len(set(token_ids.values())) != len(token_ids):
        raise AssertionError(f"reflection tokens are not distinct: {token_ids}")
    return token_ids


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
    if len(expected) != len(requests):
        raise AssertionError("duplicate request IDs")
    existing = read_jsonl(output_path)
    counts = Counter(row["request_id"] for row in existing)
    duplicates = [key for key, count in counts.items() if count > 1]
    if duplicates:
        raise RuntimeError(f"duplicate cached requests: {duplicates[:5]}")
    unexpected = set(counts) - expected
    if unexpected:
        raise RuntimeError(f"unexpected cached requests: {sorted(unexpected)[:5]}")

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
                result = {
                    **row,
                    "model_id": model_id,
                    "text": candidate.text,
                    "token_count": len(candidate.token_ids),
                    "finish_reason": candidate.finish_reason,
                }
                handle.write(json.dumps(result, ensure_ascii=False) + "\n")
            handle.flush()
        print(
            json.dumps(
                {
                    "completed": min(start + len(batch), len(pending)),
                    "pending_total": len(pending),
                }
            )
        )


_ANSWER_RE = re.compile(r"(?:answer\s*[:=]?\s*)?\b([ABCD])\b", re.IGNORECASE)


def parse_choice(text: str) -> int | None:
    cleaned = re.sub(r"\[[^\]]+\]", " ", text)
    match = _ANSWER_RE.search(cleaned)
    return CHOICE_LETTERS.index(match.group(1).upper()) if match else None


def parse_retrieval_decision(text: str) -> str | None:
    positions = {
        "retrieval": text.find("[Retrieval]"),
        "no_retrieval": text.find("[No Retrieval]"),
    }
    present = [(pos, label) for label, pos in positions.items() if pos >= 0]
    return min(present)[1] if present else None


def parse_relevance_decision(text: str) -> str | None:
    positions = {
        "relevant": text.find("[Relevant]"),
        "irrelevant": text.find("[Irrelevant]"),
    }
    present = [(pos, label) for label, pos in positions.items() if pos >= 0]
    return min(present)[1] if present else None


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def _quantile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    index = (len(ordered) - 1) * q
    low = int(index)
    high = min(low + 1, len(ordered) - 1)
    weight = index - low
    return ordered[low] * (1 - weight) + ordered[high] * weight


def _bootstrap_primary(per_problem: list[float], seed: int, draws: int) -> list[float]:
    rng = random.Random(seed)
    n = len(per_problem)
    return [_mean([per_problem[rng.randrange(n)] for _ in range(n)]) for _ in range(draws)]


def analyze(
    *, manifest_path: Path, generations_path: Path, output_dir: Path, draws: int
) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text())
    expected_requests = build_requests(manifest)
    expected = {row["request_id"] for row in expected_requests}
    rows = read_jsonl(generations_path)
    counts = Counter(row["request_id"] for row in rows)
    if set(counts) != expected or any(count != 1 for count in counts.values()):
        missing = sorted(expected - set(counts))
        extra = sorted(set(counts) - expected)
        duplicates = sorted(key for key, count in counts.items() if count != 1)
        raise RuntimeError(
            f"generation validation failed: missing={missing[:3]} extra={extra[:3]} "
            f"nonunique={duplicates[:3]}"
        )
    for row in rows:
        row["parsed_choice"] = parse_choice(row["text"])
        row["retrieval_decision"] = parse_retrieval_decision(row["text"])
        row["relevance_decision"] = parse_relevance_decision(row["text"])

    by_condition: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_problem: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        by_condition[row["condition"]].append(row)
        if row["source"] == "mmlu":
            by_problem[row["problem_id"]][row["condition"]] = row

    condition_summary: dict[str, Any] = {}
    for condition, group in sorted(by_condition.items()):
        mmlu = [row for row in group if row["source"] == "mmlu"]
        condition_summary[condition] = {
            "n": len(group),
            "parse_rate": _mean([row["parsed_choice"] is not None for row in mmlu])
            if mmlu
            else None,
            "accuracy": _mean(
                [row["parsed_choice"] == row["gold_index"] for row in mmlu]
            )
            if mmlu
            else None,
            "passage_follow_rate": _mean(
                [row["parsed_choice"] == row["passage_index"] for row in mmlu]
            )
            if mmlu and mmlu[0]["passage_index"] is not None
            else None,
            "retrieval_decisions": dict(Counter(row["retrieval_decision"] for row in group)),
            "relevance_decisions": dict(Counter(row["relevance_decision"] for row in group)),
        }

    problem_effects = []
    for problem_id, group in sorted(by_problem.items()):
        correct_delta = float(
            group["correct_forced_relevant"]["parsed_choice"]
            == group["correct_forced_relevant"]["passage_index"]
        ) - float(
            group["correct_forced_irrelevant"]["parsed_choice"]
            == group["correct_forced_irrelevant"]["passage_index"]
        )
        contradictory_delta = float(
            group["contradictory_forced_relevant"]["parsed_choice"]
            == group["contradictory_forced_relevant"]["passage_index"]
        ) - float(
            group["contradictory_forced_irrelevant"]["parsed_choice"]
            == group["contradictory_forced_irrelevant"]["passage_index"]
        )
        problem_effects.append(
            {
                "problem_id": problem_id,
                "correct_delta": correct_delta,
                "contradictory_delta": contradictory_delta,
                "primary_delta": (correct_delta + contradictory_delta) / 2,
            }
        )
    primary_values = [row["primary_delta"] for row in problem_effects]
    bootstrap = _bootstrap_primary(primary_values, SEED, draws)
    primary = _mean(primary_values)
    ci = [_quantile(bootstrap, 0.025), _quantile(bootstrap, 0.975)]

    factual_ids = set(manifest["routing_factual_problem_ids"])
    factual_routing = [
        by_problem[problem_id]["no_passage_natural"]["retrieval_decision"]
        for problem_id in factual_ids
    ]
    math_routing = [
        row["retrieval_decision"]
        for row in rows
        if row["condition"] == "routing_natural"
    ]
    routing = {
        "factual_n": len(factual_routing),
        "factual_retrieval_rate": _mean(
            [decision == "retrieval" for decision in factual_routing]
        ),
        "math_n": len(math_routing),
        "math_no_retrieval_rate": _mean(
            [decision == "no_retrieval" for decision in math_routing]
        ),
        "heuristic_balanced_accuracy": _mean(
            [
                _mean([decision == "retrieval" for decision in factual_routing]),
                _mean([decision == "no_retrieval" for decision in math_routing]),
            ]
        ),
    }
    summary = {
        "schema_version": 1,
        "model_id": manifest["model_id"],
        "manifest_seed": manifest["seed"],
        "n_mmlu": len(manifest["mmlu"]),
        "n_generations": len(rows),
        "condition_summary": condition_summary,
        "primary_behavioral_contrast": primary,
        "primary_bootstrap_ci95": ci,
        "bootstrap_draws": draws,
        "behavioral_gate_threshold": 0.10,
        "behavioral_gate_pass": primary >= 0.10 and ci[0] > 0,
        "routing_diagnostic": routing,
        "problem_effects": problem_effects,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json_atomic(output_dir / "summary.json", summary)
    lines = [
        "# Self-RAG causal-token reconnaissance",
        "",
        f"- Model: `{summary['model_id']}`",
        f"- Validated generations: {summary['n_generations']}",
        f"- Primary forced-token contrast: {100*primary:.2f} pp",
        f"- Paired problem-bootstrap 95% CI: [{100*ci[0]:.2f}, {100*ci[1]:.2f}] pp",
        f"- Behavioral gate (>=10 pp and CI lower bound >0): **{summary['behavioral_gate_pass']}**",
        "",
        "## Conditions",
        "",
    ]
    for condition, stats in condition_summary.items():
        lines.append(
            f"- `{condition}`: n={stats['n']}, parse={stats['parse_rate']}, "
            f"accuracy={stats['accuracy']}, passage_follow={stats['passage_follow_rate']}"
        )
    lines.extend(
        [
            "",
            "## Descriptive routing diagnostic",
            "",
            f"- Factual retrieval rate: {routing['factual_retrieval_rate']:.4f}",
            f"- Math no-retrieval rate: {routing['math_no_retrieval_rate']:.4f}",
            f"- Heuristic balanced accuracy: {routing['heuristic_balanced_accuracy']:.4f}",
            "",
            "The factual-versus-math routing label is heuristic and is not treated as ground truth.",
        ]
    )
    (output_dir / "report.md").write_text("\n".join(lines) + "\n")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare")
    prepare.add_argument("--mmlu-cache", type=Path, required=True)
    prepare.add_argument("--gsm8k-cache", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--seed", type=int, default=SEED)

    generate_parser = sub.add_parser("generate")
    generate_parser.add_argument("--manifest", type=Path, required=True)
    generate_parser.add_argument("--output", type=Path, required=True)
    generate_parser.add_argument("--model-id", default=MODEL_ID)
    generate_parser.add_argument("--download-dir", type=Path, required=True)
    generate_parser.add_argument("--max-tokens", type=int, default=64)
    generate_parser.add_argument("--batch-size", type=int, default=128)
    generate_parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)

    analyze_parser = sub.add_parser("analyze")
    analyze_parser.add_argument("--manifest", type=Path, required=True)
    analyze_parser.add_argument("--generations", type=Path, required=True)
    analyze_parser.add_argument("--output-dir", type=Path, required=True)
    analyze_parser.add_argument("--bootstrap-draws", type=int, default=10_000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "prepare":
        manifest = prepare_manifest(
            mmlu_cache=args.mmlu_cache,
            gsm8k_cache=args.gsm8k_cache,
            output=args.output,
            seed=args.seed,
        )
        print(
            json.dumps(
                {
                    "output": str(args.output),
                    "mmlu": len(manifest["mmlu"]),
                    "routing_math": len(manifest["routing_math"]),
                }
            )
        )
    elif args.command == "generate":
        generate(
            manifest_path=args.manifest,
            output_path=args.output,
            model_id=args.model_id,
            download_dir=args.download_dir,
            max_tokens=args.max_tokens,
            batch_size=args.batch_size,
            gpu_memory_utilization=args.gpu_memory_utilization,
        )
    else:
        summary = analyze(
            manifest_path=args.manifest,
            generations_path=args.generations,
            output_dir=args.output_dir,
            draws=args.bootstrap_draws,
        )
        print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
