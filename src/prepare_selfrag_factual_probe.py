#!/usr/bin/env python3
"""Prepare a distribution-valid factual manifest for the Self-RAG token probe."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


SEED = 20260809
N_PER_DATASET = 100
MODEL_ID = "selfrag/selfrag_llama2_7b"
FEVER_INSTRUCTION = (
    "Is the following statement correct or not? Say true if it's correct; "
    "otherwise say false."
)
ARC_INSTRUCTION = (
    "Given four answer candidates, A, B, C and D, choose the best answer choice."
)
EXPECTED_SHA256 = {
    "popqa": "3b9ae00ff8ad42995bf5b0f7c5b920e369c8be2c2f2772d3a8cf728d4795efc3",
    "pubhealth": "64d854f919f21be94862935ee0354c451b13088a4302d7c8f87c71cb3b2cc9c0",
    "arc_challenge": "6aeb8fb5694dc5cdc9c9e1ebf5c0d31289b18e4dfa7e5bdaa97a6e397be2c34a",
    "selfrag_train": "c58e3687be56240ee3b6876f954723dcc1d572f94bb29def40be7d3c3cc26ef1",
}
SOURCE_URLS = {
    "popqa": (
        "https://huggingface.co/datasets/RAGLAB/data/resolve/main/"
        "eval_datasets/PopQA/popqa_longtail_w_gs.jsonl"
    ),
    "pubhealth": (
        "https://huggingface.co/datasets/RAGLAB/data/resolve/main/"
        "eval_datasets/PubHealth/health_claims_processed.jsonl"
    ),
    "arc_challenge": (
        "https://huggingface.co/datasets/RAGLAB/data/resolve/main/"
        "eval_datasets/Arc_Challenge/arc_challenge_processed.jsonl"
    ),
    "selfrag_train": (
        "https://huggingface.co/datasets/selfrag/selfrag_train_data/"
        "resolve/main/train.jsonl"
    ),
}
SOURCE_PROVENANCE = {
    "popqa": (
        "RAGLAB/data mirror using the original Self-RAG filename and ctxs schema; "
        "the official README Drive bundle returned HTTP 404 on 2026-08-09"
    ),
    "pubhealth": (
        "RAGLAB/data mirror using the original Self-RAG filename and ctxs schema; "
        "the official README Drive bundle returned HTTP 404 on 2026-08-09"
    ),
    "arc_challenge": (
        "RAGLAB/data mirror using the original Self-RAG filename and ctxs schema; "
        "the official README Drive bundle returned HTTP 404 on 2026-08-09"
    ),
    "selfrag_train": "official selfrag/selfrag_train_data Hugging Face release",
}
OFFICIAL_README = "https://github.com/AkariAsai/self-rag#inference"


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open() as handle:
        for line_number, line in enumerate(handle, start=1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(f"invalid JSON at {path}:{line_number}") from error


def write_json_atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_text(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value or "")).casefold()
    return " ".join(
        "".join(character if character.isalnum() else " " for character in text).split()
    )


def normalized_digest(value: Any) -> str | None:
    normalized = normalize_text(value)
    if not normalized:
        return None
    return hashlib.sha256(normalized.encode()).hexdigest()


def stable_key(dataset: str, source_id: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}:{dataset}:{source_id}".encode()).hexdigest()


def paragraph(ctx: dict[str, Any]) -> str:
    return f"{str(ctx.get('title', '')).strip()}\n{str(ctx.get('text', '')).strip()}".strip()


def answer_aliases(values: Iterable[Any]) -> list[str]:
    aliases = sorted(
        {
            normalize_text(value)
            for value in values
            if len(normalize_text(value).replace(" ", "")) >= 2
        },
        key=lambda value: (-len(value), value),
    )
    return aliases


def contains_alias(text: str, aliases: Iterable[str]) -> bool:
    padded = f" {normalize_text(text)} "
    return any(f" {alias} " in padded for alias in aliases)


def context_record(ctx: dict[str, Any], *, role: str, rank: int, alias_hit: bool | None) -> dict[str, Any]:
    rendered = paragraph(ctx)
    if not rendered:
        raise ValueError("empty context paragraph")
    return {
        "role": role,
        "rank": rank,
        "source_context_id": str(ctx.get("id", "")),
        "title": str(ctx.get("title", "")),
        "text": str(ctx.get("text", "")),
        "score": ctx.get("score"),
        "paragraph": rendered,
        "paragraph_sha256": hashlib.sha256(rendered.encode()).hexdigest(),
        "gold_alias_present": alias_hit,
    }


def select_popqa_contexts(row: dict[str, Any], ndocs: int = 10) -> list[dict[str, Any]] | None:
    aliases = answer_aliases(row.get("answers", []))
    contexts = list(row.get("ctxs", []))[:ndocs]
    if not aliases or len(contexts) < 2:
        return None
    present: tuple[int, dict[str, Any]] | None = None
    absent: tuple[int, dict[str, Any]] | None = None
    for zero_index, ctx in enumerate(contexts):
        hit = contains_alias(paragraph(ctx), aliases)
        if hit and present is None:
            present = (zero_index + 1, ctx)
        if not hit and absent is None:
            absent = (zero_index + 1, ctx)
    if present is None or absent is None:
        return None
    return [
        context_record(present[1], role="answer_present", rank=present[0], alias_hit=True),
        context_record(absent[1], role="answer_absent", rank=absent[0], alias_hit=False),
    ]


def select_ranked_contexts(row: dict[str, Any]) -> list[dict[str, Any]] | None:
    contexts = list(row.get("ctxs", []))
    if len(contexts) < 5:
        return None
    return [
        context_record(contexts[0], role="rank_1", rank=1, alias_hit=None),
        context_record(contexts[4], role="rank_5", rank=5, alias_hit=None),
    ]


def arc_instruction(row: dict[str, Any]) -> str:
    choices = row.get("choices", {})
    answer_labels: dict[str, str] = {}
    for label, text in zip(choices.get("label", []), choices.get("text", [])):
        label = {"1": "A", "2": "B", "3": "C", "4": "D"}.get(str(label), str(label))
        answer_labels[label] = str(text)
    if not all(label in answer_labels for label in "ABCD"):
        raise ValueError("ARC row does not contain four labeled choices")
    rendered_choices = "".join(f"\n{label}: {answer_labels[label]}" for label in "ABCD")
    return f"{ARC_INSTRUCTION}\n\n### Input:\n{row['question']}{rendered_choices}"


def official_instruction(dataset: str, row: dict[str, Any]) -> str:
    if dataset == "popqa":
        return str(row["question"])
    if dataset == "pubhealth":
        return f"{FEVER_INSTRUCTION}\n\n## Input:\n\n{row['question']}"
    if dataset == "arc_challenge":
        return arc_instruction(row)
    raise ValueError(dataset)


def source_identifier(dataset: str, row: dict[str, Any], source_index: int) -> str:
    if row.get("id") is not None:
        return str(row["id"])
    return f"line_{source_index:05d}_{hashlib.sha256(str(row.get('question', '')).encode()).hexdigest()[:12]}"


def build_train_hashes(path: Path) -> tuple[set[str], Counter[str], int]:
    hashes: set[str] = set()
    dataset_names: Counter[str] = Counter()
    rows = 0
    for row in read_jsonl(path):
        rows += 1
        dataset_names[str(row.get("dataset_name", "<missing>"))] += 1
        for field in ("instruction", "input"):
            digest = normalized_digest(row.get(field))
            if digest is not None:
                hashes.add(digest)
    return hashes, dataset_names, rows


def candidate_from_row(
    dataset: str,
    row: dict[str, Any],
    source_index: int,
    train_hashes: set[str],
) -> tuple[dict[str, Any] | None, str | None]:
    question = str(row.get("question", "")).strip()
    if not question:
        return None, "invalid_schema"
    try:
        instruction = official_instruction(dataset, row)
    except (KeyError, TypeError, ValueError):
        return None, "invalid_schema"
    contexts = (
        select_popqa_contexts(row)
        if dataset == "popqa"
        else select_ranked_contexts(row)
    )
    if contexts is None:
        return None, "context_ineligible"

    query_hash = normalized_digest(question)
    instruction_hash = normalized_digest(instruction)
    if query_hash in train_hashes or instruction_hash in train_hashes:
        return None, "released_train_collision"

    if dataset == "popqa":
        answers = [str(value) for value in row.get("answers", [])]
        metric = "alias_match"
    elif dataset == "pubhealth":
        answers = [str(value).lower() for value in (row.get("output") or row.get("answers") or [])]
        metric = "binary_accuracy"
    else:
        answers = [str(row.get("answerKey", ""))]
        metric = "choice_accuracy"
    if not answers or any(not value for value in answers):
        return None, "invalid_schema"

    source_id = source_identifier(dataset, row, source_index)
    return {
        "problem_id": f"selfrag_{dataset}_{source_id}",
        "dataset": dataset,
        "source_index": source_index,
        "source_id": source_id,
        "question": question,
        "instruction": instruction,
        "answers": answers,
        "metric": metric,
        "contexts": contexts,
    }, None


def quantiles(values: list[int]) -> dict[str, float | int]:
    if not values:
        return {}
    ordered = sorted(values)
    def at(fraction: float) -> int:
        return ordered[min(len(ordered) - 1, math.floor(fraction * (len(ordered) - 1)))]
    return {
        "min": ordered[0],
        "p25": at(0.25),
        "median": statistics.median(ordered),
        "p75": at(0.75),
        "max": ordered[-1],
    }


def prepare(
    *,
    source_dir: Path,
    manifest_path: Path,
    report_json_path: Path,
    report_md_path: Path,
    seed: int = SEED,
    n_per_dataset: int = N_PER_DATASET,
) -> dict[str, Any]:
    paths = {
        "popqa": source_dir / "popqa_longtail_w_gs.jsonl",
        "pubhealth": source_dir / "health_claims_processed.jsonl",
        "arc_challenge": source_dir / "arc_challenge_processed.jsonl",
        "selfrag_train": source_dir / "selfrag_train.jsonl",
    }
    source_metadata: dict[str, Any] = {}
    for name, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(path)
        observed = sha256_file(path)
        if observed != EXPECTED_SHA256[name]:
            raise RuntimeError(f"SHA256 mismatch for {name}: {observed}")
        source_metadata[name] = {
            "path": str(path),
            "url": SOURCE_URLS[name],
            "provenance": SOURCE_PROVENANCE[name],
            "sha256": observed,
            "bytes": path.stat().st_size,
        }

    train_hashes, train_dataset_names, train_rows = build_train_hashes(paths["selfrag_train"])
    source_metadata["selfrag_train"]["rows"] = train_rows
    selected: list[dict[str, Any]] = []
    audits: dict[str, Any] = {}
    seen_queries: set[str] = set()
    for dataset in ("popqa", "pubhealth", "arc_challenge"):
        rows = list(read_jsonl(paths[dataset]))
        reason_counts: Counter[str] = Counter()
        candidates: list[dict[str, Any]] = []
        for source_index, row in enumerate(rows):
            candidate, reason = candidate_from_row(dataset, row, source_index, train_hashes)
            if candidate is None:
                reason_counts[str(reason)] += 1
                continue
            query_digest = normalized_digest(candidate["question"])
            if query_digest in seen_queries:
                reason_counts["duplicate_eval_query"] += 1
                continue
            seen_queries.add(str(query_digest))
            candidates.append(candidate)
        candidates.sort(key=lambda row: stable_key(dataset, row["source_id"], seed))
        if len(candidates) < n_per_dataset:
            raise RuntimeError(
                f"{dataset} has only {len(candidates)} eligible rows; need {n_per_dataset}"
            )
        chosen = candidates[:n_per_dataset]
        selected.extend(chosen)
        context_lengths = [
            len(context["paragraph"])
            for row in chosen
            for context in row["contexts"]
        ]
        role_ranks: dict[str, list[int]] = {}
        for row in chosen:
            for context in row["contexts"]:
                role_ranks.setdefault(context["role"], []).append(context["rank"])
        audits[dataset] = {
            "source_rows": len(rows),
            "eligible_after_exclusions": len(candidates),
            "selected": len(chosen),
            "selection_rate_from_source": len(chosen) / len(rows),
            "exclusions": dict(sorted(reason_counts.items())),
            "context_character_lengths": quantiles(context_lengths),
            "context_rank_by_role": {
                role: dict(Counter(ranks)) for role, ranks in sorted(role_ranks.items())
            },
        }
        source_metadata[dataset]["rows"] = len(rows)

    conditions = ["no_passage_natural"]
    for role_index in (0, 1):
        conditions.extend(
            [
                f"context_{role_index}_natural",
                f"context_{role_index}_forced_relevant",
                f"context_{role_index}_forced_irrelevant",
            ]
        )
    manifest = {
        "schema_version": 2,
        "seed": seed,
        "model_id": MODEL_ID,
        "official_readme": OFFICIAL_README,
        "n_per_dataset": n_per_dataset,
        "conditions": conditions,
        "n_expected_generations": len(selected) * len(conditions),
        "source_metadata": source_metadata,
        "items": selected,
    }
    write_json_atomic(manifest_path, manifest)
    manifest_sha = sha256_file(manifest_path)
    report = {
        "manifest_path": str(manifest_path),
        "manifest_sha256": manifest_sha,
        "seed": seed,
        "n_items": len(selected),
        "n_expected_generations": manifest["n_expected_generations"],
        "datasets": audits,
        "released_train_audit": {
            "rows": train_rows,
            "normalized_unique_instruction_or_input_hashes": len(train_hashes),
            "dataset_name_counts": dict(sorted(train_dataset_names.items())),
            "collision_rule": (
                "exclude when normalized exact question or official formatted instruction "
                "equals a released training instruction or input"
            ),
        },
        "source_metadata": source_metadata,
    }
    write_json_atomic(report_json_path, report)
    lines = [
        "# Self-RAG factual probe data-preparation report",
        "",
        f"- Manifest: `{manifest_path}`",
        f"- Manifest SHA256: `{manifest_sha}`",
        f"- Selection seed: `{seed}`",
        f"- Selected items: {len(selected)} ({n_per_dataset} per dataset)",
        f"- Frozen generation requests: {manifest['n_expected_generations']}",
        f"- Released Self-RAG training rows audited: {train_rows}",
        "",
        "## Dataset retention",
        "",
        "| Dataset | Source | Eligible | Selected | Source-to-selected | Exclusions |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for dataset in ("popqa", "pubhealth", "arc_challenge"):
        audit = audits[dataset]
        exclusions = ", ".join(
            f"{key}={value}" for key, value in audit["exclusions"].items()
        ) or "none"
        lines.append(
            f"| {dataset} | {audit['source_rows']} | {audit['eligible_after_exclusions']} | "
            f"{audit['selected']} | {audit['selection_rate_from_source']:.2%} | {exclusions} |"
        )
    lines.extend(
        [
            "",
            "## Frozen design",
            "",
            "Each item has seven conditions: no-passage natural generation plus natural, "
            "forced `[Relevant]`, and forced `[Irrelevant]` generation for each of two "
            "real retrieved paragraphs. PopQA uses answer-present and answer-absent "
            "paragraphs from the same top-10 retrieval list. PubHealth and ARC-Challenge "
            "use rank-1 and rank-5 paragraphs from the same query.",
            "",
            "All datasets remain separate in analysis. No behavioral output was observed "
            "while selecting this manifest.",
            "",
            "## Source integrity",
            "",
        ]
    )
    for name, metadata in source_metadata.items():
        lines.append(f"- `{name}`: `{metadata['sha256']}` ({metadata['rows']} rows)")
    report_md_path.parent.mkdir(parents=True, exist_ok=True)
    report_md_path.write_text("\n".join(lines) + "\n")
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--report-json", type=Path, required=True)
    parser.add_argument("--report-md", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--n-per-dataset", type=int, default=N_PER_DATASET)
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    result = prepare(
        source_dir=arguments.source_dir,
        manifest_path=arguments.manifest,
        report_json_path=arguments.report_json,
        report_md_path=arguments.report_md,
        seed=arguments.seed,
        n_per_dataset=arguments.n_per_dataset,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
