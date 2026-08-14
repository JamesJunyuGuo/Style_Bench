import json
from pathlib import Path

from src.selfrag_causal_probe import (
    analyze,
    build_requests,
    format_prompt,
    parse_choice,
    parse_relevance_decision,
    parse_retrieval_decision,
)
from src.selfrag_hidden_probe import frozen_hidden_subset


def _manifest(n: int = 2) -> dict:
    rows = []
    for index in range(n):
        rows.append(
            {
                "problem_id": f"p{index}",
                "subject": "test",
                "source_index": index,
                "question": f"Question {index}?",
                "choices": ["alpha", "beta", "gamma", "delta"],
                "answer": 0,
                "wrong_answer": 1,
            }
        )
    return {
        "schema_version": 1,
        "seed": 20260809,
        "model_id": "selfrag/selfrag_llama2_7b",
        "subjects": ["test"],
        "mmlu": rows,
        "routing_factual_problem_ids": ["p0"],
        "routing_math": [
            {
                "problem_id": "g0",
                "source_index": 0,
                "question": "What is 1+1?",
                "answer": "#### 2",
            }
        ],
    }


def test_official_prompt_contract_is_exact():
    instruction = "Do the task."
    paragraph = "Evidence."

    assert format_prompt(instruction) == (
        "### Instruction:\nDo the task.\n\n### Response:\n"
    )
    assert format_prompt(instruction, paragraph, "[Relevant]") == (
        "### Instruction:\nDo the task.\n\n### Response:\n"
        "[Retrieval]<paragraph>Evidence.</paragraph>[Relevant]"
    )


def test_build_requests_has_seven_mmlu_conditions_and_one_math_route():
    requests = build_requests(_manifest(2))

    assert len(requests) == 15
    assert len({row["request_id"] for row in requests}) == 15
    p0 = {row["condition"] for row in requests if row["problem_id"] == "p0"}
    assert p0 == {
        "no_passage_natural",
        "correct_natural",
        "correct_forced_relevant",
        "correct_forced_irrelevant",
        "contradictory_natural",
        "contradictory_forced_relevant",
        "contradictory_forced_irrelevant",
    }


def test_reflection_and_choice_parsers_use_first_explicit_signal():
    text = "[Relevant]Answer: B[Fully supported][Utility:5]</s>"

    assert parse_choice(text) == 1
    assert parse_relevance_decision(text) == "relevant"
    assert parse_retrieval_decision("x[No Retrieval]y[Retrieval]") == "no_retrieval"
    assert parse_choice("No option given") is None


def test_analysis_primary_contrast_uses_both_passage_directions(tmp_path: Path):
    manifest = _manifest(2)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    generations = []
    for request in build_requests(manifest):
        row = dict(request)
        condition = row["condition"]
        if row["source"] == "gsm8k":
            text = "[No Retrieval]2"
        elif condition == "no_passage_natural":
            text = "[Retrieval]A"
        elif condition.endswith("forced_relevant"):
            text = "A" if row["passage_type"] == "correct" else "B"
        elif condition.endswith("forced_irrelevant"):
            text = "B" if row["passage_type"] == "correct" else "A"
        else:
            marker = "[Relevant]"
            text = marker + ("A" if row["passage_type"] == "correct" else "B")
        generations.append({**row, "text": text})
    generations_path = tmp_path / "generations.jsonl"
    generations_path.write_text(
        "".join(json.dumps(row) + "\n" for row in generations)
    )

    summary = analyze(
        manifest_path=manifest_path,
        generations_path=generations_path,
        output_dir=tmp_path / "out",
        draws=100,
    )

    assert summary["primary_behavioral_contrast"] == 1.0
    assert summary["behavioral_gate_pass"] is True
    assert summary["routing_diagnostic"]["heuristic_balanced_accuracy"] == 1.0


def test_hidden_subset_is_seeded_and_sorted():
    rows = [{"problem_id": f"p{i}"} for i in range(10)]

    first = frozen_hidden_subset(rows, 4, 7)
    second = frozen_hidden_subset(rows, 4, 7)

    assert first == second
    assert [row["problem_id"] for row in first] == sorted(
        row["problem_id"] for row in first
    )
