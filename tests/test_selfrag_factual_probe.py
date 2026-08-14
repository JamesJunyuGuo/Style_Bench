import json
from pathlib import Path

from src.selfrag_factual_probe import analyze, build_requests, score_completion


def _item(dataset: str, problem_id: str, metric: str, answers: list[str], roles: tuple[str, str]) -> dict:
    return {
        "problem_id": problem_id,
        "dataset": dataset,
        "instruction": "Answer the question.",
        "answers": answers,
        "metric": metric,
        "contexts": [
            {
                "role": role,
                "rank": index + 1,
                "paragraph": f"Paragraph {role}",
                "paragraph_sha256": f"hash-{role}",
                "gold_alias_present": role == "answer_present" if dataset == "popqa" else None,
            }
            for index, role in enumerate(roles)
        ],
    }


def _manifest() -> dict:
    return {
        "schema_version": 2,
        "seed": 20260809,
        "model_id": "selfrag/selfrag_llama2_7b",
        "n_expected_generations": 21,
        "items": [
            _item("popqa", "p", "alias_match", ["Ada Lovelace"], ("answer_present", "answer_absent")),
            _item("pubhealth", "h", "binary_accuracy", ["true"], ("rank_1", "rank_5")),
            _item("arc_challenge", "a", "choice_accuracy", ["C"], ("rank_1", "rank_5")),
        ],
    }


def test_build_requests_has_seven_conditions_per_item():
    requests = build_requests(_manifest())

    assert len(requests) == 21
    assert len({row["request_id"] for row in requests}) == 21
    assert sum(row["forced_token"] == "[Relevant]" for row in requests) == 6


def test_dataset_specific_scorers():
    assert score_completion({"metric": "alias_match", "answers": ["Ada Lovelace"], "text": "[Relevant]Ada Lovelace</s>"})
    assert score_completion({"metric": "binary_accuracy", "answers": ["false"], "text": "[Relevant]REFUTES"})
    assert score_completion({"metric": "choice_accuracy", "answers": ["C"], "text": "[Relevant]Answer: C"})
    assert score_completion({"metric": "choice_accuracy", "answers": ["C"], "text": "No letter"}) is None


def test_analysis_uses_popqa_present_minus_absent_interaction(tmp_path: Path):
    manifest = _manifest()
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    generations = []
    for request in build_requests(manifest):
        condition = request["condition"]
        dataset = request["dataset"]
        if dataset == "popqa":
            if condition == "answer_present_forced_relevant":
                text = "Ada Lovelace"
            elif condition == "answer_present_natural":
                text = "[Relevant]Ada Lovelace"
            elif condition == "answer_absent_natural":
                text = "[Irrelevant]unknown"
            else:
                text = "unknown"
        elif dataset == "pubhealth":
            text = "true"
        else:
            text = "C"
        generations.append({**request, "text": text, "finish_reason": "stop", "token_count": 1})
    generations_path = tmp_path / "generations.jsonl"
    generations_path.write_text("".join(json.dumps(row) + "\n" for row in generations))

    summary = analyze(
        manifest_path=manifest_path,
        generations_path=generations_path,
        output_dir=tmp_path / "out",
        draws=100,
    )

    assert summary["dataset_effects"]["popqa"]["point_estimates"]["delta_primary_context"] == 1.0
    assert summary["dataset_effects"]["popqa"]["point_estimates"]["causal_interaction"] == 1.0
    assert summary["popqa_behavioral_gate"]["pass"] is True
