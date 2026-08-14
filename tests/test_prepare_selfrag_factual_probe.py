from src.prepare_selfrag_factual_probe import (
    ARC_INSTRUCTION,
    FEVER_INSTRUCTION,
    candidate_from_row,
    contains_alias,
    normalize_text,
    official_instruction,
    select_popqa_contexts,
)


def _ctx(identifier: int, text: str) -> dict:
    return {"id": identifier, "title": f"Title {identifier}", "text": text, "score": str(identifier)}


def test_normalization_and_alias_matching_are_boundary_aware():
    assert normalize_text("  Café—AU-lait! ") == "café au lait"
    assert contains_alias("A U.S. politician", [normalize_text("politician")])
    assert not contains_alias("The policy changed", [normalize_text("pol")])


def test_popqa_uses_same_query_answer_present_and_absent_contexts():
    row = {
        "answers": ["Ada Lovelace"],
        "ctxs": [
            _ctx(1, "This paragraph is about another person."),
            _ctx(2, "Ada Lovelace wrote about the Analytical Engine."),
        ],
    }
    contexts = select_popqa_contexts(row)

    assert contexts is not None
    assert [context["role"] for context in contexts] == ["answer_present", "answer_absent"]
    assert [context["rank"] for context in contexts] == [2, 1]


def test_official_pubhealth_and_arc_instruction_formats():
    pubhealth = {"question": "The claim."}
    arc = {
        "question": "Which option?",
        "choices": {"label": ["A", "B", "C", "D"], "text": ["one", "two", "three", "four"]},
    }

    assert official_instruction("pubhealth", pubhealth) == (
        f"{FEVER_INSTRUCTION}\n\n## Input:\n\nThe claim."
    )
    assert official_instruction("arc_challenge", arc) == (
        f"{ARC_INSTRUCTION}\n\n### Input:\nWhich option?"
        "\nA: one\nB: two\nC: three\nD: four"
    )


def test_candidate_excludes_normalized_released_train_collision():
    row = {
        "id": 7,
        "question": "Who wrote the work?",
        "answers": ["Ada Lovelace"],
        "ctxs": [
            _ctx(1, "Ada Lovelace wrote the work."),
            _ctx(2, "This is unrelated."),
        ],
    }
    from src.prepare_selfrag_factual_probe import normalized_digest

    candidate, reason = candidate_from_row(
        "popqa", row, 0, {normalized_digest("Who wrote the work?")}
    )

    assert candidate is None
    assert reason == "released_train_collision"
