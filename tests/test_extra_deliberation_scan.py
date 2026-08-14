import pytest

from src.extra_deliberation_scan import (
    CONTINUE_INSTRUCTION,
    build_control_messages,
    build_treatment_continuation_messages,
    build_treatment_review_messages,
    eligible_boundaries,
    macro_stratified_effect,
    select_stratified_anchors,
)


def _anchor(problem_id, level, outcome, text):
    return {
        "problem_id": problem_id,
        "level": level,
        "outcome": outcome,
        "sample_index": 0,
        "truncated": False,
        "question": f"Question {problem_id}",
        "gold_answer": "1",
        "generation_without_pauses": text,
    }


def test_eligible_boundaries_stop_before_boxed_answer():
    text = (
        "First derive x.\n"
        "\\[\n"
        "x=1\n"
        "\\]\n"
        "Check the substitution.\n"
        "Therefore \\boxed{1}.\n"
        "Trailing prose."
    )

    boundaries = eligible_boundaries(text)

    assert [row["step_text"] for row in boundaries] == [
        "First derive x.",
        "\\[\nx=1\n\\]",
        "Check the substitution.",
    ]
    assert all("\\boxed" not in row["prefix"] for row in boundaries)
    assert boundaries[-1]["relative_depth"] == pytest.approx(3 / 5)


def test_select_stratified_anchors_is_exact_and_deterministic():
    rows = []
    for level in range(1, 6):
        for outcome in ("correct", "wrong"):
            for index in range(4):
                rows.append(
                    _anchor(
                        f"l{level}_{outcome}_{index}",
                        f"Level {level}",
                        outcome,
                        "Reason one.\nReason two.\n\\boxed{1}",
                    )
                )
    rows.append(
        {
            **_anchor(
                "ignored_other_sample",
                "Level 1",
                "correct",
                "Reason one.\nReason two.\n\\boxed{1}",
            ),
            "sample_index": 1,
        }
    )

    first = select_stratified_anchors(rows, per_stratum=2, seed=17)
    second = select_stratified_anchors(list(reversed(rows)), per_stratum=2, seed=17)

    assert [row["problem_id"] for row in first] == [row["problem_id"] for row in second]
    assert len(first) == 20
    counts = {}
    for row in first:
        counts[(row["level"], row["anchor_outcome"])] = (
            counts.get((row["level"], row["anchor_outcome"]), 0) + 1
        )
        assert row["boundaries"]
    assert set(counts.values()) == {2}


def test_prompts_share_prefix_and_never_construct_pause_token():
    question = "Find x."
    prefix = "We first isolate the variable."
    review = "The algebra is consistent; next divide both sides."

    control = build_control_messages(question, prefix)
    review_messages = build_treatment_review_messages(question, prefix)
    treatment = build_treatment_continuation_messages(question, prefix, review)

    assert control[:2] == review_messages[:2] == treatment[:2]
    assert control[-1]["content"] == treatment[-1]["content"] == CONTINUE_INSTRUCTION
    assert treatment[-2] == {"role": "assistant", "content": review}
    assert "<pause>" not in repr((control, review_messages, treatment))


def test_macro_stratified_effect_averages_within_problem_before_strata():
    rows = [
        {"problem_id": "a", "level": "Level 1", "anchor_outcome": "wrong", "delta": 1},
        {"problem_id": "a", "level": "Level 1", "anchor_outcome": "wrong", "delta": -1},
        {"problem_id": "b", "level": "Level 1", "anchor_outcome": "wrong", "delta": 1},
        {"problem_id": "c", "level": "Level 2", "anchor_outcome": "correct", "delta": -1},
    ]

    summary = macro_stratified_effect(rows)

    assert summary["problem_effects"] == {"a": 0.0, "b": 1.0, "c": -1.0}
    assert summary["stratum_effects"] == {
        "Level 1|wrong": 0.5,
        "Level 2|correct": -1.0,
    }
    assert summary["macro_effect"] == pytest.approx(-0.25)
