from src.adequate_deliberation_scan import (
    REVIEW_END_MARKER,
    build_structured_review_messages,
    build_structured_treatment_messages,
    cross_seed_position_selection,
    review_quality,
)
from src.extra_deliberation_scan import CONTINUE_INSTRUCTION


def test_structured_review_and_treatment_share_prefix_and_continuation():
    question = "Find x."
    prefix = "First isolate x."
    review = (
        "CURRENT SUBGOAL: isolate x\nCHECK: algebra is valid\n"
        f"NEXT ACTION: divide both sides\n{REVIEW_END_MARKER}"
    )

    review_messages = build_structured_review_messages(question, prefix)
    treatment = build_structured_treatment_messages(question, prefix, review)

    assert review_messages[:2] == treatment[:2]
    assert treatment[-2] == {"role": "assistant", "content": review}
    assert treatment[-1]["content"] == CONTINUE_INSTRUCTION
    assert REVIEW_END_MARKER in review_messages[-1]["content"]
    assert "<pause>" not in repr((review_messages, treatment))


def test_review_quality_requires_marker_and_avoids_length_cap():
    rows = [
        {
            "review_text": (
                "CURRENT SUBGOAL: a\nCHECK: b\nNEXT ACTION: c\n"
                f"{REVIEW_END_MARKER}"
            ),
            "review_token_count": 40,
            "review_finish_reason": "stop",
        },
        {
            "review_text": "CURRENT SUBGOAL: a\nCHECK: b\nNEXT ACTION: c",
            "review_token_count": 512,
            "review_finish_reason": "length",
        },
    ]

    quality = review_quality(rows)

    assert quality["end_marker_rate"] == 0.5
    assert quality["cap_rate"] == 0.5
    assert quality["all_headings_rate"] == 1.0
    assert quality["adequacy_gate"] is False


def test_cross_seed_position_selection_uses_other_seeds_only():
    rows = []
    for seed, deltas in ((1, (1, -1)), (2, (1, -1)), (3, (1, -1))):
        for boundary, delta in enumerate(deltas):
            rows.append(
                {
                    "problem_id": "p1",
                    "request_id": f"p1::b{boundary}",
                    "run_seed": seed,
                    "delta": delta,
                }
            )

    summary = cross_seed_position_selection(rows, [1, 2, 3])

    assert len(summary["heldout"]) == 3
    assert all(row["selected_delta"] == 1.0 for row in summary["heldout"])
    assert all(row["unselected_delta"] == -1.0 for row in summary["heldout"])
    assert summary["stable_positive_tail"] is True
