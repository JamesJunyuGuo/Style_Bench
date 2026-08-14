import pytest
from types import SimpleNamespace

import src.openrouter_deliberation_scan as scan

from src.openrouter_deliberation_scan import (
    CONTINUE_INSTRUCTION,
    REVIEW_END_MARKER,
    build_anchor_messages,
    build_control_messages,
    build_review_messages,
    build_treatment_messages,
    safe_error_detail,
    select_representative_boundaries,
)


def _boundaries(count):
    return [
        {
            "boundary_index": index,
            "relative_depth": (index + 1) / (count + 1),
            "prefix": f"prefix through step {index}",
            "step_text": f"step {index}",
            "merged_step_count": count + 1,
        }
        for index in range(count)
    ]


@pytest.mark.parametrize("available,expected", [(1, 1), (2, 2), (4, 4), (19, 4)])
def test_representative_boundaries_select_at_most_four_unique_positions(available, expected):
    selected = select_representative_boundaries(_boundaries(available), count=4)

    assert len(selected) == expected
    assert len({row["boundary_index"] for row in selected}) == expected
    assert [row["position_slot"] for row in selected] == list(range(expected))
    assert all(0.0 < row["target_relative_depth"] < 1.0 for row in selected)


def test_representative_boundaries_cover_trajectory_in_order():
    selected = select_representative_boundaries(_boundaries(19), count=4)

    assert [row["boundary_index"] for row in selected] == [3, 7, 11, 15]
    assert [row["target_relative_depth"] for row in selected] == pytest.approx(
        [0.2, 0.4, 0.6, 0.8]
    )


def test_prompts_use_same_prefix_and_structured_completed_review():
    question = "Find x."
    prefix = "We isolate x."
    review = f"CURRENT SUBGOAL: isolate x\nCHECK: valid\nNEXT ACTION: divide\n{REVIEW_END_MARKER}"

    anchor = build_anchor_messages(question)
    control = build_control_messages(question, prefix)
    review_messages = build_review_messages(question, prefix)
    treatment = build_treatment_messages(question, prefix, review)

    assert anchor[-1] == {"role": "user", "content": question}
    assert control[:2] == review_messages[:2] == treatment[:2]
    assert control[-1]["content"] == treatment[-1]["content"] == CONTINUE_INSTRUCTION
    assert treatment[-2] == {"role": "assistant", "content": review}
    assert REVIEW_END_MARKER in review_messages[-1]["content"]
    assert "<pause>" not in repr((anchor, control, review_messages, treatment))


def test_error_detail_redacts_openrouter_key(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-secret-value")

    detail = safe_error_detail(RuntimeError("failed with test-secret-value"))

    assert "test-secret-value" not in detail
    assert "<REDACTED_API_KEY>" in detail


def test_request_uses_model_requested_field(monkeypatch):
    captured = {}

    class FakeCompletions:
        def create(self, **kwargs):
            captured.update(kwargs)
            response = SimpleNamespace(
                id="response-1",
                model="qwen/qwen-2.5-7b-instruct",
                created=1,
                usage=SimpleNamespace(
                    model_dump=lambda **_: {
                        "prompt_tokens": 10,
                        "completion_tokens": 5,
                        "total_tokens": 15,
                    }
                ),
                choices=[
                    SimpleNamespace(
                        finish_reason="stop",
                        message=SimpleNamespace(content="answer"),
                    )
                ],
                model_dump=lambda **_: {},
            )
            return response

    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=FakeCompletions())
    )
    monkeypatch.setattr(scan, "_client", lambda: fake_client)
    task = {
        "stage": "anchor",
        "request_id": "p1",
        "run_seed": 7,
        "model_requested": "qwen/qwen-2.5-7b-instruct",
        "messages": [{"role": "user", "content": "question"}],
        "max_tokens": 32,
        "temperature": 0.7,
        "top_p": 1.0,
    }

    row = scan.request_with_retries(task, attempts=1)

    assert row["status"] == "ok"
    assert captured["model"] == task["model_requested"]
