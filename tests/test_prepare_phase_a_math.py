from src.prepare_phase_a_math import (
    freeze_math_dev,
    measure_training_lengths,
    repair_math_dev,
)


class FakeTokenizer:
    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert tokenize is True
        assert add_generation_prompt is False
        text = " ".join(message["content"] for message in messages)
        pause_count = text.count("<pause>")
        ordinary = text.replace("<pause>", " ").split()
        return list(range(len(ordinary) + pause_count))


def _trace(problem_id: str, n_steps: int) -> dict:
    trace = "\n".join(f"step {index}" for index in range(n_steps))
    spans = []
    cursor = 0
    for line in trace.splitlines():
        spans.append([cursor, cursor + len(line)])
        cursor += len(line) + 1
    return {
        "problem_id": problem_id,
        "question": "question",
        "trace_text": trace,
        "step_char_spans": spans,
        "n_steps": n_steps,
    }


def test_length_audit_measures_uniform_and_top_quarter_k8():
    result = measure_training_lengths(
        [_trace("a", 4), _trace("b", 5)],
        FakeTokenizer(),
        k=8,
        max_length=42,
    )
    assert result["p_max"] == 40
    assert result["arms"]["standard"]["maximum"] == 11
    assert result["arms"]["pause_uniform_k8"]["maximum"] == 51
    assert result["arms"]["top_quarter_k8"]["maximum"] == 27
    assert result["common_overlength_problem_ids"] == ["b"]


def test_dev_freeze_is_deterministic_stratified_and_disjoint():
    rows = [
        {
            "problem": f"Question  {index}",
            "solution": f"work \\boxed{{{index}}}",
            "level": f"Level {(index % 2) + 1}",
            "type": "Algebra",
        }
        for index in range(12)
    ]
    excluded = {"Question 0", "Question 1"}
    first = freeze_math_dev(rows, excluded_questions=excluded, count=4, seed=20260802)
    second = freeze_math_dev(rows, excluded_questions=excluded, count=4, seed=20260802)
    assert first == second
    assert len(first) == 4
    assert {row["level"] for row in first} == {"Level 1", "Level 2"}
    assert not {" ".join(row["question"].split()) for row in first} & excluded
    assert all(row["gold_answer"].isdigit() for row in first)


def test_dev_repair_preserves_clean_rows_and_refills_forbidden_collisions_by_level():
    test_rows = [
        {
            "problem": question,
            "solution": f"work \\boxed{{{index}}}",
            "level": level,
            "type": "Algebra",
        }
        for index, (question, level) in enumerate(
            [
                ("keep one", "Level 1"),
                ("same question", "Level 1"),
                ("graph y = -f(x)", "Level 2"),
                ("replacement one", "Level 1"),
                ("replacement two", "Level 2"),
                ("unused", "Level 2"),
            ]
        )
    ]
    current = [
        {
            "problem_id": f"math_dev_{index:05d}",
            "source_index": index,
            "source": "test",
            "level": test_rows[index]["level"],
            "subject": "Algebra",
            "question": test_rows[index]["problem"],
            "gold_answer": str(index),
        }
        for index in (0, 1, 2)
    ]

    repaired, audit = repair_math_dev(
        current,
        test_rows,
        forbidden_questions={"same   question", "graph y = f(-x)"},
        seed=20260802,
    )

    assert len(repaired) == 3
    assert repaired[0] == current[0]
    assert {row["level"] for row in repaired[1:]} == {"Level 1", "Level 2"}
    assert audit["removed_count"] == 2
    assert audit["replacement_count"] == 2
    assert audit["post_repair_forbidden_overlap_count"] == 0
