import pytest

from src.prepare_math500_eval import prepare_rows


def _item(index: int) -> dict:
    return {
        "unique_id": f"uid-{index}",
        "problem": f"question {index}",
        "solution": f"solution {index}",
        "answer": str(index),
        "subject": "Algebra",
        "level": (index % 5) + 1,
    }


def test_prepare_rows_maps_official_math500_schema():
    rows = prepare_rows([_item(0), _item(1)], expected_count=2)
    assert rows == [
        {
            "problem_id": "math500_uid-0",
            "source_index": 0,
            "source_unique_id": "uid-0",
            "source": "HuggingFaceH4/MATH-500:test",
            "level": "Level 1",
            "subject": "Algebra",
            "question": "question 0",
            "gold_answer": "0",
        },
        {
            "problem_id": "math500_uid-1",
            "source_index": 1,
            "source_unique_id": "uid-1",
            "source": "HuggingFaceH4/MATH-500:test",
            "level": "Level 2",
            "subject": "Algebra",
            "question": "question 1",
            "gold_answer": "1",
        },
    ]


def test_prepare_rows_requires_exact_count_and_unique_ids():
    with pytest.raises(ValueError, match="expected 3 MATH-500 rows"):
        prepare_rows([_item(0), _item(1)], expected_count=3)
    duplicate = [_item(0), _item(0)]
    with pytest.raises(ValueError, match="duplicate unique_id"):
        prepare_rows(duplicate, expected_count=2)

