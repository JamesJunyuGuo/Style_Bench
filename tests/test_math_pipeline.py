import json
from pathlib import Path

from src.compact_stage1_math import level_retention_summary
from src.math_utils import extract_last_boxed_answer, grade_math_output_worker
from src.repair_math_transient_cache import repair
from src.stage1_math import JsonlAttemptCache, load_math_problems


def test_extract_last_boxed_answer_handles_nested_braces():
    solution = r"Work. Therefore \boxed{\frac{1}{\sqrt{2}}}."
    assert extract_last_boxed_answer(solution) == r"\frac{1}{\sqrt{2}}"


def test_extract_last_boxed_answer_handles_space_form_in_math_source():
    assert extract_last_boxed_answer(r"Therefore the answer is $\boxed 9$.") == "9"


def test_math_verify_accepts_equivalent_fraction():
    result = grade_math_output_worker(
        r"Final answer: \boxed{1/2}", r"\frac{1}{2}", timeout_seconds=5
    )
    assert result["parsed"] is True
    assert result["is_correct"] is True


def test_jsonl_cache_is_resumable_and_rejects_duplicate_keys(tmp_path: Path):
    path = tmp_path / "attempts.jsonl"
    cache = JsonlAttemptCache(path)
    row = {"problem_id": "math_train_00000", "attempt_number": 1, "is_correct": False}
    cache.append(row)
    assert cache.get("math_train_00000", 1) == row

    reloaded = JsonlAttemptCache(path)
    assert reloaded.get("math_train_00000", 1) == row
    try:
        reloaded.append(row)
    except ValueError as error:
        assert "duplicate" in str(error)
    else:
        raise AssertionError("duplicate cache key was accepted")


def test_level_retention_reports_every_observed_level():
    attempted = [
        {"problem_id": "a", "level": "Level 1"},
        {"problem_id": "b", "level": "Level 1"},
        {"problem_id": "c", "level": "Level 5"},
    ]
    retained_ids = {"a", "c"}
    first_correct_ids = {"c"}
    result = level_retention_summary(attempted, retained_ids, first_correct_ids)
    assert result["Level 1"] == {
        "attempted": 2,
        "retained": 1,
        "retention_rate": 0.5,
        "first_attempt_correct": 0,
        "first_attempt_accuracy": 0.0,
    }
    assert result["Level 5"]["retention_rate"] == 1.0


def test_known_empty_boxed_gold_rows_are_explicitly_repaired(tmp_path: Path):
    import pandas as pd

    path = tmp_path / "train.parquet"
    pd.DataFrame(
        [
            {
                "problem": "How many primes?",
                "solution": r"There are \boxed{} primes.",
                "level": "Level 2",
                "type": "Number Theory",
            }
        ],
        index=[5341],
    ).to_parquet(path)
    assert load_math_problems(path, None)[0].gold_answer == "0"


def test_transient_grader_timeouts_are_archived_and_retried(tmp_path: Path):
    cache = tmp_path / "cache" / "shard_000_raw_attempts.jsonl"
    cache.parent.mkdir(parents=True)
    rows = [
        {
            "problem_id": "a",
            "attempt_number": 1,
            "requested_at_utc": "2026-08-02T00:00:00+00:00",
            "error_type": "TimeoutError",
        },
        {
            "problem_id": "b",
            "attempt_number": 1,
            "requested_at_utc": "2026-08-02T00:00:01+00:00",
            "is_correct": True,
        },
    ]
    cache.write_text("".join(json.dumps(row) + "\n" for row in rows))
    result = repair(tmp_path, num_shards=1)
    assert result["removed_this_run"] == 1
    assert [row["problem_id"] for row in JsonlAttemptCache(cache)._rows.values()] == ["b"]
    archive = [json.loads(line) for line in (tmp_path / "transient_grade_timeouts.jsonl").read_text().splitlines()]
    assert archive[0]["problem_id"] == "a"
    assert repair(tmp_path, num_shards=1)["removed_this_run"] == 0
