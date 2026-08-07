import pytest

from src.analyze_0p5b_extension import validate_extension_summaries


CELLS = ("qwen25_0p5b_gsm8k", "qwen25_0p5b_math500")
SEEDS = (20260802, 20260803, 20260804)


def _summaries():
    rows = []
    for cell in CELLS:
        problems = 400 if cell.endswith("gsm8k") else 500
        for arm in ("base", "standard"):
            for seed in SEEDS:
                sample_count = problems * 5
                rows.append(
                    {
                        "cell": cell,
                        "arm": arm,
                        "run_seed": seed,
                        "problem_count": problems,
                        "samples_per_problem": 5,
                        "sample_count": sample_count,
                        "max_new_tokens": 2048,
                        "outcome_counts": {"correct": sample_count - 1, "truncated": 1},
                    }
                )
    return rows


def test_validates_complete_three_seed_five_sample_grid():
    result = validate_extension_summaries(_summaries())
    assert result["all_arms_below_2pct"] is True
    assert result["shared_max_new_tokens"] == 2048
    assert len(result["arms"]) == 4


def test_rejects_wrong_samples_per_problem():
    rows = _summaries()
    rows[0]["samples_per_problem"] = 3
    with pytest.raises(ValueError, match="five samples/problem"):
        validate_extension_summaries(rows)
