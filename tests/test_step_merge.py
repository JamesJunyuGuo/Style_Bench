from __future__ import annotations

from src.stage1_smoke import split_and_merge_steps


def test_short_formula_inside_math_delimiters_has_one_nonoverlapping_span():
    trace = "Explanation.\n\\[\nx = 1\n\\]\nNext step."

    steps, spans, _, raw_count, merged_fragments = split_and_merge_steps(trace)

    assert raw_count == 5
    assert merged_fragments == 3
    assert steps == ["Explanation.", "\\[\nx = 1\n\\]", "Next step."]
    assert all(left[1] <= right[0] for left, right in zip(spans, spans[1:]))
