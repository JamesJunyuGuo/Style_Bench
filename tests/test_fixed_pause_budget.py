from src.pause_utils import allocate_fixed_pause_budget, insert_pause_counts


def test_fixed_budget_is_exact_and_balanced_when_budget_exceeds_steps():
    counts = allocate_fixed_pause_budget({0, 2, 4}, n_steps=5, budget=8)
    assert counts == [2, 0, 3, 0, 3]
    assert sum(counts) == 8
    assert max(counts[index] for index in (0, 2, 4)) - min(
        counts[index] for index in (0, 2, 4)
    ) == 1


def test_fixed_budget_can_spread_over_more_steps_than_tokens():
    counts = allocate_fixed_pause_budget(set(range(68)), n_steps=68, budget=32)
    assert sum(counts) == 32
    assert set(counts) == {0, 1}


def test_insertion_uses_declared_per_step_counts():
    trace = "abc def"
    spans = [[0, 3], [4, 7]]
    result = insert_pause_counts(trace, spans, [2, 1])
    assert result == "<pause><pause>abc <pause>def"
