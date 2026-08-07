"""Lightweight helpers for inserting pause tokens into step-aligned traces."""

from __future__ import annotations

from collections.abc import Collection, Sequence


PAUSE_TOKEN = "<pause>"


def allocate_fixed_pause_budget(
    selected_indices: Collection[int], *, n_steps: int, budget: int
) -> list[int]:
    """Return balanced per-step pause counts summing to an exact trace budget."""

    if n_steps <= 0:
        raise ValueError("n_steps must be positive")
    if budget <= 0:
        raise ValueError("budget must be positive")
    selected = sorted(set(selected_indices))
    if not selected:
        raise ValueError("at least one step must be selected")
    if any(index < 0 or index >= n_steps for index in selected):
        raise ValueError("selected step index out of bounds")
    counts = [0] * n_steps
    size = len(selected)
    for rank, step_index in enumerate(selected):
        counts[step_index] = ((rank + 1) * budget) // size - (rank * budget) // size
    selected_counts = [counts[index] for index in selected]
    if sum(counts) != budget:
        raise AssertionError("fixed pause allocation does not sum to budget")
    if max(selected_counts) - min(selected_counts) > 1:
        raise AssertionError("fixed pause allocation is not balanced")
    return counts


def insert_pause_counts(
    trace: str, char_spans: Sequence[Sequence[int]], pause_counts: Sequence[int]
) -> str:
    """Insert a declared number of pause tokens at each step start."""

    if len(char_spans) != len(pause_counts):
        raise ValueError("char_spans and pause_counts must have the same length")
    if any(type(count) is not int or count < 0 for count in pause_counts):
        raise ValueError("pause counts must be non-negative integers")
    pieces: list[str] = []
    cursor = 0
    for step_index, span in enumerate(char_spans):
        if len(span) != 2:
            raise ValueError("every char span must contain start and end")
        start, end = int(span[0]), int(span[1])
        if start < cursor or end < start or end > len(trace):
            raise ValueError("invalid or non-monotonic char span")
        pieces.append(trace[cursor:start])
        pieces.append(PAUSE_TOKEN * pause_counts[step_index])
        cursor = start
    pieces.append(trace[cursor:])
    result = "".join(pieces)
    if result.count(PAUSE_TOKEN) - trace.count(PAUSE_TOKEN) != sum(pause_counts):
        raise AssertionError("inserted pause count does not match allocation")
    return result


def insert_pause_at_selected_steps(
    trace: str,
    char_spans: list[list[int]],
    selected_indices: set[int] | frozenset[int],
    *,
    k: int,
) -> str:
    if k <= 0:
        raise ValueError("k must be positive")
    n_steps = len(char_spans)
    if any(index < 0 or index >= n_steps for index in selected_indices):
        raise ValueError("selected step index out of bounds")
    pieces: list[str] = []
    cursor = 0
    pause_prefix = PAUSE_TOKEN * k
    for step_index, (start, _end) in enumerate(char_spans):
        pieces.append(trace[cursor:start])
        if step_index in selected_indices:
            pieces.append(pause_prefix)
        cursor = start
    pieces.append(trace[cursor:])
    return "".join(pieces)
