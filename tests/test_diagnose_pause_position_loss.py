from src.diagnose_pause_position_loss import assistant_targets, stable_sample


class FakeTokenizer:
    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert tokenize
        if add_generation_prompt:
            return [1, 2, 3]
        return [1, 2, 3, 8, 9]


def test_assistant_targets_locates_exact_prompt_prefix():
    ids, start = assistant_targets(
        FakeTokenizer(),
        [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}],
    )
    assert ids == [1, 2, 3, 8, 9]
    assert start == 3


def test_stable_sample_is_order_independent():
    rows = [{"problem_id": value} for value in ("c", "a", "b")]
    one = stable_sample(rows, count=2, seed=7)
    two = stable_sample(list(reversed(rows)), count=2, seed=7)
    assert [row["problem_id"] for row in one] == [row["problem_id"] for row in two]
