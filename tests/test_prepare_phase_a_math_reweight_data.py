import torch

from src.prepare_phase_a_math_reweight_data import build_rows, dilution_prediction


class FakeTokenizer:
    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert tokenize and add_generation_prompt
        return [0, 1]


def test_build_rows_weights_only_selected_step_tokens(monkeypatch):
    aligned = {
        "input_ids": torch.arange(8).reshape(1, 8),
        "target_positions": torch.tensor([3, 4, 6]),
        "step_value_indices": [torch.tensor([0, 1]), torch.tensor([2])],
    }
    monkeypatch.setattr(
        "src.prepare_phase_a_math_reweight_data._render_and_align",
        lambda trace, tokenizer, max_length: aligned,
    )
    traces = [
        {
            "problem_id": "p0",
            "question": "q",
            "trace_text": "a",
            "n_steps": 2,
        }
    ]
    signals = {"p0": {"selected_step_indices_nll": [1]}}
    rows, audit, counts = build_rows(traces, signals, FakeTokenizer())
    assert rows[2][0]["loss_weights"] == [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 1.0]
    assert rows[8][0]["loss_weights"][6] == 8.0
    assert audit == {"maximum_sequence_length": 8, "selected_target_count": 1}
    assert counts == [{"problem_id": "p0", "supervised_response_tokens": 6}]


def test_dilution_prediction_uses_corpus_weighted_denominator():
    rows = [
        {"problem_id": "a", "supervised_response_tokens": 64},
        {"problem_id": "b", "supervised_response_tokens": 192},
    ]
    result = dilution_prediction(rows, budget=64)
    assert result["corpus_weighted_dilution_factor"] == 256 / 384
    assert result["predicted_pause_lr_if_pure_dilution"] == 4e-6 / (256 / 384)
