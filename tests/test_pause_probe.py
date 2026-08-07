from __future__ import annotations

import importlib

import pytest
import torch

from src.data import weighted_sft_dataset


def _probe_module():
    try:
        return importlib.import_module("src.pause_probe")
    except ModuleNotFoundError:
        pytest.fail("src.pause_probe is not implemented")


def _prepare_module():
    try:
        return importlib.import_module("src.prepare_pause_model")
    except ModuleNotFoundError:
        pytest.fail("src.prepare_pause_model is not implemented")


def _data_module():
    try:
        return importlib.import_module("src.prepare_pause_probe_data")
    except ModuleNotFoundError:
        pytest.fail("src.prepare_pause_probe_data is not implemented")


def test_direct_pause_weight_only_changes_supervised_pause_positions():
    function = getattr(weighted_sft_dataset, "apply_pause_token_weight", None)
    if function is None:
        pytest.fail("apply_pause_token_weight is not implemented")
    mask = torch.tensor([0.0, 1.0, 1.0, 1.0], dtype=torch.float32)
    input_ids = torch.tensor([9, 9, 4, 9])

    weighted = function(mask, input_ids, pause_token_id=9, pause_token_weight=0.2)

    torch.testing.assert_close(weighted, torch.tensor([0.0, 0.2, 1.0, 0.2]))
    assert weighted.dtype == torch.float32


def test_seeded_dataset_order_is_reproducible_and_seed_dependent():
    function = getattr(weighted_sft_dataset, "seeded_dataset_order", None)
    if function is None:
        pytest.fail("seeded_dataset_order is not implemented")

    order_a = function(16, seed=20260802)
    order_b = function(16, seed=20260802)
    order_c = function(16, seed=20260803)

    assert order_a == order_b
    assert order_a != order_c
    assert sorted(order_a) == list(range(16))
    assert sorted(order_c) == list(range(16))


def test_emission_metrics_measure_sample_rate_per_step_and_cap():
    module = _probe_module()
    records = [
        {"pause_count": 8, "step_count": 1, "cap_activated": False},
        {"pause_count": 0, "step_count": 2, "cap_activated": True},
    ]

    metrics = module.compute_emission_metrics(records, training_k=8)

    assert metrics["sample_emission_rate"] == 0.5
    assert metrics["mean_pause_tokens_per_step"] == pytest.approx(8 / 3)
    assert metrics["mean_to_training_k_ratio"] == pytest.approx(1 / 3)
    assert metrics["cap_activated_samples"] == 1


def test_reliability_requires_rate_k_alignment_and_no_cap():
    module = _probe_module()
    reliable = {
        "sample_emission_rate": 0.95,
        "mean_to_training_k_ratio": 0.75,
        "cap_activated_samples": 0,
    }
    assert module.is_reliable_emission(reliable)
    assert not module.is_reliable_emission({**reliable, "sample_emission_rate": 0.94})
    assert not module.is_reliable_emission({**reliable, "mean_to_training_k_ratio": 1.26})
    assert not module.is_reliable_emission({**reliable, "cap_activated_samples": 1})


def test_logits_processor_blocks_the_33rd_consecutive_pause():
    module = _probe_module()
    processor = module.ConsecutivePauseCapLogitsProcessor(pause_token_id=3, max_consecutive=32)
    input_ids = torch.tensor([[3] * 32, [1] + [3] * 31])
    scores = torch.zeros((2, 7))

    processed = processor(input_ids, scores)

    assert torch.isneginf(processed[0, 3])
    assert processed[1, 3].item() == 0.0
    assert processor.cap_activated == [True, False]


class _DummyModel:
    def __init__(self, input_embedding: torch.nn.Embedding, output_embedding: torch.nn.Embedding):
        self.input_embedding = input_embedding
        self.output_embedding = output_embedding

    def get_input_embeddings(self):
        return self.input_embedding

    def get_output_embeddings(self):
        return self.output_embedding


def test_pause_embedding_is_exact_mean_for_tied_matrix():
    module = _prepare_module()
    embedding = torch.nn.Embedding(5, 2)
    with torch.no_grad():
        embedding.weight.copy_(torch.tensor([[1.0, 3.0], [3.0, 5.0], [5.0, 7.0], [7.0, 9.0], [0.0, 0.0]]))
    model = _DummyModel(embedding, embedding)

    module.initialize_pause_embedding_rows(model, pause_token_id=4, existing_vocab_size=4)

    torch.testing.assert_close(embedding.weight[4], torch.tensor([4.0, 6.0]))


def test_pause_embedding_is_exact_mean_for_untied_matrices():
    module = _prepare_module()
    input_embedding = torch.nn.Embedding(3, 2)
    output_embedding = torch.nn.Embedding(3, 2)
    with torch.no_grad():
        input_embedding.weight.copy_(torch.tensor([[1.0, 1.0], [3.0, 3.0], [0.0, 0.0]]))
        output_embedding.weight.copy_(torch.tensor([[2.0, 4.0], [6.0, 8.0], [0.0, 0.0]]))
    model = _DummyModel(input_embedding, output_embedding)

    module.initialize_pause_embedding_rows(model, pause_token_id=2, existing_vocab_size=2)

    torch.testing.assert_close(input_embedding.weight[2], torch.tensor([2.0, 2.0]))
    torch.testing.assert_close(output_embedding.weight[2], torch.tensor([4.0, 6.0]))


def test_probe_split_is_seeded_disjoint_and_tracks_full_pmax():
    module = _data_module()
    rows = [
        {"problem_id": f"p{index}", "n_steps": index + 1}
        for index in range(8)
    ]

    train, evaluation, metadata = module.select_probe_rows(
        rows,
        train_count=4,
        eval_count=2,
        seed=17,
        training_k=8,
    )

    assert len(train) == 4
    assert len(evaluation) == 2
    assert {row["problem_id"] for row in train}.isdisjoint(
        {row["problem_id"] for row in evaluation}
    )
    assert metadata["p_max"] == 8 * 8
    assert metadata["max_steps"] == 8
