import json
import math

import pytest
import torch
import torch.nn.functional as F
import src.stage1b_signals as signals

from src.stage1b_signals import (
    SIGNAL_SCHEMA_VERSION,
    _checkpoint_is_current,
    _consolidate,
    _input_fingerprint,
    _merge_shard,
    _render_and_align,
    _token_depth_saturation,
    _token_nll,
    _validate_pause_tokenizer,
    earliest_stable_depth,
    mean_values_by_step,
    top_quarter_indices,
    validate_shared_max_length,
)


class CharacterTokenizer:
    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert not tokenize
        prefix = f"USER:{messages[0]['content']}\nASSISTANT:"
        if add_generation_prompt:
            return prefix
        return prefix + messages[1]["content"]

    def __call__(self, text, **kwargs):
        length = len(text)
        return {
            "input_ids": torch.arange(length).unsqueeze(0),
            "attention_mask": torch.ones((1, length), dtype=torch.long),
            "offset_mapping": torch.tensor([[[index, index + 1] for index in range(length)]]),
        }


class PauseTokenizer:
    additional_special_tokens = ["<pause>"]

    def convert_tokens_to_ids(self, token):
        assert token == "<pause>"
        return 42

    def __call__(self, text, **kwargs):
        assert text == "<pause>"
        return {"input_ids": [42]}


def test_top_quarter_selects_one_of_three_steps() -> None:
    assert top_quarter_indices([0.2, 0.9, 0.4]) == [1]


def test_top_quarter_uses_ceiling_and_stable_tie_breaking() -> None:
    assert top_quarter_indices([0.5, 0.7, 0.7, 0.1, 0.6]) == [1, 2]


def test_top_quarter_rejects_empty_or_nonfinite_scores() -> None:
    with pytest.raises(ValueError, match="at least one"):
        top_quarter_indices([])
    with pytest.raises(ValueError, match="finite"):
        top_quarter_indices([0.1, math.nan])


def test_phase_a_math_requires_frozen_4096_context() -> None:
    assert validate_shared_max_length(4096) == 4096
    with pytest.raises(ValueError, match="4096"):
        validate_shared_max_length(2048)


def test_local_model_snapshot_accepts_single_safetensors_file(tmp_path) -> None:
    (tmp_path / "model.safetensors").write_bytes(b"complete-single-file-checkpoint")

    signals._validate_local_model_snapshot(tmp_path)


def test_earliest_stable_depth_is_normalized_by_layer_count() -> None:
    layer_predictions = torch.tensor(
        [
            [1, 4, 7, 10],
            [1, 5, 8, 11],
            [1, 5, 9, 12],
            [1, 5, 9, 13],
        ]
    )
    assert earliest_stable_depth(layer_predictions).tolist() == pytest.approx(
        [0.25, 0.5, 0.75, 1.0]
    )


def test_mean_values_by_step_requires_every_step_to_have_tokens() -> None:
    values = torch.tensor([1.0, 2.0, 4.0, 8.0])
    assert mean_values_by_step(values, [[0, 1], [2, 3]]).tolist() == pytest.approx([1.5, 6.0])
    with pytest.raises(ValueError, match="step 1 has no tokens"):
        mean_values_by_step(values, [[0], []])


def test_alignment_requires_nonoverlapping_steps_and_reports_zero_overlap() -> None:
    aligned = _render_and_align(
        {
            "question": "q",
            "trace_text": "abcdef",
            "step_char_spans": [[0, 3], [3, 6]],
            "n_steps": 2,
        },
        CharacterTokenizer(),
        max_length=2048,
    )
    assert aligned["token_count_by_step"] == [3, 3]
    assert len(aligned["target_positions"]) == 6
    assert aligned["overlapping_source_span_token_count"] == 0


def test_alignment_rejects_overlapping_steps() -> None:
    with pytest.raises(ValueError, match="overlaps a previous step"):
        _render_and_align(
            {
                "question": "q",
                "trace_text": "abcdef",
                "step_char_spans": [[0, 4], [2, 6]],
                "n_steps": 2,
            },
            CharacterTokenizer(),
            max_length=2048,
        )


def test_student_tokenizer_requires_one_single_token_pause_special() -> None:
    assert _validate_pause_tokenizer(PauseTokenizer()) == 42
    tokenizer = PauseTokenizer()
    tokenizer.additional_special_tokens = []
    with pytest.raises(ValueError, match="exactly once"):
        _validate_pause_tokenizer(tokenizer)


class IdentityProjectionModel:
    def lm_head(self, hidden):
        return hidden


def test_token_nll_uses_previous_position_to_predict_each_target() -> None:
    final_hidden = torch.tensor(
        [[
            [0.0, 0.0, 4.0],
            [4.0, 0.0, 0.0],
            [0.0, 4.0, 0.0],
            [0.0, 0.0, 4.0],
        ]]
    )
    input_ids = torch.tensor([[0, 2, 0, 1]])
    target_positions = torch.tensor([1, 3])
    actual = _token_nll(
        IdentityProjectionModel(), final_hidden, input_ids, target_positions, chunk_size=1
    )
    expected = F.cross_entropy(
        torch.stack([final_hidden[0, 0], final_hidden[0, 2]]),
        torch.tensor([2, 1]),
        reduction="none",
    )
    assert actual.tolist() == pytest.approx(expected.tolist())


class CountingNorm:
    def __init__(self):
        self.calls = 0

    def __call__(self, hidden):
        self.calls += 1
        return hidden


class FakeDepthModel(IdentityProjectionModel):
    def __init__(self):
        self.config = type("Config", (), {"num_hidden_layers": 4})()
        self.model = type("Core", (), {"norm": CountingNorm()})()


def test_depth_uses_layer_outputs_and_does_not_renormalize_final_hidden_state() -> None:
    model = FakeDepthModel()
    hidden_states = [torch.zeros((1, 2, 3))]
    for predicted_class in (0, 1, 1, 1):
        hidden = torch.zeros((1, 2, 3))
        hidden[0, 0, predicted_class] = 5.0
        hidden_states.append(hidden)
    actual = _token_depth_saturation(
        model,
        tuple(hidden_states),
        target_positions=torch.tensor([1]),
        chunk_size=1,
    )
    assert actual.tolist() == pytest.approx([0.5])
    assert model.model.norm.calls == 3


def test_resume_cache_requires_matching_input_model_and_schema() -> None:
    row = {
        "problem_id": "p1",
        "question": "q",
        "trace_text": "answer",
        "step_char_spans": [[0, 6]],
        "n_steps": 1,
    }
    cached = {
        "status": "ok",
        "signal_schema_version": SIGNAL_SCHEMA_VERSION,
        "phase": "student",
        "input_fingerprint": _input_fingerprint(row),
        "model": "student-model",
        "model_snapshot_revision": "revision-a",
        "max_length": 2048,
    }
    assert _checkpoint_is_current(
        cached, row, "student", "student-model", "revision-a", 2048
    )
    changed_row = {**row, "trace_text": "changed"}
    assert not _checkpoint_is_current(
        cached, changed_row, "student", "student-model", "revision-a", 2048
    )
    assert not _checkpoint_is_current(
        cached, row, "student", "student-model", "revision-b", 2048
    )


def _signal_row(row, *, status="ok", student_revision="student-revision"):
    return {
        "problem_id": row["problem_id"],
        "status": status,
        "signal_schema_version": SIGNAL_SCHEMA_VERSION,
        "input_fingerprint": _input_fingerprint(row),
        "student_model": "student-model",
        "student_model_snapshot_revision": student_revision,
        "reference_model": signals.REFERENCE_MODEL,
        "reference_model_snapshot_revision": "reference-revision",
        "max_length": 2048,
        "selected_step_indices_nll": [0],
    }


def _patch_model_revisions(monkeypatch):
    monkeypatch.setattr(signals, "resolve_local_hf_snapshot", lambda model: model)
    revisions = {
        "student-model": "student-revision",
        signals.REFERENCE_MODEL: "reference-revision",
    }
    monkeypatch.setattr(signals, "_model_revision", lambda model: revisions[model])


def test_merge_shard_computes_excess_and_rejects_stale_checkpoints(tmp_path, monkeypatch) -> None:
    _patch_model_revisions(monkeypatch)
    row = {
        "problem_id": "p0",
        "question": "q",
        "trace_text": "answer",
        "step_char_spans": [[0, 6]],
        "n_steps": 1,
    }
    common = {
        "problem_id": "p0",
        "status": "ok",
        "signal_schema_version": SIGNAL_SCHEMA_VERSION,
        "input_fingerprint": _input_fingerprint(row),
        "max_length": 2048,
        "n_steps": 1,
        "sequence_length": 10,
    }
    student = {
        **common,
        "phase": "student",
        "model": "student-model",
        "model_snapshot_revision": "student-revision",
        "step_nll": [2.5],
        "step_depth_sat": [0.75],
        "selected_step_indices_nll": [0],
        "selected_step_indices_depth": [0],
        "step_token_counts_student": [2],
        "overlapping_source_span_token_count_student": 0,
    }
    reference = {
        **common,
        "phase": "reference",
        "model": signals.REFERENCE_MODEL,
        "model_snapshot_revision": "reference-revision",
        "step_reference_nll": [1.0],
        "step_token_counts_14b": [2],
        "overlapping_source_span_token_count_14b": 0,
    }
    student_path = tmp_path / "student.jsonl"
    reference_path = tmp_path / "reference.jsonl"
    student_path.write_text(json.dumps(student) + "\n", encoding="utf-8")
    reference_path.write_text(json.dumps(reference) + "\n", encoding="utf-8")
    output_path = tmp_path / "signals.jsonl"

    _merge_shard([row], student_path, reference_path, output_path, 2048, "student-model")
    merged = json.loads(output_path.read_text(encoding="utf-8"))
    assert merged["step_excess_nll"] == pytest.approx([1.5])

    student["model_snapshot_revision"] = "stale"
    student_path.write_text(json.dumps(student) + "\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="stale checkpoint metadata"):
        _merge_shard([row], student_path, reference_path, output_path, 2048, "student-model")


def test_consolidation_preserves_input_order_and_prunes_validated_shards(
    tmp_path, monkeypatch
) -> None:
    _patch_model_revisions(monkeypatch)
    input_rows = [
        {
            "problem_id": f"p{index}",
            "question": "q",
            "trace_text": f"answer {index}",
            "step_char_spans": [[0, 8]],
            "n_steps": 1,
        }
        for index in range(3)
    ]
    for shard_index in range(2):
        shard_rows = []
        for row in input_rows[shard_index::2]:
            shard_rows.append(_signal_row(row))
        shard_path = tmp_path / "shards" / f"signals_shard_{shard_index:03d}.jsonl"
        shard_path.parent.mkdir(parents=True, exist_ok=True)
        shard_path.write_text(
            "".join(json.dumps(row) + "\n" for row in shard_rows), encoding="utf-8"
        )
        checkpoint_dir = tmp_path / "checkpoints"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        for phase in ("student", "reference"):
            (checkpoint_dir / f"{phase}_shard_{shard_index:03d}.jsonl").write_text(
                "checkpoint\n", encoding="utf-8"
            )

    _consolidate(
        tmp_path,
        num_shards=2,
        input_rows=input_rows,
        prune_shards=True,
        student_model="student-model",
        max_length=2048,
        consolidated_filename="signals_qwen25_1p5b_math.jsonl",
    )

    consolidated = [
        json.loads(line)
        for line in (tmp_path / "signals_qwen25_1p5b_math.jsonl").read_text().splitlines()
    ]
    assert [row["problem_id"] for row in consolidated] == ["p0", "p1", "p2"]
    assert not (tmp_path / "shards").exists()
    assert not (tmp_path / "checkpoints").exists()


def test_consolidation_rejects_stale_metadata_and_keeps_error_checkpoints(
    tmp_path, monkeypatch
) -> None:
    _patch_model_revisions(monkeypatch)
    row = {
        "problem_id": "p0",
        "question": "q",
        "trace_text": "answer",
        "step_char_spans": [[0, 6]],
        "n_steps": 1,
    }
    shard_dir = tmp_path / "shards"
    checkpoint_dir = tmp_path / "checkpoints"
    shard_dir.mkdir()
    checkpoint_dir.mkdir()
    shard_path = shard_dir / "signals_shard_000.jsonl"
    stale = _signal_row(row, student_revision="stale")
    shard_path.write_text(json.dumps(stale) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="stale signal rows"):
        _consolidate(tmp_path, 1, [row], False, "student-model", 2048)

    error = _signal_row(row, status="error")
    shard_path.write_text(json.dumps(error) + "\n", encoding="utf-8")
    for phase in ("student", "reference"):
        (checkpoint_dir / f"{phase}_shard_000.jsonl").write_text(
            "checkpoint\n", encoding="utf-8"
        )
    with pytest.raises(RuntimeError, match="refusing to prune"):
        _consolidate(tmp_path, 1, [row], True, "student-model", 2048)
    assert shard_path.exists()
    assert (checkpoint_dir / "student_shard_000.jsonl").exists()
