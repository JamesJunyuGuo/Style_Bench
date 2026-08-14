import json
import hashlib
import ast
from pathlib import Path

import pytest
import torch

from src.controller_probe import (
    answer_prediction_mask,
    analyze_gate0,
    cluster_bootstrap_ci,
    gate0,
    gate1,
    gate2,
    parse_answer,
    request_key,
    should_compute_logprob,
)
from src.controller_probe_interventions import (
    capture_layer_output,
    capture_pre_projection,
    patch_layer_output,
    patch_pre_projection,
    replace_tensor_slice,
)
from src.controller_probe_tasks import (
    FSTRule,
    ProgramRule,
    build_manifest,
    execute_fst,
    execute_program,
    execute_shift,
    manifest_sha256,
    validate_manifest,
    write_manifest,
    render_prompt,
)


def test_exact_task_interpreters():
    assert execute_shift((0, 2, 5), shift=2, modulus=8) == (2, 4, 7)
    rule = FSTRule(n_states=3, transition=(1, 2, 1), emission=(0, 2, 1))
    assert execute_fst(rule, (0, 1, 2), initial_state=0) == (1, 2, 2)
    program = ProgramRule(("shift_1", "reverse", "pair_swap"), modulus=8)
    assert execute_program(program, (0, 1, 2, 3)) == (3, 4, 1, 2)


def test_manifest_is_deterministic_disjoint_and_counterfactual():
    sizes = {"dev": 4, "discovery": 5, "confirmation": 6}
    left = build_manifest(seed=20260813, sizes=sizes)
    right = build_manifest(seed=20260813, sizes=sizes)
    assert left == right
    validate_manifest(left)
    assert manifest_sha256(left) == manifest_sha256(right)
    assert len(left["items"]) == sum(sizes.values()) * 4
    semantic_keys = {}
    for row in left["items"]:
        assert row["answer_a"] != row["answer_b"]
        assert row["query_a"] == row["query_b"]
        assert len(row["answer_a"]) == len(row["answer_b"])
        key = row["semantic_key"]
        assert key not in semantic_keys
        semantic_keys[key] = row["split"]


def test_manifest_reuses_rules_across_distinct_queries_for_transfer():
    manifest = build_manifest(seed=20260813, sizes={"dev": 4, "discovery": 4, "confirmation": 4})
    groups = {}
    for row in manifest["items"]:
        groups.setdefault(row["rule_pair_id"], []).append(row)
    repeated = [rows for rows in groups.values() if len(rows) >= 2]
    assert repeated
    for rows in repeated:
        assert all(row["rule_a"] == rows[0]["rule_a"] for row in rows)
        assert all(row["rule_b"] == rows[0]["rule_b"] for row in rows)
        assert len({tuple(row["query_a"]) for row in rows}) == len(rows)


def test_rule_pair_does_not_depend_on_query_retry_path():
    manifest = build_manifest(seed=3, sizes={"dev": 8, "discovery": 8, "confirmation": 8})
    groups = {}
    for row in manifest["items"]:
        groups.setdefault(row["rule_pair_id"], []).append(row)
    for rows in groups.values():
        assert all(row["rule_a"] == rows[0]["rule_a"] for row in rows)
        assert all(row["rule_b"] == rows[0]["rule_b"] for row in rows)


def test_manifest_writer_is_atomic_and_hashes_exact_content(tmp_path: Path):
    manifest = build_manifest(seed=7, sizes={"dev": 1, "discovery": 1, "confirmation": 1})
    path = tmp_path / "manifest.json"
    digest = write_manifest(path, manifest)
    assert digest == manifest_sha256(json.loads(path.read_text()))
    assert digest == hashlib.sha256(path.read_bytes()).hexdigest()
    assert (tmp_path / "manifest.sha256").read_text().strip() == digest
    smoke_path = tmp_path / "smoke_manifest.json"
    smoke_digest = write_manifest(smoke_path, manifest)
    assert (tmp_path / "smoke_manifest.sha256").read_text().strip() == smoke_digest
    assert (tmp_path / "manifest.sha256").read_text().strip() == digest


def test_prompt_renderings_keep_query_fixed_and_rule_distinct():
    item = build_manifest(seed=11, sizes={"dev": 1, "discovery": 1, "confirmation": 1})["items"][0]
    prompt_a = render_prompt(item, side="a", serialization="compact", demonstration_order="forward")
    prompt_b = render_prompt(item, side="b", serialization="compact", demonstration_order="forward")
    assert prompt_a != prompt_b
    assert prompt_a.splitlines()[-1] == prompt_b.splitlines()[-1]
    prose = render_prompt(item, side="a", serialization="prose", demonstration_order="reverse")
    assert "Apply the same rule" in prose
    explicit = next(
        row
        for row in build_manifest(seed=11, sizes={"dev": 1, "discovery": 1, "confirmation": 1})["items"]
        if row["task"] == "finite_state" and row["condition"] == "explicit"
    )
    explicit_prompt = render_prompt(explicit, side="a", serialization="compact", demonstration_order="forward")
    assert "q=(q+T[i]) mod states" in explicit_prompt
    assert "A=0" in explicit_prompt


def test_parse_answer_accepts_exact_sequence_only():
    assert parse_answer("ANSWER: A B C", alphabet=("A", "B", "C"), length=3) == ("A", "B", "C")
    assert parse_answer("A B C extra", alphabet=("A", "B", "C"), length=3) is None
    assert parse_answer("ANSWER: A X C", alphabet=("A", "B", "C"), length=3) is None


def test_gates_are_fail_closed_at_boundaries():
    assert gate0(
        {"parse_rate": 0.95, "exact_accuracy": 0.60, "chance_margin_ci_low": 0.20},
        calibration=False,
    )["pass"]


def test_cluster_bootstrap_is_deterministic_and_pair_clustered():
    rows = [
        {"pair_id": "a", "value": 1.0},
        {"pair_id": "a", "value": 1.0},
        {"pair_id": "b", "value": 0.0},
        {"pair_id": "b", "value": 0.0},
    ]
    first = cluster_bootstrap_ci(rows, value_key="value", seed=3, draws=500)
    second = cluster_bootstrap_ci(rows, value_key="value", seed=3, draws=500)
    assert first == second
    assert first["estimate"] == 0.5


def test_request_key_covers_every_resume_dimension():
    row = {
        "model_id": "m",
        "item_id": "i",
        "side": "a",
        "serialization": "compact",
        "demonstration_order": "forward",
        "stage": "behavior",
        "intervention": "none",
    }
    key = request_key(row)
    assert key == "m|i|a|compact|forward|behavior|none"


def test_gate0_analysis_keeps_cells_separate():
    rows = []
    for task, exact in (("calibration_shift", 1.0), ("finite_state", 0.75)):
        for pair in range(10):
            for side in ("a", "b"):
                rows.append(
                    {
                        "pair_id": f"{task}-{pair}",
                        "task": task,
                        "condition": "induced",
                        "parsed": True,
                        "exact": exact,
                        "chance": 0.01,
                        "side": side,
                    }
                )
    summary = analyze_gate0(rows, seed=5, draws=200)
    assert summary["cells"]["calibration_shift/induced"]["gate"]["pass"]
    assert summary["cells"]["finite_state/induced"]["gate"]["pass"]
    assert summary["eligible_complex_cells"] == ["finite_state/induced"]


def test_answer_prediction_mask_handles_left_padding():
    mask = answer_prediction_mask(
        prompt_lengths=[3, 5],
        full_lengths=[5, 8],
        padded_length=8,
        device=torch.device("cpu"),
    )
    assert mask.shape == (2, 7)
    assert mask[0].nonzero().flatten().tolist() == [5, 6]
    assert mask[1].nonzero().flatten().tolist() == [4, 5, 6]


def test_gate0_can_defer_logprob_without_changing_behavior_keys():
    assert should_compute_logprob(stage="behavior", deferred=True) is False
    assert should_compute_logprob(stage="confirmation", deferred=True) is True
    assert should_compute_logprob(stage="behavior", deferred=False) is True
    assert not gate0(
        {"parse_rate": 0.949, "exact_accuracy": 0.99, "chance_margin_ci_low": 0.50},
        calibration=False,
    )["pass"]
    assert gate0(
        {"parse_rate": 0.95, "exact_accuracy": 0.80, "chance_margin_ci_low": 0.20},
        calibration=True,
    )["pass"]
    assert not gate1(
        {
            "flip_gain": 0.20,
            "flip_gain_ci_low": 0.001,
            "logprob_ci_low": 0.001,
            "invalid_increase": 0.051,
            "necessity_drop": 0.10,
            "necessity_drop_ci_low": 0.001,
        }
    )["pass"]
    assert gate2(
        {
            "within_effect": 2.0,
            "cross_query_effect": 1.0,
            "cross_query_ci_low": 0.01,
            "cross_format_effect": 1.0,
            "cross_format_ci_low": 0.01,
        }
    )["pass"]


def test_replace_tensor_slice_changes_only_declared_head():
    tensor = torch.arange(2 * 3 * 8, dtype=torch.float32).reshape(2, 3, 8)
    replacement = torch.tensor([101.0, 102.0])
    changed = replace_tensor_slice(
        tensor,
        batch_index=1,
        position=2,
        head_index=2,
        head_dim=2,
        replacement=replacement,
    )
    expected = tensor.clone()
    expected[1, 2, 4:6] = replacement
    assert torch.equal(changed, expected)
    assert torch.equal(tensor, torch.arange(48, dtype=torch.float32).reshape(2, 3, 8))


def test_replace_tensor_slice_rejects_bad_shape():
    with pytest.raises(ValueError, match="replacement"):
        replace_tensor_slice(
            torch.zeros(1, 2, 4),
            batch_index=0,
            position=1,
            head_index=0,
            head_dim=2,
            replacement=torch.zeros(3),
        )


def test_projection_capture_and_patch_hooks_cleanup():
    projection = torch.nn.Linear(4, 4, bias=False)
    projection.weight.data.copy_(torch.eye(4))
    x = torch.arange(8, dtype=torch.float32).reshape(1, 2, 4)
    with capture_pre_projection(projection, position=1) as captured:
        projection(x)
    assert torch.equal(captured["value"], x[0, 1])
    assert not projection._forward_pre_hooks

    replacement = torch.tensor([20.0, 21.0])
    with patch_pre_projection(
        projection,
        position=1,
        head_indices=(1,),
        head_dim=2,
        replacements={1: replacement},
    ):
        output = projection(x)
    expected = x.clone()
    expected[0, 1, 2:4] = replacement
    assert torch.equal(output, expected)
    assert not projection._forward_pre_hooks


def test_layer_output_capture_and_patch_preserve_tuple_contract():
    class Block(torch.nn.Module):
        def forward(self, x):
            return (x * 2, "cache")

    block = Block()
    x = torch.arange(8, dtype=torch.float32).reshape(1, 2, 4)
    with capture_layer_output(block, position=1) as captured:
        block(x)
    assert torch.equal(captured["value"], (x * 2)[0, 1])
    replacement = torch.tensor([8.0, 9.0, 10.0, 11.0])
    with patch_layer_output(block, position=1, replacement=replacement):
        output = block(x)
    expected = x * 2
    expected[0, 1] = replacement
    assert torch.equal(output[0], expected)
    assert output[1] == "cache"
    assert not block._forward_hooks


def test_module_entrypoint_is_last_top_level_statement():
    source = Path("src/controller_probe.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    entrypoints = [
        index
        for index, node in enumerate(tree.body)
        if isinstance(node, ast.If)
        and isinstance(node.test, ast.Compare)
        and isinstance(node.test.left, ast.Name)
        and node.test.left.id == "__name__"
    ]
    assert entrypoints == [len(tree.body) - 1]
