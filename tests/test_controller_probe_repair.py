import hashlib
import json
import ast
from pathlib import Path

import pytest
import torch

from src.controller_probe_repair_tasks import (
    INDUCED_CELLS,
    REPAIR_CELLS,
    build_repair_manifest,
    cell_name,
    manifest_sha256,
    render_repair_prompt,
    validate_repair_manifest,
    write_repair_manifest,
)
from src.controller_probe_repair import (
    analyze_gate0r,
    build_scoring_batch,
    build_prefilled_prompt,
    categorize_invalid_completion,
    expected_request_count,
    iter_repair_requests,
    parse_model_spec,
    per_symbol_accuracy,
    parse_repair_completion,
    repair_request_key,
    validate_existing_rows,
    validate_run_completeness,
    write_gate0r_report,
)


SIZES = {"dev": 4, "discovery": 5, "confirmation": 6}


def test_repair_manifest_has_frozen_cells_and_split_sizes():
    manifest = build_repair_manifest(seed=20260814, sizes=SIZES)
    assert manifest["schema_version"] == 2
    assert tuple((row["task"], row["condition"]) for row in manifest["task_cells"]) == REPAIR_CELLS
    assert len(manifest["items"]) == sum(SIZES.values()) * len(REPAIR_CELLS)
    counts = {}
    for item in manifest["items"]:
        counts[(item["split"], cell_name(item))] = counts.get((item["split"], cell_name(item)), 0) + 1
    for split, size in SIZES.items():
        for task, condition in REPAIR_CELLS:
            expected_cell = task if task == "format_copy" else f"{task}_{condition}"
            assert counts[(split, expected_cell)] == size


def test_repair_manifest_is_deterministic_disjoint_and_counterfactual():
    left = build_repair_manifest(seed=20260814, sizes=SIZES)
    right = build_repair_manifest(seed=20260814, sizes=SIZES)
    assert left == right
    validate_repair_manifest(left)
    assert manifest_sha256(left) == manifest_sha256(right)
    assert len({row["item_id"] for row in left["items"]}) == len(left["items"])
    assert len({row["semantic_key"] for row in left["items"]}) == len(left["items"])
    for item in left["items"]:
        if item["task"] == "format_copy":
            assert item["rule_a"] is None and item["rule_b"] is None
            assert item["has_counterfactual"] is False
        else:
            assert item["query_a"] == item["query_b"]
            assert item["answer_a"] != item["answer_b"]
            assert len(item["answer_a"]) == len(item["answer_b"])
            assert item["has_counterfactual"] is True


def test_program_cells_use_exactly_two_operations():
    manifest = build_repair_manifest(seed=9, sizes={"dev": 2, "discovery": 2, "confirmation": 2})
    programs = [row for row in manifest["items"] if row["task"] == "program"]
    assert programs
    for item in programs:
        assert len(item["rule_a"]["operations"]) == 2
        assert len(item["rule_b"]["operations"]) == 2
        changed = [a != b for a, b in zip(item["rule_a"]["operations"], item["rule_b"]["operations"])]
        assert sum(changed) == 1


def test_explicit_and_induced_prompts_share_interpreter_but_not_acquisition_text():
    manifest = build_repair_manifest(seed=4, sizes={"dev": 1, "discovery": 1, "confirmation": 1})
    shift_explicit = next(row for row in manifest["items"] if cell_name(row) == "shift_explicit")
    shift_induced = next(row for row in manifest["items"] if cell_name(row) == "shift_induced")
    explicit = render_repair_prompt(shift_explicit, side="a", serialization="prose", demonstration_order="not_applicable")
    induced = render_repair_prompt(shift_induced, side="a", serialization="prose", demonstration_order="forward")
    assert "positions forward" in explicit
    assert "Input:" in induced and "Output:" in induced
    assert "positions forward" not in induced
    compact = render_repair_prompt(shift_induced, side="a", serialization="compact_transfer", demonstration_order="reverse")
    assert "->" in compact


def test_only_induced_cells_accept_demonstration_order():
    manifest = build_repair_manifest(seed=5, sizes={"dev": 1, "discovery": 1, "confirmation": 1})
    for item in manifest["items"]:
        cell = (item["task"], item["condition"])
        order = "forward" if cell in INDUCED_CELLS else "not_applicable"
        render_repair_prompt(item, side="a", serialization="prose", demonstration_order=order)
        bad_order = "not_applicable" if cell in INDUCED_CELLS else "forward"
        with pytest.raises(ValueError, match="order"):
            render_repair_prompt(item, side="a", serialization="prose", demonstration_order=bad_order)


def test_repair_manifest_writer_hashes_exact_bytes(tmp_path: Path):
    manifest = build_repair_manifest(seed=7, sizes={"dev": 1, "discovery": 1, "confirmation": 1})
    path = tmp_path / "manifest.json"
    digest = write_repair_manifest(path, manifest)
    assert digest == hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest == manifest_sha256(json.loads(path.read_text(encoding="utf-8")))
    assert path.with_suffix(".sha256").read_text(encoding="utf-8").strip() == digest


def test_formal_request_expansion_is_exact_and_unique():
    manifest = build_repair_manifest(
        seed=20260814,
        sizes={"dev": 96, "discovery": 1, "confirmation": 1},
    )
    requests = list(iter_repair_requests(manifest, split="dev", model_id="model"))
    assert expected_request_count(manifest, split="dev") == 1920
    assert len(requests) == 1920
    assert len({repair_request_key(row) for row in requests}) == len(requests)
    by_cell = {}
    for row in requests:
        by_cell[row["cell"]] = by_cell.get(row["cell"], 0) + 1
    assert by_cell["format_copy"] == 192
    assert by_cell["shift_explicit"] == 192
    assert by_cell["program_explicit"] == 192
    assert by_cell["finite_state_explicit"] == 192
    assert by_cell["shift_induced"] == 384
    assert by_cell["program_induced"] == 384
    assert by_cell["finite_state_induced"] == 384


def test_requests_use_matched_counterfactual_only_for_rule_cells():
    manifest = build_repair_manifest(seed=3, sizes={"dev": 1, "discovery": 1, "confirmation": 1})
    requests = list(iter_repair_requests(manifest, split="dev", model_id="model"))
    copy_rows = [row for row in requests if row["cell"] == "format_copy"]
    assert copy_rows and all(row["counterfactual"] is None for row in copy_rows)
    rule_rows = [row for row in requests if row["cell"] != "format_copy"]
    assert rule_rows and all(row["counterfactual"] is not None for row in rule_rows)
    item = next(row for row in manifest["items"] if cell_name(row) == "shift_explicit" and row["split"] == "dev")
    side_a = next(row for row in rule_rows if row["item_id"] == item["item_id"] and row["side"] == "a")
    side_b = next(row for row in rule_rows if row["item_id"] == item["item_id"] and row["side"] == "b")
    assert side_a["expected"] == side_b["counterfactual"]
    assert side_b["expected"] == side_a["counterfactual"]


def test_assistant_prefill_continues_final_message():
    class FakeTokenizer:
        def __init__(self):
            self.call = None

        def apply_chat_template(self, messages, *, tokenize, continue_final_message):
            self.call = (messages, tokenize, continue_final_message)
            return "CHAT\nassistant\n" + messages[-1]["content"]

    tokenizer = FakeTokenizer()
    rendered = build_prefilled_prompt(tokenizer, "Input: A B")
    messages, tokenize, continued = tokenizer.call
    assert messages[-1] == {"role": "assistant", "content": "ANSWER:"}
    assert tokenize is False
    assert continued is True
    assert rendered.endswith("ANSWER:")


def test_prefilled_completion_parser_accepts_only_exact_continuation():
    alphabet = tuple("ABCD")
    assert parse_repair_completion(" A B C", alphabet=alphabet, length=3) == ("A", "B", "C")
    assert parse_repair_completion("ANSWER: A B C", alphabet=alphabet, length=3) == ("A", "B", "C")
    assert parse_repair_completion("A B", alphabet=alphabet, length=3) is None
    assert parse_repair_completion("A B X", alphabet=alphabet, length=3) is None


def test_invalid_completion_taxonomy_is_mutually_exclusive():
    alphabet = tuple("ABCD")
    assert categorize_invalid_completion("", alphabet=alphabet, length=3) == "blank"
    assert categorize_invalid_completion("A B", alphabet=alphabet, length=3) == "wrong_length"
    assert categorize_invalid_completion("A B X", alphabet=alphabet, length=3) == "out_of_alphabet"
    assert categorize_invalid_completion("A B C because", alphabet=alphabet, length=3) == "contains_explanation"
    assert categorize_invalid_completion("1 2 3", alphabet=alphabet, length=3) == "non_symbol"
    assert categorize_invalid_completion("A B C", alphabet=alphabet, length=3) == "valid"


def test_per_symbol_accuracy_requires_aligned_sequences():
    assert per_symbol_accuracy(("A", "B", "C"), ("A", "D", "C")) == pytest.approx(2 / 3)
    with pytest.raises(ValueError, match="length"):
        per_symbol_accuracy(("A",), ("A", "B"))


def _rows_for_cell(model_id, cell, *, exact, parsed, preference=True, n_pairs=20):
    rows = []
    task, condition = (cell, "control") if cell == "format_copy" else cell.rsplit("_", 1)
    for pair in range(n_pairs):
        for side in ("a", "b"):
            rows.append(
                {
                    "model_id": model_id,
                    "pair_id": f"{model_id}-{cell}-{pair}",
                    "cell": cell,
                    "task": task,
                    "condition": condition,
                    "parsed": parsed,
                    "exact": exact,
                    "chance": 1 / 32768,
                    "symbol_accuracy": exact if parsed else None,
                    "correct_logprob": -1.0,
                    "counterfactual_logprob": -2.0 if preference and cell != "format_copy" else None,
                }
            )
    return rows


def test_gate0r_requires_all_controls_and_one_complex_cell():
    rows = []
    rows += _rows_for_cell("1.5B", "format_copy", exact=1.0, parsed=True)
    rows += _rows_for_cell("1.5B", "shift_explicit", exact=0.95, parsed=True)
    rows += _rows_for_cell("1.5B", "shift_induced", exact=0.85, parsed=True)
    rows += _rows_for_cell("1.5B", "program_explicit", exact=0.70, parsed=True)
    rows += _rows_for_cell("1.5B", "program_induced", exact=0.20, parsed=True)
    rows += _rows_for_cell("1.5B", "finite_state_explicit", exact=0.20, parsed=True)
    rows += _rows_for_cell("1.5B", "finite_state_induced", exact=0.20, parsed=True)
    summary = analyze_gate0r(rows, model_order=["1.5B"], seed=8, draws=200)
    assert summary["models"]["1.5B"]["positive_controls_pass"] is True
    assert summary["models"]["1.5B"]["eligible_complex_cells"] == ["program_explicit"]
    assert summary["models"]["1.5B"]["pass"] is True
    assert summary["selected_model"] == "1.5B"
    assert summary["status"] == "gate0r_pass"


def test_gate0r_selects_smallest_eligible_model_and_copy_has_no_preference_metric():
    rows = []
    for model in ("1.5B", "3B"):
        for cell, exact in (
            ("format_copy", 1.0),
            ("shift_explicit", 0.95),
            ("shift_induced", 0.85),
            ("program_explicit", 0.70),
            ("program_induced", 0.10),
            ("finite_state_explicit", 0.10),
            ("finite_state_induced", 0.10),
        ):
            rows += _rows_for_cell(model, cell, exact=exact, parsed=True)
    summary = analyze_gate0r(rows, model_order=["1.5B", "3B"], seed=9, draws=200)
    assert summary["selected_model"] == "1.5B"
    assert summary["models"]["1.5B"]["cells"]["format_copy"]["metrics"]["preference_accuracy"] is None


def test_gate0r_fails_when_any_positive_control_fails_even_if_complex_passes():
    rows = []
    rows += _rows_for_cell("7B", "format_copy", exact=1.0, parsed=True)
    rows += _rows_for_cell("7B", "shift_explicit", exact=0.95, parsed=True)
    rows += _rows_for_cell("7B", "shift_induced", exact=0.79, parsed=True)
    for cell in ("program_explicit", "program_induced", "finite_state_explicit", "finite_state_induced"):
        rows += _rows_for_cell("7B", cell, exact=0.70, parsed=True)
    summary = analyze_gate0r(rows, model_order=["7B"], seed=10, draws=200)
    assert summary["models"]["7B"]["positive_controls_pass"] is False
    assert summary["models"]["7B"]["pass"] is False
    assert summary["selected_model"] is None
    assert summary["status"] == "no_repaired_pretrained_substrate"


def test_scoring_batch_concatenates_ids_and_masks_only_answer_tokens():
    batch = build_scoring_batch(
        prompt_id_rows=[[10, 11, 12], [20, 21]],
        answer_id_rows=[[30, 31], [40, 41, 42]],
        pad_token_id=0,
        device=torch.device("cpu"),
    )
    assert batch["input_ids"].tolist() == [[10, 11, 12, 30, 31], [20, 21, 40, 41, 42]]
    assert batch["attention_mask"].tolist() == [[1, 1, 1, 1, 1], [1, 1, 1, 1, 1]]
    assert batch["prediction_mask"].shape == (2, 4)
    assert batch["prediction_mask"][0].nonzero().flatten().tolist() == [2, 3]
    assert batch["prediction_mask"][1].nonzero().flatten().tolist() == [1, 2, 3]


def test_scoring_batch_left_pads_shorter_rows():
    batch = build_scoring_batch(
        prompt_id_rows=[[1], [5, 6, 7]],
        answer_id_rows=[[2], [8, 9]],
        pad_token_id=0,
        device=torch.device("cpu"),
    )
    assert batch["input_ids"].tolist() == [[0, 0, 0, 1, 2], [5, 6, 7, 8, 9]]
    assert batch["attention_mask"].tolist() == [[0, 0, 0, 1, 1], [1, 1, 1, 1, 1]]
    assert batch["prediction_mask"][0].nonzero().flatten().tolist() == [3]
    assert batch["prediction_mask"][1].nonzero().flatten().tolist() == [2, 3]


def test_model_spec_and_resume_validation_fail_closed():
    assert parse_model_spec("Qwen/model=/cache/model") == ("Qwen/model", "/cache/model")
    with pytest.raises(ValueError, match="MODEL_ID=PATH"):
        parse_model_spec("bad")
    row = {
        "model_id": "m",
        "item_id": "i",
        "side": "a",
        "serialization": "prose",
        "demonstration_order": "not_applicable",
        "stage": "behavior",
        "intervention": "none",
        "manifest_sha256": "sha",
        "model_path": "/cache/model",
    }
    validate_existing_rows(
        [row],
        manifest_sha="sha",
        model_ids=["m"],
        model_paths={"m": "/cache/model"},
    )
    with pytest.raises(ValueError, match="manifest"):
        validate_existing_rows([row], manifest_sha="other", model_ids=["m"])
    with pytest.raises(ValueError, match="duplicate"):
        validate_existing_rows([row, dict(row)], manifest_sha="sha", model_ids=["m"])
    with pytest.raises(ValueError, match="path"):
        validate_existing_rows(
            [row],
            manifest_sha="sha",
            model_ids=["m"],
            model_paths={"m": "/different/model"},
        )


def test_run_completeness_and_report_cover_every_model(tmp_path: Path):
    manifest = build_repair_manifest(seed=2, sizes={"dev": 1, "discovery": 1, "confirmation": 1})
    rows = []
    for model_id in ("1.5B", "3B"):
        for request in iter_repair_requests(manifest, split="dev", model_id=model_id):
            rows.append({key: value for key, value in request.items() if key != "raw_prompt"})
    validate_run_completeness(rows, manifest=manifest, split="dev", model_ids=["1.5B", "3B"])
    with pytest.raises(ValueError, match="incomplete"):
        validate_run_completeness(rows[:-1], manifest=manifest, split="dev", model_ids=["1.5B", "3B"])
    summary = {"models": {"1.5B": {"cells": {}}, "3B": {"cells": {}}}, "selected_model": None, "status": "x"}
    path = tmp_path / "report.md"
    write_gate0r_report(path, summary, manifest_sha="sha")
    report = path.read_text(encoding="utf-8")
    assert "1.5B" in report and "3B" in report


def test_repair_module_entrypoint_is_last_statement():
    source = Path("src/controller_probe_repair.py").read_text(encoding="utf-8")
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
