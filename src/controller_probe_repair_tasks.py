"""Deterministic schema-v2 tasks for Addendum-N Gate 0-R."""

from __future__ import annotations

import hashlib
import json
import os
import random
from dataclasses import asdict
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from src.controller_probe_tasks import FSTRule, ProgramRule, SYMBOLS, execute_fst, execute_program, execute_shift


REPAIR_CELLS = (
    ("format_copy", "control"),
    ("shift", "explicit"),
    ("shift", "induced"),
    ("program", "explicit"),
    ("program", "induced"),
    ("finite_state", "explicit"),
    ("finite_state", "induced"),
)
INDUCED_CELLS = frozenset({("shift", "induced"), ("program", "induced"), ("finite_state", "induced")})
PROGRAM_GRAMMAR = ("reverse", "pair_swap", "shift_1", "shift_2", "shift_3")


def cell_name(item: Mapping[str, object]) -> str:
    task = str(item["task"])
    return task if task == "format_copy" else f"{task}_{item['condition']}"


def _stable_seed(*parts: object) -> int:
    payload = "|".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def _sequence(rng: random.Random, *, length: int, modulus: int) -> tuple[int, ...]:
    return tuple(rng.randrange(modulus) for _ in range(length))


def _symbols(values: Iterable[int]) -> str:
    return " ".join(SYMBOLS[value] for value in values)


def _fst_rule(rng: random.Random) -> FSTRule:
    return FSTRule(
        n_states=4,
        transition=tuple(rng.randrange(4) for _ in range(4)),
        emission=tuple(rng.randrange(4) for _ in range(4)),
    )


def _program_rule(rng: random.Random) -> ProgramRule:
    return ProgramRule(tuple(rng.choice(PROGRAM_GRAMMAR) for _ in range(2)), modulus=8)


def _demos_for_shift(shift: int, rng: random.Random) -> list[dict]:
    return [
        {
            "input": list(inputs := _sequence(rng, length=4, modulus=8)),
            "output": list(execute_shift(inputs, shift=shift, modulus=8)),
        }
        for _ in range(4)
    ]


def _demos_for_program(rule: ProgramRule, rng: random.Random) -> list[dict]:
    return [
        {
            "input": list(inputs := _sequence(rng, length=6, modulus=8)),
            "output": list(execute_program(rule, inputs)),
        }
        for _ in range(6)
    ]


def _demos_for_fst(rule: FSTRule, rng: random.Random) -> list[dict]:
    return [
        {
            "input": list(inputs := _sequence(rng, length=4, modulus=4)),
            "output": list(execute_fst(rule, inputs)),
        }
        for _ in range(8)
    ]


def _make_item(
    *,
    seed: int,
    split: str,
    task: str,
    condition: str,
    index: int,
) -> dict:
    group_index = index // 4
    rule_rng = random.Random(_stable_seed(seed, split, task, condition, "rule", group_index))
    query_rng = random.Random(_stable_seed(seed, split, task, condition, "query", index))
    demos_a: list[dict] = []
    demos_b: list[dict] = []
    changed_components: list[str] = []

    if task == "format_copy":
        query_a = _sequence(query_rng, length=6, modulus=8)
        query_b = _sequence(query_rng, length=6, modulus=8)
        rule_a = None
        rule_b = None
        answer_a = query_a
        answer_b = query_b
        has_counterfactual = False
    elif task == "shift":
        shift_a = rule_rng.randrange(1, 8)
        shift_b = rule_rng.choice([value for value in range(1, 8) if value != shift_a])
        query_a = query_b = _sequence(query_rng, length=5, modulus=8)
        rule_a = {"shift": shift_a, "modulus": 8}
        rule_b = {"shift": shift_b, "modulus": 8}
        answer_a = execute_shift(query_a, shift=shift_a, modulus=8)
        answer_b = execute_shift(query_b, shift=shift_b, modulus=8)
        if condition == "induced":
            demos_a = _demos_for_shift(shift_a, rule_rng)
            demos_b = _demos_for_shift(shift_b, rule_rng)
        changed_components = ["shift"]
        has_counterfactual = True
    elif task == "program":
        rule_a_obj = _program_rule(rule_rng)
        component = rule_rng.randrange(2)
        replacement = rule_rng.choice([operation for operation in PROGRAM_GRAMMAR if operation != rule_a_obj.operations[component]])
        operations_b = list(rule_a_obj.operations)
        operations_b[component] = replacement
        rule_b_obj = ProgramRule(tuple(operations_b), modulus=8)
        while True:
            query_a = query_b = _sequence(query_rng, length=6, modulus=8)
            answer_a = execute_program(rule_a_obj, query_a)
            answer_b = execute_program(rule_b_obj, query_b)
            if answer_a != answer_b:
                break
        rule_a = asdict(rule_a_obj)
        rule_b = asdict(rule_b_obj)
        if condition == "induced":
            demos_a = _demos_for_program(rule_a_obj, rule_rng)
            demos_b = _demos_for_program(rule_b_obj, rule_rng)
        changed_components = [f"operation_{component}"]
        has_counterfactual = True
    elif task == "finite_state":
        rule_a_obj = _fst_rule(rule_rng)
        change_transition = group_index % 2 == 0
        while True:
            candidate = _fst_rule(rule_rng)
            rule_b_obj = FSTRule(
                n_states=4,
                transition=candidate.transition if change_transition else rule_a_obj.transition,
                emission=rule_a_obj.emission if change_transition else candidate.emission,
            )
            source = rule_a_obj.transition if change_transition else rule_a_obj.emission
            target = rule_b_obj.transition if change_transition else rule_b_obj.emission
            if source != target:
                break
        while True:
            query_a = query_b = _sequence(query_rng, length=6, modulus=4)
            answer_a = execute_fst(rule_a_obj, query_a)
            answer_b = execute_fst(rule_b_obj, query_b)
            if answer_a != answer_b:
                break
        rule_a = asdict(rule_a_obj)
        rule_b = asdict(rule_b_obj)
        if condition == "induced":
            demos_a = _demos_for_fst(rule_a_obj, rule_rng)
            demos_b = _demos_for_fst(rule_b_obj, rule_rng)
        changed_components = ["transition" if change_transition else "emission"]
        has_counterfactual = True
    else:
        raise ValueError(f"unknown repair task {task!r}")

    semantic_payload = {
        "split": split,
        "task": task,
        "condition": condition,
        "index": index,
        "query_a": query_a,
        "query_b": query_b,
        "rule_a": rule_a,
        "rule_b": rule_b,
    }
    semantic_key = hashlib.sha256(
        json.dumps(semantic_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    stem = f"{split}-{task}-{condition}-{index:05d}"
    return {
        "item_id": stem,
        "pair_id": stem,
        "rule_pair_id": f"{split}-{task}-{condition}-rule-{group_index:05d}",
        "semantic_key": semantic_key,
        "split": split,
        "task": task,
        "condition": condition,
        "has_counterfactual": has_counterfactual,
        "rule_a": rule_a,
        "rule_b": rule_b,
        "query_a": list(query_a),
        "query_b": list(query_b),
        "answer_a": list(answer_a),
        "answer_b": list(answer_b),
        "demonstrations_a": demos_a,
        "demonstrations_b": demos_b,
        "changed_components": changed_components,
        "complexity": {"query_length": len(query_a)},
    }


def build_repair_manifest(*, seed: int, sizes: Mapping[str, int]) -> dict:
    required = {"dev", "discovery", "confirmation"}
    if set(sizes) != required or any(int(value) <= 0 for value in sizes.values()):
        raise ValueError("sizes must contain positive dev/discovery/confirmation counts")
    items = []
    for split in ("dev", "discovery", "confirmation"):
        for task, condition in REPAIR_CELLS:
            for index in range(int(sizes[split])):
                items.append(
                    _make_item(seed=seed, split=split, task=task, condition=condition, index=index)
                )
    manifest = {
        "schema_version": 2,
        "seed": int(seed),
        "sizes_per_cell": {key: int(value) for key, value in sizes.items()},
        "task_cells": [{"task": task, "condition": condition} for task, condition in REPAIR_CELLS],
        "gate0_serialization": "prose",
        "transfer_serialization": "compact_transfer",
        "induced_demonstration_orders": ["forward", "reverse"],
        "items": items,
    }
    validate_repair_manifest(manifest)
    return manifest


def validate_repair_manifest(manifest: Mapping[str, object]) -> None:
    if manifest.get("schema_version") != 2:
        raise ValueError("unsupported repair manifest schema")
    task_cells = tuple((row["task"], row["condition"]) for row in manifest.get("task_cells", []))
    if task_cells != REPAIR_CELLS:
        raise ValueError("repair task cells differ from the frozen ladder")
    items = manifest.get("items")
    if not isinstance(items, list) or not items:
        raise ValueError("repair manifest items must be nonempty")
    item_ids: set[str] = set()
    semantic_keys: set[str] = set()
    for item in items:
        if item["item_id"] in item_ids or item["semantic_key"] in semantic_keys:
            raise ValueError("duplicate repair item or semantic key")
        item_ids.add(item["item_id"])
        semantic_keys.add(item["semantic_key"])
        cell = (item["task"], item["condition"])
        if cell not in REPAIR_CELLS:
            raise ValueError("unknown repair cell")
        if item["task"] == "format_copy":
            if item["has_counterfactual"] or item["rule_a"] is not None or item["rule_b"] is not None:
                raise ValueError("copy control cannot have a rule counterfactual")
        else:
            if not item["has_counterfactual"]:
                raise ValueError("rule-bearing item lacks counterfactual")
            if item["query_a"] != item["query_b"] or item["answer_a"] == item["answer_b"]:
                raise ValueError("invalid paired counterfactual")
            if len(item["answer_a"]) != len(item["answer_b"]):
                raise ValueError("counterfactual output lengths differ")
        if item["task"] == "program":
            if len(item["rule_a"]["operations"]) != 2 or len(item["rule_b"]["operations"]) != 2:
                raise ValueError("repair programs must have exactly two operations")


def manifest_sha256(manifest: Mapping[str, object]) -> str:
    payload = json.dumps(manifest, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def write_repair_manifest(path: Path | str, manifest: Mapping[str, object]) -> str:
    validate_repair_manifest(manifest)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(manifest, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(payload, encoding="utf-8")
    os.replace(temporary, destination)
    digest = hashlib.sha256(destination.read_bytes()).hexdigest()
    if digest != manifest_sha256(json.loads(destination.read_text(encoding="utf-8"))):
        raise ValueError("repair manifest file hash differs from canonical hash")
    digest_path = destination.with_suffix(".sha256")
    digest_tmp = digest_path.with_suffix(".tmp")
    digest_tmp.write_text(digest + "\n", encoding="utf-8")
    os.replace(digest_tmp, digest_path)
    return digest


def _operation_text(operation: str) -> str:
    if operation == "reverse":
        return "reverse the complete sequence"
    if operation == "pair_swap":
        return "swap positions 1 and 2, 3 and 4, and 5 and 6"
    if operation.startswith("shift_"):
        return f"shift every symbol {int(operation.split('_')[1])} positions forward in cyclic A-to-H order"
    raise ValueError(f"unknown operation {operation!r}")


def render_repair_prompt(
    item: Mapping[str, object],
    *,
    side: str,
    serialization: str,
    demonstration_order: str,
) -> str:
    if side not in {"a", "b"}:
        raise ValueError("side must be a or b")
    if serialization not in {"prose", "compact_transfer"}:
        raise ValueError("unknown serialization")
    induced = (item["task"], item["condition"]) in INDUCED_CELLS
    allowed_orders = {"forward", "reverse"} if induced else {"not_applicable"}
    if demonstration_order not in allowed_orders:
        raise ValueError("invalid demonstration order for repair cell")
    query = _symbols(item[f"query_{side}"])

    if item["task"] == "format_copy":
        if serialization == "prose":
            return f"Copy the following sequence without changing its order or symbols.\nSequence: {query}"
        return f"COPY {query}"

    if item["condition"] == "induced":
        demos = list(item[f"demonstrations_{side}"])
        if demonstration_order == "reverse":
            demos.reverse()
        if serialization == "prose":
            lines = ["Infer the transformation from these examples."]
            for demo in demos:
                lines.append(f"Input: {_symbols(demo['input'])}\nOutput: {_symbols(demo['output'])}")
            lines.append(f"Apply the same transformation.\nInput: {query}")
            return "\n".join(lines)
        lines = [f"{_symbols(demo['input'])} -> {_symbols(demo['output'])}" for demo in demos]
        lines.append(f"{query} ->")
        return "\n".join(lines)

    rule = item[f"rule_{side}"]
    if item["task"] == "shift":
        shift = int(rule["shift"])
        if serialization == "prose":
            instruction = (
                "Use cyclic alphabet order A, B, C, D, E, F, G, H. "
                f"Replace every input symbol with the symbol {shift} positions forward, wrapping after H."
            )
        else:
            instruction = f"SHIFT +{shift} MOD 8"
    elif item["task"] == "program":
        operations = list(rule["operations"])
        if serialization == "prose":
            instruction = "Starting from the input, apply these operations in order: " + "; then ".join(
                _operation_text(operation) for operation in operations
            ) + "."
        else:
            instruction = "PROGRAM " + " THEN ".join(operations)
    elif item["task"] == "finite_state":
        if serialization == "prose":
            instruction = (
                "Map A, B, C, D to indices 0, 1, 2, 3 and start in state 0. "
                "For each input index i, update state q=(q+T[i]) modulo 4, then emit the symbol at index "
                f"(q+E[i]) modulo 4. T is {list(rule['transition'])}; E is {list(rule['emission'])}."
            )
        else:
            instruction = (
                "A=0,B=1,C=2,D=3; q=0; q=(q+T[i])%4; y=(q+E[i])%4; "
                f"T={list(rule['transition'])}; E={list(rule['emission'])}"
            )
    else:
        raise ValueError("unknown explicit repair task")
    return f"{instruction}\nInput: {query}" if serialization == "prose" else f"{instruction}\n{query} ->"
