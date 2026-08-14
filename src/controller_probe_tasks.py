"""Deterministic symbolic tasks for the causal-controller substrate probe."""

from __future__ import annotations

import hashlib
import json
import os
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence


SYMBOLS = tuple("ABCDEFGH")
TASK_CELLS = (
    ("calibration_shift", "induced"),
    ("finite_state", "explicit"),
    ("finite_state", "induced"),
    ("compositional_program", "induced"),
)


@dataclass(frozen=True)
class FSTRule:
    n_states: int
    transition: tuple[int, ...]
    emission: tuple[int, ...]

    def __post_init__(self) -> None:
        if self.n_states < 2:
            raise ValueError("n_states must be at least two")
        if not self.transition or len(self.transition) != len(self.emission):
            raise ValueError("transition and emission must have equal nonzero length")
        for value in (*self.transition, *self.emission):
            if not 0 <= value < self.n_states:
                raise ValueError("rule entries must be valid states")


@dataclass(frozen=True)
class ProgramRule:
    operations: tuple[str, ...]
    modulus: int = 8

    def __post_init__(self) -> None:
        if not 2 <= len(self.operations) <= 3:
            raise ValueError("programs must have two or three operations")
        if self.modulus < 4:
            raise ValueError("modulus must be at least four")
        allowed = {"reverse", "pair_swap"} | {f"shift_{value}" for value in range(1, self.modulus)}
        if any(operation not in allowed for operation in self.operations):
            raise ValueError("unknown program operation")


def execute_shift(sequence: Sequence[int], *, shift: int, modulus: int) -> tuple[int, ...]:
    return tuple((value + shift) % modulus for value in sequence)


def execute_fst(rule: FSTRule, sequence: Sequence[int], *, initial_state: int = 0) -> tuple[int, ...]:
    state = initial_state
    output = []
    for symbol in sequence:
        if not 0 <= symbol < len(rule.transition):
            raise ValueError("input symbol outside rule alphabet")
        state = (state + rule.transition[symbol]) % rule.n_states
        output.append((state + rule.emission[symbol]) % rule.n_states)
    return tuple(output)


def execute_program(rule: ProgramRule, sequence: Sequence[int]) -> tuple[int, ...]:
    values = tuple(sequence)
    for operation in rule.operations:
        if operation == "reverse":
            values = tuple(reversed(values))
        elif operation == "pair_swap":
            swapped = list(values)
            for index in range(0, len(values) - 1, 2):
                swapped[index], swapped[index + 1] = swapped[index + 1], swapped[index]
            values = tuple(swapped)
        elif operation.startswith("shift_"):
            values = execute_shift(values, shift=int(operation.split("_")[1]), modulus=rule.modulus)
        else:  # guarded by ProgramRule validation
            raise AssertionError(operation)
    return values


def _sequence(rng: random.Random, *, length: int, modulus: int) -> tuple[int, ...]:
    return tuple(rng.randrange(modulus) for _ in range(length))


def _fst_rule(rng: random.Random, *, n_states: int = 4, alphabet_size: int = 4) -> FSTRule:
    return FSTRule(
        n_states=n_states,
        transition=tuple(rng.randrange(n_states) for _ in range(alphabet_size)),
        emission=tuple(rng.randrange(n_states) for _ in range(alphabet_size)),
    )


def _program_rule(rng: random.Random) -> ProgramRule:
    grammar = ("reverse", "pair_swap", "shift_1", "shift_2", "shift_3")
    length = 2 + rng.randrange(2)
    return ProgramRule(tuple(rng.choice(grammar) for _ in range(length)))


def _demos_for_shift(shift: int, rng: random.Random) -> list[dict]:
    demos = []
    for _ in range(4):
        inputs = _sequence(rng, length=4, modulus=8)
        demos.append({"input": list(inputs), "output": list(execute_shift(inputs, shift=shift, modulus=8))})
    return demos


def _demos_for_fst(rule: FSTRule, rng: random.Random) -> list[dict]:
    demos = []
    for _ in range(8):
        inputs = _sequence(rng, length=4, modulus=len(rule.transition))
        demos.append({"input": list(inputs), "output": list(execute_fst(rule, inputs))})
    return demos


def _demos_for_program(rule: ProgramRule, rng: random.Random) -> list[dict]:
    demos = []
    for _ in range(6):
        inputs = _sequence(rng, length=6, modulus=rule.modulus)
        demos.append({"input": list(inputs), "output": list(execute_program(rule, inputs))})
    return demos


def _stable_seed(*parts: object) -> int:
    payload = "|".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def _make_item(
    *,
    rule_rng: random.Random,
    query_rng: random.Random,
    split: str,
    task: str,
    condition: str,
    index: int,
    group_index: int,
) -> dict:
    if task == "calibration_shift":
        shift_a = rule_rng.randrange(1, 8)
        shift_b = rule_rng.choice([value for value in range(1, 8) if value != shift_a])
        query = _sequence(query_rng, length=5, modulus=8)
        answer_a = execute_shift(query, shift=shift_a, modulus=8)
        answer_b = execute_shift(query, shift=shift_b, modulus=8)
        rule_a = {"shift": shift_a, "modulus": 8}
        rule_b = {"shift": shift_b, "modulus": 8}
        demos_a = _demos_for_shift(shift_a, rule_rng)
        demos_b = _demos_for_shift(shift_b, rule_rng)
        changed = ["shift"]
    elif task == "finite_state":
        rule_a_obj = _fst_rule(rule_rng)
        change_transition = group_index % 2 == 0
        while True:
            candidate = _fst_rule(rule_rng)
            rule_b_obj = FSTRule(
                n_states=rule_a_obj.n_states,
                transition=candidate.transition if change_transition else rule_a_obj.transition,
                emission=rule_a_obj.emission if change_transition else candidate.emission,
            )
            changed_values = rule_b_obj.transition if change_transition else rule_b_obj.emission
            original_values = rule_a_obj.transition if change_transition else rule_a_obj.emission
            if changed_values != original_values:
                break
        while True:
            query = _sequence(query_rng, length=6, modulus=len(rule_a_obj.transition))
            answer_a = execute_fst(rule_a_obj, query)
            answer_b = execute_fst(rule_b_obj, query)
            if answer_a != answer_b:
                break
        rule_a = asdict(rule_a_obj)
        rule_b = asdict(rule_b_obj)
        demos_a = _demos_for_fst(rule_a_obj, rule_rng)
        demos_b = _demos_for_fst(rule_b_obj, rule_rng)
        changed = ["transition" if change_transition else "emission"]
    elif task == "compositional_program":
        rule_a_obj = _program_rule(rule_rng)
        component = rule_rng.randrange(len(rule_a_obj.operations))
        grammar = ("reverse", "pair_swap", "shift_1", "shift_2", "shift_3")
        replacement = rule_rng.choice([op for op in grammar if op != rule_a_obj.operations[component]])
        operations = list(rule_a_obj.operations)
        operations[component] = replacement
        rule_b_obj = ProgramRule(tuple(operations), modulus=rule_a_obj.modulus)
        while True:
            query = _sequence(query_rng, length=6, modulus=rule_a_obj.modulus)
            answer_a = execute_program(rule_a_obj, query)
            answer_b = execute_program(rule_b_obj, query)
            if answer_a != answer_b:
                break
        rule_a = asdict(rule_a_obj)
        rule_b = asdict(rule_b_obj)
        demos_a = _demos_for_program(rule_a_obj, rule_rng)
        demos_b = _demos_for_program(rule_b_obj, rule_rng)
        changed = [f"operation_{component}"]
    else:
        raise ValueError(f"unknown task {task!r}")

    rule_pair_id = f"{split}-{task}-{condition}-rule-{group_index:05d}"
    semantic_payload = {"split": split, "task": task, "condition": condition, "index": index, "query": query, "a": rule_a, "b": rule_b}
    semantic_key = hashlib.sha256(json.dumps(semantic_payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return {
        "item_id": f"{split}-{task}-{condition}-{index:05d}",
        "pair_id": f"{split}-{task}-{condition}-{index:05d}",
        "rule_pair_id": rule_pair_id,
        "semantic_key": semantic_key,
        "split": split,
        "task": task,
        "condition": condition,
        "complexity": {"query_length": len(query)},
        "rule_a": rule_a,
        "rule_b": rule_b,
        "query_a": list(query),
        "query_b": list(query),
        "answer_a": list(answer_a),
        "answer_b": list(answer_b),
        "demonstrations_a": demos_a,
        "demonstrations_b": demos_b,
        "changed_components": changed,
    }


def build_manifest(*, seed: int, sizes: Mapping[str, int]) -> dict:
    required = {"dev", "discovery", "confirmation"}
    if set(sizes) != required or any(int(value) <= 0 for value in sizes.values()):
        raise ValueError("sizes must contain positive dev/discovery/confirmation counts")
    items = []
    for split in ("dev", "discovery", "confirmation"):
        for task, condition in TASK_CELLS:
            for index in range(int(sizes[split])):
                group_index = index // 4
                items.append(
                    _make_item(
                        rule_rng=random.Random(_stable_seed(seed, split, task, condition, "rule", group_index)),
                        query_rng=random.Random(_stable_seed(seed, split, task, condition, "query", index)),
                        split=split,
                        task=task,
                        condition=condition,
                        index=index,
                        group_index=group_index,
                    )
                )
    manifest = {
        "schema_version": 1,
        "seed": seed,
        "sizes_per_cell": {key: int(value) for key, value in sizes.items()},
        "task_cells": [{"task": task, "condition": condition} for task, condition in TASK_CELLS],
        "serializations": ["compact", "prose"],
        "demonstration_orders": ["forward", "reverse"],
        "items": items,
    }
    validate_manifest(manifest)
    return manifest


def validate_manifest(manifest: Mapping) -> None:
    if manifest.get("schema_version") != 1:
        raise ValueError("unsupported manifest schema")
    items = manifest.get("items")
    if not isinstance(items, list) or not items:
        raise ValueError("manifest items must be a nonempty list")
    item_ids = set()
    semantic_keys = set()
    for item in items:
        if item["item_id"] in item_ids or item["semantic_key"] in semantic_keys:
            raise ValueError("duplicate item or semantic key")
        item_ids.add(item["item_id"])
        semantic_keys.add(item["semantic_key"])
        if item["query_a"] != item["query_b"]:
            raise ValueError("paired queries differ")
        if item["answer_a"] == item["answer_b"]:
            raise ValueError("counterfactual answers must differ")
        if len(item["answer_a"]) != len(item["answer_b"]):
            raise ValueError("counterfactual output lengths differ")


def manifest_sha256(manifest: Mapping) -> str:
    payload = json.dumps(manifest, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def write_manifest(path: Path | str, manifest: Mapping) -> str:
    validate_manifest(manifest)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(manifest, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(payload, encoding="utf-8")
    os.replace(temporary, destination)
    loaded = json.loads(destination.read_text(encoding="utf-8"))
    digest = manifest_sha256(loaded)
    digest_path = destination.with_suffix(".sha256")
    digest_tmp = digest_path.with_suffix(".tmp")
    digest_tmp.write_text(digest + "\n", encoding="utf-8")
    os.replace(digest_tmp, digest_path)
    return digest


def _symbols(values: Iterable[int]) -> str:
    return " ".join(SYMBOLS[value] for value in values)


def render_prompt(item: Mapping, *, side: str, serialization: str, demonstration_order: str) -> str:
    if side not in {"a", "b"}:
        raise ValueError("side must be a or b")
    if serialization not in {"compact", "prose"}:
        raise ValueError("unknown serialization")
    if demonstration_order not in {"forward", "reverse"}:
        raise ValueError("unknown demonstration order")
    demos = list(item[f"demonstrations_{side}"])
    if demonstration_order == "reverse":
        demos.reverse()
    lines = []
    if item["condition"] == "explicit" and item["task"] == "finite_state":
        rule = item[f"rule_{side}"]
        if serialization == "compact":
            lines.append(
                "A=0,B=1,C=2,D=3; start q=0; for each input index i: "
                "q=(q+T[i]) mod states; emit index (q+E[i]) mod states. "
                f"T={list(rule['transition'])}; E={list(rule['emission'])}; states={rule['n_states']}"
            )
        else:
            lines.append(
                "Map A, B, C, D to 0, 1, 2, 3 and start in state zero. For each input index i, "
                "add transition T[i] to the state modulo the number of states. Emit the symbol whose index is "
                "the updated state plus E[i], again modulo the number of states. "
                f"T is {list(rule['transition'])}; E is {list(rule['emission'])}; there are {rule['n_states']} states."
            )
    else:
        for demo in demos:
            if serialization == "compact":
                lines.append(f"{_symbols(demo['input'])} -> {_symbols(demo['output'])}")
            else:
                lines.append(f"Input: {_symbols(demo['input'])}\nOutput: {_symbols(demo['output'])}")
    query = _symbols(item[f"query_{side}"])
    if serialization == "compact":
        lines.append(f"{query} ->")
    else:
        lines.append(f"Apply the same rule.\nInput: {query}\nOutput:")
    return "\n".join(lines)
