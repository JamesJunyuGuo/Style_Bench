# Phase 0 Inference-Only Controller Substrate Probe Implementation Plan

**Goal:** Build, validate, and launch the approved inference-only causal-controller probe on Qwen2.5-0.5B-Instruct with a fail-closed 1.5B fallback.

**Architecture:** Deterministic task generation produces one hashed manifest with dev/discovery/confirmation splits. A Hugging Face runner performs generation and scoring, freezes discovery-selected layers and heads, and executes confirmation interventions only after Gate 0. One analyzer writes consolidated artifacts with item-clustered bootstrap intervals.

**Tech stack:** Python 3.11, PyTorch, Hugging Face Transformers, pytest, JSONL, consolidated tensors, and Slurm on Anvil AI/H100.

**Execution mode:** Inline execution in the current workspace. Do not modify `verl/`, create a worktree, commit, or use subagents. Existing user changes remain untouched.

## File map

- Create `src/controller_probe_tasks.py`: exact task interpreters, paired split generation, prompt rendering, tokenizer audit, and manifest hashing.
- Create `src/controller_probe_interventions.py`: residual/head hooks, patch controls, and attention-edge interventions.
- Create `src/controller_probe.py`: CLI, model resolution, scoring, gates, resume logic, bootstrap analysis, and reports.
- Create `tests/test_controller_probe.py`: construction, hook, gate, resume, and statistics tests.
- Create `slurm/controller_probe_phase0.slurm`: one fail-closed AI/H100 job with a preflight-derived wall time.
- Modify `SPEC_01.md` and `AGENTS.md`: freeze the approved addendum and current execution state.

## Task 1: Freeze the experiment in authoritative docs

**Files:** `SPEC_01.md`, `AGENTS.md`

- [ ] Append the exact claims/non-claims, model fallback, task ladder, split isolation, interventions, Gate 0/1/2 thresholds, and stop rules to `SPEC_01.md`.
- [ ] Point `AGENTS.md` to the design and state that no training, unseen-topology inference comparison, or real benchmark is authorized.
- [ ] Verify every frozen gate is present with `rg` and run `git diff --check -- SPEC_01.md AGENTS.md`.

## Task 2: Implement deterministic tasks and manifests

**Files:** `src/controller_probe_tasks.py`, `tests/test_controller_probe.py`

- [ ] Write failing tests for cyclic shift, finite-state transition/emission, compositional programs, component-only counterfactuals, and degenerate-pair rejection.

```python
def test_fst_transition_and_emission_are_exact():
    rule = FSTRule(n_states=3, transition=(1, 2, 1), emission=(0, 2, 1))
    assert execute_fst(rule, (0, 1, 2), initial_state=0) == (1, 1, 0)


def test_program_counterfactual_changes_one_component():
    source = ProgramRule(("shift_1", "reverse"))
    target = ProgramRule(("shift_2", "reverse"))
    pair = build_program_pair(source, target, (0, 1, 2, 3))
    assert pair.changed_components == (0,)
    assert pair.answer_a != pair.answer_b
```

- [ ] Run `pytest -q tests/test_controller_probe.py`; expect import failure.
- [ ] Implement immutable rule/item dataclasses and pure interpreters without model imports.
- [ ] Add failing tests for deterministic splits, semantic disjointness, two serializations, two demonstration orders, matched queries/output lengths, uniqueness, and SHA256 stability.
- [ ] Implement `build_manifest`, `validate_manifest`, and atomic `write_manifest`.
- [ ] Run the tests; task and manifest tests must pass.

## Task 3: Implement scoring, clustered inference, and gates

**Files:** `src/controller_probe.py`, `tests/test_controller_probe.py`

- [ ] Write failing tests for exact parsing, per-symbol accuracy, target flips, sequence-log-probability contrast, reproducible cluster bootstrap, and threshold boundaries.

```python
def test_gate0_is_fail_closed_at_thresholds():
    passing = gate0({"parse_rate": .95, "exact_accuracy": .60,
                     "chance_accuracy": .10, "chance_margin_ci_low": .20},
                    calibration=False)
    assert passing["pass"] is True
    failing = gate0({"parse_rate": .949, "exact_accuracy": .99,
                     "chance_accuracy": .10, "chance_margin_ci_low": .50},
                    calibration=False)
    assert failing["pass"] is False
```

- [ ] Implement pure `parse_answer`, `score_behavior`, `cluster_bootstrap`, `gate0`, `gate1`, and `gate2` with schema validation.
- [ ] Run the tests; scoring and gate tests must pass.

## Task 4: Implement behavioral inference and tokenizer preflight

**Files:** `src/controller_probe.py`, `tests/test_controller_probe.py`

- [ ] Write failing tiny-model tests for prompt token spans, answer spans, resume keys, and local-only resolution.
- [ ] Implement `preflight` to resolve cached snapshots, audit symbol tokenization, render prompts, validate input lengths, and write preflight JSON without weights.
- [ ] Implement `behavior` with `local_files_only=True`, greedy generation, answer-span teacher forcing, and consolidated JSONL keyed by model/item/rendering/condition.
- [ ] Persist manifest hash, model revision, prompt hash, parse result, exact/token scores, and sequence log probability in every row.
- [ ] Run tests and Python compilation.

## Task 5: Implement causal patching and hook validation

**Files:** `src/controller_probe_interventions.py`, `src/controller_probe.py`, `tests/test_controller_probe.py`

- [ ] Write a failing tiny-model test that replaces a known attention-head output at one layer/position and matches a direct reference computation.
- [ ] Implement hook context managers that remove hooks on success or error and assert one semantic position per sequence.
- [ ] Implement residual scan with final-20%-layer exclusion, middle-band freeze, head discovery, top-eight selection, and zero-qualified-head failure.
- [ ] Implement frozen-head patch, mean ablation, equal-norm random, wrong layer/head, same-rule patch, discovery-only cross-query vector, and cross-serialization transfer.
- [ ] Implement query-to-demonstration edge blocking and activation rescue only after confirmed head-patch success.
- [ ] Test tensor-slice isolation, split non-overlap, and refusal of an unfrozen candidate file.
- [ ] Run all hook tests.

## Task 6: Implement staged fallback and report

**Files:** `src/controller_probe.py`, `tests/test_controller_probe.py`

- [ ] Implement `behavior -> gate0 -> discovery -> freeze -> confirmation -> gate1/gate2 -> path_test`, skipping downstream stages after failure.
- [ ] Load 1.5B only when 0.5B has no eligible complex cell; never pool models or select the stronger after running both.
- [ ] Persist only `manifest.json`, `manifest.sha256`, `rows.jsonl`, `candidates.json`, `activation_summaries.pt`, `summary.json`, and `report.md`.
- [ ] Test interrupted resume, duplicate prevention, and manifest/candidate hash mismatch aborts.
- [ ] Run all new tests and compilation.

## Task 7: Add the measured Slurm launch

**Files:** `slurm/controller_probe_phase0.slurm`

- [ ] Read and apply the `anvil-hpc` instructions before editing or submitting.
- [ ] Use `cis250190-ai` / `ai`, one H100, 16 CPUs, offline caches, the shared environment, absolute paths, one temporary directory, and consolidated outputs.
- [ ] Set the wall time only after a GPU smoke measures throughput; request projected full time plus 25% and startup margin.
- [ ] Run shell syntax and portal/account checks.

## Task 8: Freeze, smoke, project runtime, and submit

**Files:** `data/controller_probe_phase0/manifest.json`, `data/controller_probe_phase0/manifest.sha256`, `results/controller_probe_phase0/`, `AGENTS.md`

- [ ] Generate and hash the complete manifest before model inference.
- [ ] Run tests, compilation, shell syntax, manifest validation, and request uniqueness checks.
- [ ] Submit a bounded H100 smoke for model loading, a small behavior prefix, and one intervention without scientific result rows.
- [ ] Compute projected stage times from the smoke and freeze the final wall time.
- [ ] Submit exactly one fail-closed full job; submit no topology training, benchmark evaluation, or bypassing dependency.
- [ ] Record job ID, manifest hash, requested/projected time, snapshots, and state in `AGENTS.md`.
- [ ] A submitted job is not a result; report Gate 0/1/2 only from validated completed artifacts.

## Completion verification

- [ ] Run `pytest -q tests/test_controller_probe.py`.
- [ ] Compile all three new Python modules.
- [ ] Run `bash -n slurm/controller_probe_phase0.slurm`.
- [ ] Run `git diff --check` on the exact touched paths.
- [ ] Preserve every negative gate and partial failure.

