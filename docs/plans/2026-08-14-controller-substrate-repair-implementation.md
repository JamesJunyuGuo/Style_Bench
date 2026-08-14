# Gate 0-R Controller Substrate Repair Implementation Plan

**Goal:** Implement and execute the approved Addendum-N inference-only
behavioral-substrate repair without changing Addendum-M code or artifacts.

**Architecture:** A new deterministic task module writes schema-v2 manifests
for seven frozen cells. A separate behavior runner renders assistant-prefilled
Qwen prompts, performs unconstrained greedy generation and matched
teacher-forced scoring, then applies model-level fail-closed gates. Dedicated
Slurm scripts complete the pinned 7B cache, run an infrastructure smoke, and
run the formal dev population only after smoke validation.

**Tech stack:** Python, PyTorch, Hugging Face Transformers, pytest, JSONL, and
Slurm on Anvil shared CPU plus AI/H100.

**Execution mode:** Inline in the current workspace. Do not use subagents,
modify `verl/`, install into the shared environment, commit, or create
per-request files.

## File map

- Create `src/controller_probe_repair_tasks.py`: schema-v2 task ladder,
  interpreters, renderers, validation, and manifest hashing.
- Create `src/controller_probe_repair.py`: request expansion, assistant prefill,
  generation, dual-answer scoring, gates, resume validation, and reports.
- Create `tests/test_controller_probe_repair.py`: task, prompt, mask, request,
  metric, gate, and resume tests.
- Create `slurm/controller_probe_gate0r_prepare_7b.slurm`: metadata-only cache
  completion and offline snapshot validation.
- Create `slurm/controller_probe_gate0r_smoke.slurm`: 240-request H100
  infrastructure smoke over all three models.
- After smoke review, create `slurm/controller_probe_gate0r_formal.slurm`: a
  5,760-request formal dev run whose wall time is derived from smoke throughput.
- Create `data/controller_probe_gate0r/{manifest,smoke_manifest}.json` and hashes.
- Write results only under `results/controller_probe_gate0r*`.

## Task 1: RED/GREEN schema-v2 task ladder

- [ ] Add failing tests that require exactly seven cells, two-operation programs,
  explicit and induced variants sharing exact interpreters, deterministic
  96/128/256 splits, paired counterfactuals, and copy items without a rule
  counterfactual.
- [ ] Run `pytest -q tests/test_controller_probe_repair.py` and confirm the new
  module import fails.
- [ ] Implement only the task generation, validation, rendering, and hashing
  needed by those tests.
- [ ] Re-run the focused tests and confirm green.

## Task 2: RED/GREEN request and prompt contract

- [ ] Add failing tests for 1,920 dev requests per model, one canonical prose
  rendering for explicit/copy cells, two orders for induced cells, exact resume
  keys, assistant `ANSWER:` prefill, and a frozen compact-transfer renderer.
- [ ] Add a tokenizer-independent fake-tokenizer test that proves the final
  assistant message is continued rather than opening a new assistant turn.
- [ ] Implement request expansion and prefilled prompt construction.
- [ ] Run the focused tests and confirm green.

## Task 3: RED/GREEN scoring and gates

- [ ] Add failing tests for answer-only masks, correct/counterfactual sequence
  log-odds, copy exclusion from preference accuracy, invalid-output categories,
  per-symbol accuracy, clustered intervals, all-positive-controls logic, and
  smallest-eligible-model selection.
- [ ] Implement pure scoring summaries and Gate-0-R rules.
- [ ] Run the focused tests and confirm green.

## Task 4: RED/GREEN resumable runner

- [ ] Add failing tests for duplicate prevention, manifest/model mismatch aborts,
  expected request counts, and a report containing all models rather than only
  the selected/final model.
- [ ] Implement local-only sequential model loading, unconstrained greedy
  generation, manually concatenated answer token IDs for prefix-safe
  teacher-forced scoring, one consolidated JSONL, summary JSON, and report.
- [ ] Add CLI commands `prepare` and `run` with explicit model ID/path pairs.
- [ ] Run focused and full controller tests plus Python compilation.

## Task 5: Freeze manifests and Slurm graph

- [ ] Generate the formal manifest at seed `20260814`, sizes 96/128/256, and a
  separate four-pair smoke manifest before any model output.
- [ ] Record both hashes and validate exact 1,920/80 per-model dev expansion.
- [ ] Write a 10-minute shared-CPU metadata-only 7B preparation job that pins the
  existing revision and fails unless config, tokenizer, index, and all four
  weight shards resolve offline afterward.
- [ ] Write a 10-minute AI/H100 smoke job with all three models and 240 expected
  unique rows. It validates infrastructure but does not gate or mutate the
  formal manifest from observed accuracy.
- [ ] Do not write or submit the formal AI/H100 script until smoke elapsed time
  is measured. Then write its concrete wall time using the declared 1.5x factor
  plus shutdown allowance; no placeholder script is permitted.
- [ ] Run `bash -n` on every script and validate account/partition paths.

## Task 6: Submit and stop at the smoke review boundary

- [ ] Submit the 7B preparation job, then the smoke with `afterok` dependency.
- [ ] Record job IDs and immutable hashes in `AGENTS.md`.
- [ ] When smoke completes, verify state, logs, 240 unique rows, three model
  loads, prefix/mask assertions, and measured throughput.
- [ ] Compute and freeze the formal wall time. Submit the formal job only if the
  infrastructure smoke passes; behavioral smoke accuracy is not a submission
  gate and cannot change the design.
- [ ] Do not submit hidden-state analysis, Gate 1, training, or a semantic task.

## Completion checks

- [ ] `pytest -q tests/test_controller_probe_repair.py tests/test_controller_probe.py`
- [ ] `python -m py_compile src/controller_probe_repair.py src/controller_probe_repair_tasks.py`
- [ ] `bash -n` for all three new Slurm scripts.
- [ ] Manifest hash and request-count validation.
- [ ] `git diff --check` on exactly the touched StyleBench paths.
