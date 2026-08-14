# Extra-Deliberation Causal Scan Implementation Plan

**Goal:** Measure where a fixed extra deliberation turn changes final-answer
correctness for the untrained Qwen2.5-1.5B student, without injecting or training
`<pause>`.

**Architecture:** A CPU-safe manifest builder freezes 80 stratified anchors and
their eligible merged-step boundaries from existing base-dev generations. One
resumable vLLM runner loads the base checkpoint once, generates treatment
deliberations plus paired control/treatment continuations for three seeds, and
writes one consolidated file per stage and seed. A separate analyzer uses the
existing MATH verifier and emits JSON plus Markdown summaries with
problem-clustered inference.

**Files:**

- Create `src/extra_deliberation_scan.py` for sampling, boundary construction,
  prompt rendering, resumable vLLM generation, grading, and aggregation.
- Create `tests/test_extra_deliberation_scan.py` for deterministic sampling,
  boundary eligibility, absence of `<pause>`, paired keys, and clustered
  aggregation.
- Create `slurm/extra_deliberation_scan_1p5b_math.slurm` for one AI-portal H100
  job with a runtime estimate based on the final frozen request count.
- Modify `SPEC_01.md` and `AGENTS.md` to record Addendum I and prevent a future
  session from reverting to untrained-token injection.

## Execution checklist

1. Write unit tests and verify they fail because the new module does not exist.
2. Implement pure sampling, boundary, prompt, and aggregation functions; make
   the unit tests pass.
3. Add `prepare`, `run`, and `analyze` CLI phases with atomic consolidated
   artifacts and per-seed resume checks.
4. Build the frozen manifest before any GPU output exists and record its SHA256,
   stratum counts, boundary distribution, and exact request count.
5. Run unit tests, Python compilation, Slurm `bash -n`, and a no-GPU CLI dry
   validation.
6. Submit exactly one `cis250190-ai/ai` job. Do not add a dependency to the
   independent reweight chain and do not launch pause SFT.

## Success criteria

- Exactly 80 anchors: eight correct and eight wrong per MATH level.
- Every boundary is before the final step and before any boxed answer.
- Treatment/control share question, assistant prefix, continuation instruction,
  sampling seed, and continuation budget; only treatment receives the recorded
  64-token deliberation turn.
- No constructed prompt contains `<pause>`.
- Aggregation uses problems, not individual boundaries, as bootstrap units.
- The report includes net paired delta, 95% interval, rescue, harm,
  truncation/parseability, length, and relative-depth profiles.
