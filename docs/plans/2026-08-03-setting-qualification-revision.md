# Setting Qualification Revision Implementation Plan

**Goal:** Remove evaluation-length confounding, increase power for the borderline
1.5B/MATH cell, and add the 0.5B GSM8K/MATH cells without starting Phase A.

**Architecture:** Execute three hard-gated stages in order. Each stage writes a
new immutable result root and a consolidated low-inode report; no historical
Addendum-A artifact is overwritten. A shared evaluation config supplies one
`max_new_tokens` value to every arm. Revised eligibility records C2 but excludes
it from the conjunction, while C1/C3/C4/C5/C6 remain binding.

**Execution:** Inline in the current session. No subagents, Superpowers plugin,
Git commits, or pause-arm launches are authorized.

---

### Task 1: Freeze the amendment

**Files:** `SPEC_01.md`, `AGENTS.md`

- [ ] Add the truncation gate: start at 2048, re-evaluate all four existing
  base/standard cells, and increase the one shared value until every pooled arm
  has truncation rate below 2%.
- [ ] Record that C2 is advisory for new data; C1/C3/C4/C5/C6 bind eligibility.
- [ ] Record MATH-500, five samples/problem/seed, and three seeds for the
  1.5B/MATH power run.
- [ ] Record the 0.5B two-cell extension and the selection priority.

### Task 2: Build and test the truncation re-evaluation pipeline

**Files:** `configs/eval_common.sh`, `src/analyze_eval_truncation.py`,
`tests/test_eval_truncation.py`, `slurm/setting_scan_reval_shared_limit.slurm`,
`slurm/setting_scan_reval_analyze.slurm`

- [ ] Write tests asserting that mixed max-token values fail, an arm at exactly
  2% fails, all arms below 2% pass, and consolidation validates every expected
  sample before deleting per-run generation files.
- [ ] Run the new tests and observe the intended failures.
- [ ] Implement the minimal analyzer and shared shell config.
- [ ] Run the tests to green and syntax-check both Slurm scripts.

### Task 3: Run the truncation gate

- [ ] Submit 16 evaluation-only AI tasks: four cells x base/standard x two seeds.
- [ ] Require the shared value from `configs/eval_common.sh`; reuse existing
  checkpoints and frozen 400-problem inputs.
- [ ] Consolidate generations into one JSONL file and report pooled plus
  seed-level truncation rates.
- [ ] If any pooled arm is at least 2%, raise the shared value and repeat all 16
  tasks in a new result root. Do not begin Task 4 before this passes.

### Task 4: Increase 1.5B/MATH power

**Files:** a cached `HuggingFaceH4/MATH-500` snapshot, a deterministic 500-row
JSONL manifest, one third-seed standard checkpoint, power-evaluation Slurm and
analysis scripts.

- [ ] After Task 3 passes, finish/download MATH-500 and validate 500 unique rows.
- [ ] Train standard seed 20260804 at LR 2e-6 for 114 steps on the unchanged
  6433-row training parquet.
- [ ] Evaluate base and standard at seeds 20260802/20260803/20260804, five
  samples/problem/seed, using the shared max token value.
- [ ] Compute the paired 10,000-replicate problem bootstrap and report the
  narrower CI without changing C5.

### Task 5: Add the 0.5B cells

- [ ] Only after Task 4, obtain Qwen2.5-0.5B-Instruct and create the same
  mean-initialized `<pause>` base checkpoint.
- [ ] Train standard at LR 2e-6/114 steps for GSM8K and MATH using the same
  frozen training data and shared length settings.
- [ ] Evaluate GSM8K and MATH with the frozen evaluation protocol and at least
  the same three run seeds used by the revised scan.
- [ ] Measure C4 directly; do not pre-exclude 0.5B for presumed weakness.

### Task 6: Final revised decision

- [ ] Produce one Markdown report and one JSON payload containing truncation,
  power, 0.5B, and every criterion's actual value.
- [ ] Eligibility is the conjunction of C1/C3/C4/C5/C6; display C2 as advisory.
- [ ] Prefer 1.5B/MATH if eligible; otherwise consider 1.5B/GSM8K. Report 0.5B
  eligibility separately unless the user authorizes a further priority rule.
- [ ] Update `AGENTS.md`, run project-scoped tests, and leave Phase A paused.
