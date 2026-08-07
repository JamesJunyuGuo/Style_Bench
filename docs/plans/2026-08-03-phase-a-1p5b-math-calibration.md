# Phase A on 1.5B/MATH Calibration Plan

**Goal:** Produce every student/task-specific prerequisite and an auditable Addendum C
for Phase A on Qwen2.5-1.5B-Instruct/MATH, without launching Phase A.

**Boundary:** No Phase-A standard gate, k/lambda sweep, placement-arm training, or
Phase-B run is authorized. The historical 0.5B/MATH cell remains indeterminate due to
truncation and does not block this work, but it is a required Phase-B turning-point
measurement and its truncation must be repaired after Phase A.

## 1. Freeze selection and budgets

- [x] Record 1.5B/MATH-500 as the selected qualified cell and 0.5B/MATH as truncated.
- [x] Set root-level training/evaluation budgets to 4096.
- [x] Cancel stale job 19637484.

## 2. Length audit and dev freeze (CPU)

- [x] Add tests for exact k=8 full-chat token lengths, top-quarter counts, overlength
  reporting, and disjoint deterministic dev selection.
- [x] Tokenize all 6434 retained MATH traces with the selected 1.5B tokenizer.
- [x] Report standard, reweight, uniform-k8, and top-quarter-k8 distributions, maxima,
  P_max, and every over-4096 row before writing training parquet.
- [x] Freeze a level-stratified 500-problem dev set from MATH test, excluding conservative
  question collisions with retained train and MATH-500; record seed 20260802, the two
  surgical replacements, and the revised ID hash.

## 3. Reference evaluation (AI portal)

- [ ] Re-evaluate only selected 1.5B/MATH-500 base and existing standard checkpoints at
  max_new_tokens 4096, three seeds and five samples/problem.
- [ ] Require both pooled truncation rates below 2% and consolidate generations.

## 3b. Effective-epoch correction (after user approves Phase A)

- [ ] Before k/lambda or placement arms, sweep standard optimizer steps 114/228/342 at
  fixed LR 2e-6 with two seeds on frozen dev.
- [ ] Select highest pooled dev accuracy (exact tie: fewer steps), then use that one step
  count for every trained arm. The queued 114-step reference is descriptive only.

## 4. Student-specific signals and sign audit (AI portal plus CPU consolidation)

- [ ] Score all admitted retained traces with local 1.5B and 14B Instruct models using
  identical rendered text, token IDs, offsets, context, and loss span.
- [ ] Compute nll, excess_nll, and depth_sat top-quarter selections with minimum one.
- [ ] Validate all rows and consolidate shards into one signals JSONL.
- [ ] Audit excess-NLL sign, rank pattern, hardest steps, and boxed-final versus non-final
  offsets on 3-5 complete traces and globally.

## 5. MATH emission probe and calibration (AI portal)

- [x] Freeze a 256-train/64-eval MATH probe split and pause_uniform k=8 parquet.
- [ ] Train weights 0.01/0.05/0.2/0.5/1.0 at seeds 20260802/03/04 under the selected
  1.5B/MATH nominal regime; measure emission, pause/k, cap hits, and parse failures.
- [ ] Select the robust minimum, calculate C from audited P_max, recompute dilution and
  LR compensation, and rerun sanity #3 across k=2/4/8.

## 6. Build and validate Phase-A data, then stop

- [ ] Build standard/reweight/uniform sweep data at 4096 and placement data only as needed
  for validation; apply one explicit common population policy across arms.
- [ ] Assert no_padding, float32 loss_mask, nonzero pause weights, fixed C, and no
  truncation under 4096.
- [ ] Write one calibration report and Phase-A-on-1.5B/MATH addendum with exact paths,
  hashes, job IDs, calibration values, and unresolved caveats.
- [ ] Stop and request user confirmation before any Phase-A run.
