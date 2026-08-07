# Phase A standard hyperparameter diagnostic and evaluation-headroom audit

Date: 2026-08-02

## Decision summary

The initial `standard < base` result was a hyperparameter artifact. On the frozen
500-problem dev split, lowering the learning rate from `2e-5` to `2e-6` reverses the
degradation at both 38 and 114 optimizer steps. The predeclared dev rule selects
`lr=2e-6`, 114 optimizer steps. On the untouched test subset its point estimate is above
base, but the paired confidence interval crosses zero, so the preregistered first-level
gate still fails. Phase A stops without starting any pause arm and without a conclusion
about the pause hypothesis.

## Original Phase A training hyperparameters

- Model: Qwen2.5-3B-Instruct with exactly one mean-initialized `<pause>` token.
- Update type: full-parameter FSDP fine-tuning; no LoRA (`lora_rank=0`).
- Optimizer: PyTorch AdamW, betas `(0.9, 0.999)`, weight decay `0.01`, gradient clip
  `1.0`.
- Learning rate: constant `2e-5`; no warmup (`warmup_ratio=0`, 0 warmup steps).
- Duration: 3 epochs, 114 optimizer steps over 2,441 retained training rows.
- Batch: global train batch size 64; micro batch size 2 on one H100; dynamic token
  batching with `max_token_len_per_gpu=4096`.
- Numerics/engine: FSDP, bfloat16 engine, gradient checkpointing, remove-padding path.
- Sequence policy: all-arm `max_length=2048`, `truncation=error`,
  `pad_mode=no_padding`; the custom dataset emits a float32 `loss_mask`.
- Run seeds: `20260802` and `20260803`.

## Standard-only diagnostic

Selection used only the frozen 500-problem dev split, with 3 generations per problem
for each of 2 run seeds. The untouched test subset was not used to choose the setting.

| Setting | Seed 20260802 | Seed 20260803 | Pooled/mean | Difference from base |
|---|---:|---:|---:|---:|
| base | 85.33% | 84.80% | 85.07% | -- |
| `lr=2e-5`, 38 steps | 78.20% | 78.93% | 78.57% | -6.50 pp |
| `lr=2e-6`, 38 steps | 88.47% | 87.73% | 88.10% | +3.03 pp |
| `lr=2e-6`, 114 steps | 90.40% | 89.80% | **90.10%** | **+5.03 pp** |
| `lr=2e-7`, 114 steps | 89.40% | 89.73% | 89.57% | +4.50 pp |

Interpretation: fewer steps alone does not repair the original LR (`78.57%`), while
lowering LR does at both durations. The selected 114-step result is also stable across
the two seeds (0.60 pp range). The evidence therefore points to an overly large original
learning rate, not a general failure of standard distillation.

Adopted nominal Phase A setting: `lr=2e-6`, 114 optimizer steps, with every other
training choice unchanged. The separately required `pause_nll_lrcomp` setting remains
`2e-6 * 1.25625 = 2.5125e-6`.

## Frozen-test first-level gate rerun

The two selected-standard evaluation seeds achieved 80.83% and 79.83%; pooled accuracy
is 80.33%, versus pooled base accuracy 78.92%. The paired problem-level difference is
+1.42 pp, with 95% problem-cluster bootstrap CI [-1.08, +3.92] pp (10,000 replicates,
bootstrap seed `20260802`). Because the lower bound is not above zero, `standard` is not
significantly better than `base` under the frozen criterion.

Result: the training degradation was repaired, but the ordered first-level gate remains
failed for lack of a clear margin on the 400-problem test subset. The main pause gate is
not evaluated, and this is not evidence for or against the pause hypothesis. The
gate-dependent shared-k/lambda sweep never ran and was cancelled.

## Base error distribution and headroom

The frozen 400-problem GSM8K subset has 2 evaluation seeds x 3 samples = 2,400 base
generations. Overall base accuracy is 78.92%, leaving 21.08 percentage points of nominal
headroom. Outcomes are 1,894 correct, 505 wrong, and 1 truncated.

Per-problem correct counts out of six generations:

| Correct out of 6 | Problems | Fraction of 400 |
|---:|---:|---:|
| 0 | 27 | 6.75% |
| 1 | 21 | 5.25% |
| 2 | 20 | 5.00% |
| 3 | 19 | 4.75% |
| 4 | 30 | 7.50% |
| 5 | 42 | 10.50% |
| 6 | 241 | 60.25% |

Thus 27 problems are stable-hard (0/6), 132 are stochastic (1--5/6), and 241 are at
the observed ceiling (6/6). The 60.25% ceiling mass will compress small improvements.

Two model-independent difficulty proxies show a consistent but limited hardening:

- Reference-solution character-length quartiles have base accuracies 88.33%, 81.33%,
  73.00%, and 73.00%. The longest half is 200 problems at 73.00% accuracy, giving
  about 27 pp headroom.
- Problems with 0--2, 3--4, and at least 5 annotated calculations have base accuracies
  84.97% (132 problems), 76.97% (199), and 72.95% (69), respectively.

Do not define the main hard subset from these observed base errors: selecting the 27
0/6 problems would condition on model noise and invite regression-to-the-mean bias.

## Evaluation recommendation

Keep the full frozen GSM8K-400 evaluation, and predeclare its longest-solution half as a
secondary within-GSM8K sensitivity stratum. This increases headroom only modestly, from
21.08 pp to 27.00 pp, so add a fixed MATH level 1--3 subset as a secondary dynamic-range
benchmark if evaluation budget permits. MATH should not replace GSM8K and should not
change training data; it measures a harder, partly shifted domain. No MATH dataset is
currently cached in this workspace, and no MATH evaluation was run in this diagnostic.

## Artifacts and jobs

- Original failed gate: `results/phase_a/precondition_gate.json`
- Base headroom statistics: `results/phase_a/base_headroom.json`
- Dev diagnostic decision: `results/phase_a/standard_diagnostic_decision.json`
- Rerun gate statistics: `results/phase_a/standard_diagnostic_test_gate.json`
- Scan array: AI job `19627464` (all 10 tasks completed successfully)
- Decision job: shared CPU job `19627470` (completed successfully)
- Frozen-test rerun: AI array `19627521` (both tasks completed successfully)
- Gate job: shared CPU job `19627522` (wrote the valid failed-gate artifact and exited 2
  by design)
- Gate-blocked downstream jobs `19627693` and `19627695` were cancelled without running

## Verification

- Project-scoped test suite: 40 passed, 2 environment deprecation warnings.
- All six relevant Slurm scripts pass `bash -n`; both new analysis modules pass
  `py_compile`.
- No job in the shared-k/lambda sweep or any other pause arm consumed a GPU step.
