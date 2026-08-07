# SPEC Addendum A setting-qualification report

Phase A pause arms remained stopped throughout this selection scan. The cell
selection uses only whether standard distillation transfers capability; it uses
no pause-arm result.

## Frozen protocol

- Grid: Qwen2.5-{1.5B,3B}-Instruct x {GSM8K,MATH full difficulty}.
- Standard SFT: full-model fine-tuning, LR 2e-6, constant scheduler, zero warmup,
  114 optimizer steps, global batch 64, max_length 2048, truncation=error.
- Evaluation: 400 fixed problems per benchmark, 3 samples/problem at each of
  run seeds 20260802 and 20260803 (6 pooled samples/problem), temperature 0.7.
- Significance: paired problem bootstrap, seed 20260802, 10,000 replicates.
- MATH standard train: 6433 traces after excluding 1 retained trace(s) above the frozen 2048-token limit; no truncation was used. Excluded: math_train_02616 (2324 tokens).

## Full-difficulty MATH teacher retention

| Level | Attempted | Retained | Retention | First-attempt accuracy |
|---|---:|---:|---:|---:|
| Level 1 | 564 | 558 | 98.94% | 98.58% |
| Level 2 | 1348 | 1314 | 97.48% | 94.14% |
| Level 3 | 1592 | 1499 | 94.16% | 89.45% |
| Level 4 | 1690 | 1505 | 89.05% | 80.95% |
| Level 5 | 2304 | 1556 | 67.53% | 53.12% |
| Level ? | 2 | 2 | 100.00% | 100.00% |
| **Overall** | **7500** | **6434** | **85.79%** | **77.91%** |

Pipeline audit: 166 grader-process startup timeouts were archived and excluded from answer-attempt budgets; 69 exhausted transport-retry records were handled the same way. Actual symbolic-grade timeouts remain counted separately.

## Cell measurements and all six preregistered criteria

Teacher-student gap is defined as correctness-filtered teacher retention minus
pooled base sample accuracy, matching the Stage-1 capability measurement.

| Cell | Teacher retention | Base | Standard | Delta [95% CI] | Unparseable | Truncated base/std | Base all-sample ceiling | C1 | C2 | C3 | C4 | C5 | C6 | Eligible |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| qwen25_1p5b_gsm8k | 98.03% | 61.29% | 65.58% | +4.29 [+1.96, +6.67] pp | 0.04% | 0.04%/0.00% | 115/400 (28.75%) | PASS | FAIL | PASS | PASS | PASS | PASS | NO |
| qwen25_3b_gsm8k | 98.03% | 78.92% | 80.33% | +1.42 [-1.08, +3.92] pp | 0.00% | 0.04%/0.08% | 241/400 (60.25%) | PASS | FAIL | FAIL | PASS | FAIL | FAIL | NO |
| qwen25_1p5b_math_full | 85.79% | 45.04% | 47.12% | +2.08 [-0.00, +4.17] pp | 0.00% | 6.92%/10.67% | 77/400 (19.25%) | PASS | PASS | PASS | PASS | FAIL | PASS | NO |
| qwen25_3b_math_full | 85.79% | 61.46% | 60.38% | -1.08 [-3.13, +1.04] pp | 0.00% | 11.12%/10.54% | 163/400 (40.75%) | PASS | FAIL | FAIL | PASS | FAIL | PASS | NO |

### Criterion-by-criterion actual values

#### qwen25_1p5b_gsm8k

1. **PASS** — 98.033%; required `>= 0.70`.
2. **FAIL** — 61.292%; required `0.25 <= value <= 0.60`.
3. **PASS** — 36.742%; required `>= 0.25`.
4. **PASS** — 0.042%; required `< 0.05`.
5. **PASS** — delta=+4.292 pp, 95% CI [+1.958, +6.667] pp; required `paired problem-bootstrap ci95_low > 0`.
6. **PASS** — 115/400 = 28.750%; required `< 0.50`.

#### qwen25_3b_gsm8k

1. **PASS** — 98.033%; required `>= 0.70`.
2. **FAIL** — 78.917%; required `0.25 <= value <= 0.60`.
3. **FAIL** — 19.117%; required `>= 0.25`.
4. **PASS** — 0.000%; required `< 0.05`.
5. **FAIL** — delta=+1.417 pp, 95% CI [-1.083, +3.917] pp; required `paired problem-bootstrap ci95_low > 0`.
6. **FAIL** — 241/400 = 60.250%; required `< 0.50`.

#### qwen25_1p5b_math_full

1. **PASS** — 85.787%; required `>= 0.70`.
2. **PASS** — 45.042%; required `0.25 <= value <= 0.60`.
3. **PASS** — 40.745%; required `>= 0.25`.
4. **PASS** — 0.000%; required `< 0.05`.
5. **FAIL** — delta=+2.083 pp, 95% CI [-0.000, +4.167] pp; required `paired problem-bootstrap ci95_low > 0`.
6. **PASS** — 77/400 = 19.250%; required `< 0.50`.

#### qwen25_3b_math_full

1. **PASS** — 85.787%; required `>= 0.70`.
2. **FAIL** — 61.458%; required `0.25 <= value <= 0.60`.
3. **FAIL** — 24.328%; required `>= 0.25`.
4. **PASS** — 0.000%; required `< 0.05`.
5. **FAIL** — delta=-1.083 pp, 95% CI [-3.126, +1.042] pp; required `paired problem-bootstrap ci95_low > 0`.
6. **PASS** — 163/400 = 40.750%; required `< 0.50`.

## Decision

No cell satisfies all six criteria. Stop: Phase A remains paused. This is a
failure of this correctness-filtered distillation setting to establish a
qualified transfer regime, not evidence against the pause hypothesis.
