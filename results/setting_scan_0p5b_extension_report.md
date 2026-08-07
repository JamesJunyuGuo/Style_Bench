# Addendum B.3: Qwen2.5-0.5B setting extension

Phase A and all pause arms remained stopped. These cells measure the lower-capacity
extension and do not override the predeclared 1.5B/MATH then 1.5B/GSM8K priority.

## Frozen protocol

- Three training/evaluation seeds: 20260802, 20260803, 20260804.
- Five samples/problem/seed; GSM8K frozen 400 and complete MATH-500.
- Standard full FT: LR 2e-6, 114 steps, global batch 64, constant scheduler,
  zero warmup, max_length 2048, truncation=error.
- Shared evaluation max_new_tokens: 2048.
- C2 is reported as advisory; C1/C3/C4/C5/C6 bind eligibility.

## Measurements

| Cell | Base | Standard | Delta [95% CI] | Base unparseable | Base all-sample ceiling | Max tokens base/std | Truncation base/std | Eligible |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| qwen25_0p5b_gsm8k | 43.47% | 44.42% | +0.95 [-0.90, +2.77] pp | 0.00% | 9.50% | 2048/2048 | 0.52%/0.52% | NO |
| qwen25_0p5b_math500 | 28.96% | 30.41% | +1.45 [+0.27, +2.69] pp | 0.00% | 5.20% | 2048/2048 | 2.60%/3.20% | YES |

## Criterion-by-criterion values

### qwen25_0p5b_gsm8k

1. **PASS** (binding) — 98.033%; required `>= 0.70`.
2. **PASS** (advisory) — 43.467%; required `0.25 <= value <= 0.60`.
3. **PASS** (binding) — 54.567%; required `>= 0.25`.
4. **PASS** (binding) — 0.000%; required `< 0.05`.
5. **FAIL** (binding) — delta=+0.950 pp, CI [-0.900, +2.767] pp; required `paired problem-bootstrap ci95_low > 0`.
6. **PASS** (binding) — 38/400=9.500%; required `< 0.50`.

### qwen25_0p5b_math500

1. **PASS** (binding) — 85.787%; required `>= 0.70`.
2. **PASS** (advisory) — 28.960%; required `0.25 <= value <= 0.60`.
3. **PASS** (binding) — 56.827%; required `>= 0.25`.
4. **PASS** (binding) — 0.000%; required `< 0.05`.
5. **PASS** (binding) — delta=+1.453 pp, CI [+0.267, +2.693] pp; required `paired problem-bootstrap ci95_low > 0`.
6. **PASS** (binding) — 26/500=5.200%; required `< 0.50`.

## Truncation verdict

**FAIL**: every pooled arm must be strictly below 2%.
