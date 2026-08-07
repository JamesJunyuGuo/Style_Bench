# Addendum B.2: powered 1.5B/MATH qualification

Phase A and all pause arms remained stopped. This run changes statistical power,
not the C5 threshold.

## Frozen protocol

- Dataset: complete HuggingFaceH4/MATH-500 test split, 500 unique problems.
- Seeds: 20260802, 20260803, 20260804; five samples/problem/seed.
- Standard: full FT, LR 2e-6, 114 optimizer steps, constant scheduler, zero
  warmup, global batch 64, max_length 2048, truncation=error.
- Shared evaluation max_new_tokens: 2048.
- Inference: temperature 0.7; paired 10,000-replicate problem bootstrap with
  bootstrap seed 20260802.
- Eligibility binds on C1/C3/C4/C5/C6. C2 remains displayed but advisory.
  This correction was triggered by the borderline 1.5B/GSM8K C2 failure because
  C2 overlaps C6, while C6 directly measures ceiling and C4 measures engagement.

## Truncation gate

Overall: **PASS**. Every pooled
arm must be strictly below 2%.

| Arm | Seed rates | Pooled | Maximum generated tokens |
|---|---:|---:|---:|
| base | 20260802: 0.16%, 20260803: 0.32%, 20260804: 0.32% | 0.27% (20/7500) | 2048 |
| standard | 20260802: 0.48%, 20260803: 0.28%, 20260804: 0.44% | 0.40% (30/7500) | 2048 |

## Powered result

- Base accuracy: **43.57%**.
- Standard accuracy: **48.89%**.
- Standard - base: **+5.32 pp**, 95% CI **[+3.99, +6.72] pp**.
- Old CI width: 4.17 pp; new CI width: 2.73 pp.
- C5: **PASS**; criterion unchanged.

## All six criteria

| Criterion | Actual | Rule | Role | Result |
|---|---:|---|---|---|
| C1 | 85.79% | `>= 0.70` | binding | PASS |
| C2 | 43.57% | `0.25 <= value <= 0.60` | advisory | PASS |
| C3 | 42.21% | `>= 0.25` | binding | PASS |
| C4 | 0.00% | `< 0.05` | binding | PASS |
| C5 | delta +5.32 pp, CI [+3.99, +6.72] pp | `paired problem-bootstrap ci95_low > 0` | binding | PASS |
| C6 | 56/500 (11.20%) | `< 0.50` | binding | PASS |

## Predeclared priority decision

**select_1p5b_math**. The 0.5B extension has not yet been
used to alter this priority. Phase A remains paused.
