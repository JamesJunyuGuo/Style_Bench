# Shared evaluation-length truncation gate

- Shared `max_new_tokens`: **2048**
- Gate: every pooled cell/arm truncation rate is strictly below 2%.
- Overall gate: **PASS**

| Cell | Arm | Seed rates | Pooled rate | Gate |
|---|---|---:|---:|---|
| qwen25_1p5b_gsm8k | base | 20260802: 0.00%, 20260803: 0.00% | 0.00% (0/2400) | PASS |
| qwen25_1p5b_gsm8k | standard | 20260802: 0.00%, 20260803: 0.00% | 0.00% (0/2400) | PASS |
| qwen25_3b_gsm8k | base | 20260802: 0.00%, 20260803: 0.00% | 0.00% (0/2400) | PASS |
| qwen25_3b_gsm8k | standard | 20260802: 0.00%, 20260803: 0.00% | 0.00% (0/2400) | PASS |
| qwen25_1p5b_math_full | base | 20260802: 0.25%, 20260803: 0.00% | 0.12% (3/2400) | PASS |
| qwen25_1p5b_math_full | standard | 20260802: 0.42%, 20260803: 0.33% | 0.38% (9/2400) | PASS |
| qwen25_3b_math_full | base | 20260802: 0.58%, 20260803: 0.33% | 0.46% (11/2400) | PASS |
| qwen25_3b_math_full | standard | 20260802: 0.33%, 20260803: 0.42% | 0.38% (9/2400) | PASS |

Phase A pause arms remained stopped. Later Addendum-B stages are blocked unless
the overall gate passes.
