# Phase-A 1.5B/MATH reference at 4096

This is a base-versus-standard reference only. No pause arm was trained.

## Frozen protocol

- Student: Qwen2.5-1.5B-Instruct with one mean-initialized `<pause>` token.
- Train data: all 6434 retained full-difficulty MATH teacher traces.
- Standard: full FT, LR 2e-6, 114 optimizer steps, global batch 64,
  constant scheduler, zero warmup, max_length 4096, truncation=error.
- Evaluation: all 500 MATH-500 problems, seeds 20260802/20260803/20260804,
  five samples/problem/seed, temperature 0.7, max_new_tokens 4096.

## Result

- Base accuracy: **43.85%**.
- Standard accuracy: **48.97%**.
- Standard - base: **+5.12 pp**, 95% CI **[+3.83, +6.51] pp**.
- Shared-limit truncation gate: **PASS**.

| Arm | Pooled truncation | Maximum generated tokens |
|---|---:|---:|
| base | 0.12% (9/7500) | 4096 |
| standard | 0.17% (13/7500) | 4096 |
