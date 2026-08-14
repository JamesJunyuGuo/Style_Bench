# Phase A report template — Qwen2.5-1.5B / MATH

## Frozen facts and deviations

- At LR `1e-5`, diagnostically healthy `pause_uniform,B=64` scored 47.97% versus
  selected standard's 53.20%: **−5.23 pp**. Emission was 100%, final-checkpoint
  pause/non-pause NLL was approximately 0.0408/0.0375, and truncation was below 0.2%.
- This fact must remain visible after all LR and B selection. Do not replace it with only
  the selected checkpoint's result.
- List every failed, truncated, zero-emission, cap-activated, or otherwise deviating run.

## Family tuning budgets

Report every LR candidate, both seeds, dev accuracy, emission diagnostics where applicable,
optimizer steps, and the selected point for standard, pause, and reweight families.

## Online pause/non-pause training NLL

Include the stepwise curve from step 1 through 342 for each lower-LR pause run. State
whether pause NLL starts low or requires tens of steps to approach non-pause NLL. Do not
substitute final-checkpoint NLL for this curve.

## Dilution prediction

Report the empirical distribution of supervised response tokens `N`, the distribution of
`N/(N+64)`, the corpus-weighted dilution factor, the pre-registered predicted pause LR,
the empirical best nonzero-emission LR, and whether it equals the nearest tested candidate.

## One-pause placement design and causal reconnaissance

Report that the fixed-B sweep was withdrawn. Under Addendum H, every step receives at
most one pause and every placement arm selects the same
`m_i=max(1,ceil(0.25*n_i))` distinct steps. Keep B=64 only as a high-density historical
stress test.

Before targeted arm training, report paired test-time single-pause interventions at each
reasoning-step boundary: next-step/continuation NLL, final correctness, format validity,
and generation length relative to the identical-prefix no-pause control. Include the
per-step causal benefit map, signal correlations, top-quarter overlap, and captured-oracle
gain. If no reproducible positive positions exist under forced injection, record the stop
before training all targeted arms.

## Ordered Phase-A gates

First test selected standard versus base on frozen MATH-500. Only if that precondition
passes, test all pause arms against selected standard. Keep in-domain, transfer, negative
control, and regression-guard evaluations separate.
