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

## B sweep and falsification

Treat standard as B=0 and report `{0,16,32,64,128}` together. If performance monotonically
improves toward B=0 and the best positive point is B=16, record this as evidence against
the pause-compute hypothesis—not as a successful hyperparameter choice. Evidence for the
hypothesis requires an interior positive-B optimum and frozen-test confirmation.

## Ordered Phase-A gates

First test selected standard versus base on frozen MATH-500. Only if that precondition
passes, test all pause arms against selected standard. Keep in-domain, transfer, negative
control, and regression-guard evaluations separate.
