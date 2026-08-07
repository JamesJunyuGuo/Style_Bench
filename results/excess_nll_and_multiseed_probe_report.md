# Excess-NLL diagnostic and multi-seed pause probe

## Scope and stop

This follow-up resolves the two pre-Phase-A blockers requested on 2026-08-02:

1. diagnose the negative `excess_nll` mean and decide whether the relative
   stepwise signal remains usable;
2. repeat the five-weight `pause_uniform` emission probe over three training
   seeds and replace the single-seed `w_p_min` and fixed mass `C`.

No Phase A arm training, evaluation gate, or Phase B work was started.

## Priority 1: `excess_nll` sign

### Decision

Keep the existing `excess_nll` signal. The 14B checkpoint is
**Qwen2.5-14B-Instruct**, not base. The full input text, input IDs, token strings,
offset mappings, step spans, and causal prediction shift are identical between
the 3B and 14B scoring paths.

The negative mean is dominated by the last `Final answer` step:

| scope | steps | mean 3B NLL | mean 14B NLL | mean excess |
|---|---:|---:|---:|---:|
| all steps | 31,124 | 0.7055 | 0.9091 | -0.2037 |
| final step of each trace | 2,941 | 3.8360 | 5.6982 | -1.8622 |
| all non-final steps | 28,183 | 0.3788 | 0.4094 | -0.0306 |

The relative pattern is coherent:

- global 3B-versus-14B Pearson `0.9726`, Spearman `0.9563`;
- within-trace Spearman mean `0.9237`, median `0.9451`, p10 `0.8214`;
- top-quarter hardest-step overlap mean `0.8882`, median `1.0`, p10 `0.6667`.

Five manual checks included a typical trace, the minimum-correlation trace, a
median trace, the most-negative mean-excess trace, and the most-positive one.
Raw 14B NLL commonly ranked the exact final-answer line or opening restatement
as hardest. Those are not usually the hardest arithmetic steps, but they are
precisely the surface/exact-token unpredictability that the reference term is
intended to remove. Positive excess moved the ranking toward operations such as
`15*2`, `50+45`, dozen conversion/addition, revenue computation, repeated
doubling, and `30/6` followed by the “how many wait” decision.

The worst observed within-trace correlation was `0.4286` on a six-step problem,
but its top-quarter overlap was still `1.0`; the disagreement was between dozen
conversion and addition, both semantically substantive steps. The most-negative
trace had correlation `1.0`, showing that its sign was an answer-token offset,
not a scrambled ordering.

The complete rendered input printed for both models, empty unified text/token
diffs, all five step tables, and human judgments are in
`results/excess_nll_sign_diagnostic.md`. The reproducible audit is
`src/audit_excess_nll.py`.

### Paper caveat

Do not interpret `excess_nll=0` as an absolute difficulty boundary. Use only
the specified within-trace ranking. Report that the absolute distribution is
shifted negative because the 14B Instruct reference assigns higher NLL to exact
final-answer/format tokens. A constant calibration shift would not change the
ranking; here the shift is larger on final steps, but the observed relative
patterns and manual selections remain coherent.

## Priority 2: three-seed `w_p` probe

### Design

- Fixed train/eval split: 256 training and 64 disjoint evaluation examples,
  split seed `20260802`.
- Training seeds: `20260802`, `20260803`, `20260804`.
- Five weights: `0.01`, `0.05`, `0.2`, `0.5`, `1.0`.
- Same mean-initialized Qwen2.5-3B-Instruct base, `k=8`, 100 optimizer steps,
  and greedy 64-question evaluation for every seed/weight.
- Per-seed reliability: sample emission rate at least 95%, pause/k in
  `[0.75,1.25]`, and zero consecutive-32 cap activations.
- Robust selection: smallest weight that passes independently for all three
  seeds. Accuracy is excluded.
- AI-portal array job `19615107`: all 15 tasks `COMPLETED`, exit `0:0`; maximum
  array concurrency 8, actual peak allocation 7 H100s. Task runtimes were
  3:27–8:07 after tightening the measured walltime to 15 minutes.
- CPU validation/compaction job `19615240`: `COMPLETED`, exit `0:0`.

### Aggregate results

The “range” columns below report `[minimum, maximum]` across the three training
seeds.

| `w_p` | emission mean | emission range | pauses/step mean | pauses/step range | pause/k mean | pause/k range | cap total | all seeds reliable |
|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 0.01 | 0.97396 | [0.93750, 1.00000] | 6.7709 | [6.4141, 6.9765] | 0.8464 | [0.8018, 0.8721] | 0 | no |
| 0.05 | 1.00000 | [1.00000, 1.00000] | 7.8482 | [7.7496, 7.9258] | 0.9810 | [0.9687, 0.9907] | 0 | **yes** |
| 0.20 | 1.00000 | [1.00000, 1.00000] | 6.6876 | [4.0978, 8.0579] | 0.8360 | [0.5122, 1.0072] | 0 | no |
| 0.50 | 1.00000 | [1.00000, 1.00000] | 7.8621 | [7.6030, 8.0000] | 0.9828 | [0.9504, 1.0000] | 0 | yes |
| 1.00 | 1.00000 | [1.00000, 1.00000] | 8.1406 | [8.0000, 8.3737] | 1.0176 | [1.0000, 1.0467] | 0 | yes |

The robust minimum is therefore

`w_p_min = 0.05`.

`w_p=0.01` is not robust: emission was `98.4375%`, `93.75%`, and `100%`.
The middle seed failed the 95% threshold even though its pause/k remained
`0.8018`.

That failed middle-seed run also contains the only three unparseable generations
in the complete probe: `gsm8k_train_00189`, `gsm8k_train_06057`, and
`gsm8k_train_01872` each emitted only `<|im_end|>` (one token, zero pauses,
zero content steps). The run therefore has 61 parsed and 3 unparsed samples;
one additional parsed sample emitted no pause. All other 957 generations have
at least one parsed content step. Sample emission rates include every sample;
pause/step ratios use parsed samples because an empty response has no step
denominator.

The earlier `w_p=0.2` anomaly is seed-sensitive rather than a stable weight
effect. All three seeds emitted at 100%, but pause/k was
`0.5122 / 0.9884 / 1.0072`. Thus the one low-count run is real, but it does not
replicate; the weight shows unstable count fidelity across training seeds.

### Per-seed values

| `w_p` | training seed | emission rate | pauses/step | pause/k | reliable |
|---:|---:|---:|---:|---:|:---:|
| 0.01 | 20260802 | 0.984375 | 6.9222 | 0.8653 | yes |
| 0.01 | 20260803 | 0.937500 | 6.4141 | 0.8018 | no |
| 0.01 | 20260804 | 1.000000 | 6.9765 | 0.8721 | yes |
| 0.05 | 20260802 | 1.000000 | 7.8691 | 0.9836 | yes |
| 0.05 | 20260803 | 1.000000 | 7.9258 | 0.9907 | yes |
| 0.05 | 20260804 | 1.000000 | 7.7496 | 0.9687 | yes |
| 0.20 | 20260802 | 1.000000 | 4.0978 | 0.5122 | no |
| 0.20 | 20260803 | 1.000000 | 7.9071 | 0.9884 | yes |
| 0.20 | 20260804 | 1.000000 | 8.0579 | 1.0072 | yes |
| 0.50 | 20260802 | 1.000000 | 7.6030 | 0.9504 | yes |
| 0.50 | 20260803 | 1.000000 | 7.9834 | 0.9979 | yes |
| 0.50 | 20260804 | 1.000000 | 8.0000 | 1.0000 | yes |
| 1.00 | 20260802 | 1.000000 | 8.0482 | 1.0060 | yes |
| 1.00 | 20260803 | 1.000000 | 8.3737 | 1.0467 | yes |
| 1.00 | 20260804 | 1.000000 | 8.0000 | 1.0000 | yes |

### SPEC section 3.4 precursor

The original selected single-seed run emitted only 86.5% of the trained count
(`6.92/8`). This is now a permanent tracked metric named
`mean_to_training_k_ratio`.

At the new robust selected weight, the student emits a mean of `7.8482` pause
tokens per generated step, or `98.10%` of training `k`; its seed range is
`96.87%–99.07%`. This is much closer to the trained count, but still not assumed
to be exact. It should remain in every later pause-arm report alongside total
pause tokens, non-pause tokens, cap activations, and placement correlation.

## Updated fixed mass and sanity check 3

The full retained set still has `max_steps=41`, so at `k_max=8`,
`P_max=328`. With the robust weight:

`C = w_p_min * P_max = 0.05 * 328 = 16.4`.

For the synthetic check with `N=64`, the analytic dilution is

`64 / (64 + 16.4) = 0.796019900498`.

| `k` | synthetic pause tokens | per-pause weight `C/P` | measured pause mass | measured dilution |
|---:|---:|---:|---:|---:|
| 2 | 8 | 2.0500 | 16.3999996 | 0.796019885390 |
| 4 | 16 | 1.0250 | 16.3999996 | 0.796019885390 |
| 8 | 32 | 0.5125 | 16.3999996 | 0.796019885390 |

Cross-k relative spread is exactly zero. Relative error against the analytic
value is `1.90e-8` at every k. All three sanity checks pass, including runtime
assertions for `pad_mode == no_padding` and `loss_mask.dtype == torch.float32`.
Machine output is `results/sanity_checks_c_from_multiseed_probe.json`.

## Low-inode artifacts

- All 960 complete generations are in one file:
  `results/pause_probe_multiseed/all_generations.jsonl`.
- All per-seed summaries and selection provenance are embedded in:
  `results/pause_probe_multiseed/summary.json`.
- The 30 temporary per-run generation/summary files and their empty result
  directories were deleted only after exact 960-row validation. The result
  directory now contains two files.

Training checkpoints remain available under `checkpoints/pause_probe/` for the
first seed and `checkpoints/pause_probe_multiseed/` for the two new seeds; they
were not deleted.

Execution stops here. Phase A has not started.
