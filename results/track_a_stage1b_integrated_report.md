# Track A and Stage 1b integrated report

> **Superseded Track A parameters:** this report preserves the original
> single-seed probe. The three-seed follow-up found `w_p_min=0.05` and `C=16.4`,
> replacing the `0.01` / `3.28` values below. Use
> `results/excess_nll_and_multiseed_probe_report.md` as the authoritative
> pre-Phase-A result.

## Scope and stop condition

This report consolidates the completed Stage 1 data audit, the short
`pause_uniform` emission probe (Track A), the revised sanity check 3, and the
3B Stage 1b signal computation (Track B). No full Phase A arm training,
evaluation gate, or Phase B ladder was started.

All GPU jobs in this report ran on the Anvil AI portal using account
`cis250190-ai`, partition `ai`, and H100 GPUs. The shared all-arm configuration
remains `max_length: 2048`, `truncation: error`, and `pad_mode: no_padding`.

## Stage 1 inputs and step splitting

The 100-problem GSM8K smoke retained 98/100 traces (98%). Before fragment
merging, its newline-step distribution was min/p50/p90/p95/p99/max
`4/10/16.3/19.45/26.3/36`; after merging it was
`4/10/16/17.3/22/22`. The former 36-step trace
`gsm8k_train_04927` became 22 steps because 14 formatting-fragment lines were
merged. No retained smoke trace was unbreakable. Three complete teacher
trajectories and their literal merged step lists are preserved in
`results/stage1_smoke_100_report.md`.

The authorized 3000-example subset used seed `20260801` and retained
2941/3000 traces (98.0333%). After the corrected state-machine handling of
display-math openers, the full retained set has zero overlapping character or
token spans. Its merged step count is min/p50/p90/p95/p99/max
`3/9/17/20/27/41`. The maximum full-chat length is 849 tokens for standard SFT
and 1177 tokens for `pause_uniform`, `k=8`, both measured with the
Qwen2.5-3B-Instruct tokenizer. Thus the observed worst case remains below the
shared limit of 2048 while `truncation: error` stays enabled.

## Track A: short `pause_uniform` emission probe

### Design

- Base: Qwen2.5-3B-Instruct with exactly one `<pause>` token; both new input and
  output embeddings were initialized to the exact mean of the original
  embedding matrices.
- Data: 256 retained Stage 1 examples for training and 64 disjoint examples for
  greedy generation, seed `20260802`.
- Training: `k=8`, 100 optimizer steps for each weight, identical initialized
  base and optimizer settings.
- Weights: `0.01, 0.05, 0.2, 0.5, 1.0`.
- Reliability rule fixed before reading results: sample emission rate at least
  0.95, aggregate mean pauses per generated step divided by training `k` in
  `[0.75, 1.25]`, and zero consecutive-32 cap activations. Accuracy was not
  computed and played no role.
- Jobs: mean-initialized base `19611402`; five-weight array `19611555_0` through
  `19611555_4`. Every job completed with exit code `0:0` on the AI portal.

### Emission results

| `w_p` | samples emitting `<pause>` | emission rate | mean pauses / generated step | mean / `k` | pause-count range | generated-step range | cap activations | reliable |
|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 0.01 | 63/64 | 0.984375 | 6.922156 | 0.865269 | 0–208 | 5–37 | 0 | yes |
| 0.05 | 64/64 | 1.000000 | 7.869067 | 0.983633 | 32–208 | 4–26 | 0 | yes |
| 0.20 | 64/64 | 1.000000 | 4.097812 | 0.512227 | 8–152 | 4–27 | 0 | **no** |
| 0.50 | 64/64 | 1.000000 | 7.603008 | 0.950376 | 32–168 | 4–40 | 0 | yes |
| 1.00 | 64/64 | 1.000000 | 8.048193 | 1.006024 | 40–216 | 5–27 | 0 | yes |

The smallest reliable weight is therefore

`w_p_min = 0.01`.

The non-monotonic failure at `w_p=0.2` is retained rather than smoothed away:
although every sample emitted the token, the mean was only 4.10 pauses per
generated step. One `w_p=0.5` sample reached the generation limit of 1024
tokens (`gsm8k_train_06292`); it did not activate the consecutive-pause cap.
No weight produced any consecutive-32 cap activation.

All 320 full generations are consolidated in the single file
`results/pause_probe/all_generations.jsonl`. Each row contains the question,
gold answer, raw model text, text with pause tokens removed, the literal merged
step list, pause count, step count, and cap flag.

### Two complete generation examples at the selected weight

`gsm8k_train_03913` emitted exactly eight pause tokens before each of 14
generated steps (112 total):

```text
<pause><pause><pause><pause><pause><pause><pause><pause>First, we need to determine the current monthly bill for Marites's internet service.
<pause><pause><pause><pause><pause><pause><pause><pause>The current internet speed is 10 Mbps and the monthly bill is $20.

<pause><pause><pause><pause><pause><pause><pause><pause>Next, we calculate the price of the 30 Mbps service.
<pause><pause><pause><pause><pause><pause><pause><pause>The price of the 30 Mbps service is twice the amount of her current monthly bill.
<pause><pause><pause><pause><pause><pause><pause><pause>So, the price of the 30 Mbps service is 2 * $20 = $40.

<pause><pause><pause><pause><pause><pause><pause><pause>Then, we calculate the price of the 20 Mbps service.
<pause><pause><pause><pause><pause><pause><pause><pause>The price of the 20 Mbps service is $10 more than her current monthly bill.
<pause><pause><pause><pause><pause><pause><pause><pause>So, the price of the 20 Mbps service is $20 + $10 = $30.

<pause><pause><pause><pause><pause><pause><pause><pause>Now, we find out how much Marites will save per month by choosing the 20 Mbps service over the 30 Mbps service.
<pause><pause><pause><pause><pause><pause><pause><pause>The savings per month is the difference in price between the 30 Mbps and 20 Mbps services.
<pause><pause><pause><pause><pause><pause><pause><pause>So, the savings per month is $40 - $30 = $10.

<pause><pause><pause><pause><pause><pause><pause><pause>To find out how much Marites will save per year, we multiply the monthly savings by 12.
<pause><pause><pause><pause><pause><pause><pause><pause>So, the annual savings is $10 * 12 = $120.

<pause><pause><pause><pause><pause><pause><pause><pause>Final answer: 120.<|im_end|>
```

`gsm8k_train_05714` was the only selected-weight sample with no emitted pause
token; it still split cleanly into nine generated steps:

```text
First, we need to determine the total number of minutes in an 8-hour day.
There are 60 minutes in one hour.
So, for 8 hours, the total number of minutes is 8 * 60 = 480 minutes.
The Sandwich Shop serves a sandwich every 5 minutes.
Therefore, the number of sandwiches served in 480 minutes is 480 / 5 = 96 sandwiches.
Each sandwich requires 4 strips of jalapeno pepper.
Thus, the total number of jalapeno strips needed is 96 * 4 = 384 strips.
Since each jalapeno pepper makes 8 slices, the number of jalapeno peppers needed is 384 / 8 = 48 peppers.
Final answer: 48.<|im_end|>
```

## Fixed mass `C` and revised sanity check 3

The retained full set has at most 41 merged steps. At the largest planned
insertion count `k=8`, this gives `P_max = 41 * 8 = 328`. Following the requested
rule,

`C = w_p_min * P_max = 0.01 * 328 = 3.28`.

The synthetic check uses `N=64` real supervised tokens and sets every pause
weight to `C/P`. The analytic dilution is

`N/(N+C) = 64/(64+3.28) = 0.951248513674`.

| `k` | pause tokens `P` | per-pause weight `C/P` | measured pause mass | measured dilution |
|---:|---:|---:|---:|---:|
| 2 | 8 | 0.4100 | 3.2800002 | 0.951248530933 |
| 4 | 16 | 0.2050 | 3.2800002 | 0.951248530933 |
| 8 | 32 | 0.1025 | 3.2800002 | 0.951248530933 |

The cross-`k` relative spread is exactly 0, below the 1% requirement. The
relative error against the analytic value is `1.814e-8` for every `k`. Sanity
checks 1 and 2 also pass; the runtime assertions recorded
`pad_mode == no_padding` and `loss_mask.dtype == torch.float32`. Full machine
output is in `results/sanity_checks_c_from_probe.json`.

## Track B: Stage 1b signals on 3B

### Definition and execution

- Student: local mean-initialized Qwen2.5-3B-Instruct base used above.
- Reference: local Qwen2.5-14B-Instruct, frozen and teacher-forced.
- Per-step `nll`: mean causal token NLL under the 3B student.
- Per-step `depth_sat`: mean normalized earliest layer after which the 3B
  model's token top-1 prediction remains equal to the final-layer prediction.
- Per-step `excess_nll`: `3B NLL - 14B NLL`, both from local teacher-forced
  forward passes over the same trace and token-aligned step span.
- Selection: `max(1, ceil(0.25 * n_steps))`, ranked separately for NLL,
  excess-NLL, and depth saturation. The one actual three-step trace selected
  exactly one step for every signal; no trace selected zero.
- GPU array: job `19611657`, 16 shards with maximum concurrency 8 on
  `cis250190-ai` / `ai`. All array tasks completed with exit code `0:0`.
- Validating consolidation: job `19611658`, completed with exit code `0:0`.

The final artifact contains 2941/2941 successful rows, zero failures, 2941
unique problem IDs, and 31,124 step records. There are zero overlapping source
span tokens for both models. Sequence lengths agree exactly between the two
tokenizers on all rows and have an actual maximum of 849, below 2048.

| step-level signal | min | mean | p50 | p90 | p95 | p99 | max |
|---|---:|---:|---:|---:|---:|---:|---:|
| 3B NLL | 0.00000008 | 0.705456 | 0.287769 | 2.086557 | 3.745467 | 5.301191 | 7.887177 |
| 14B reference NLL | 0.00000000 | 0.909141 | 0.284391 | 2.576640 | 5.512092 | 8.099698 | 13.894580 |
| excess NLL | -6.960644 | -0.203686 | -0.001401 | 0.123170 | 0.198281 | 0.407496 | 2.436869 |
| depth saturation | 0.717593 | 0.894951 | 0.898148 | 0.922222 | 0.929012 | 0.941919 | 1.000000 |

The negative mean excess-NLL is the literal result: on these retained 72B
teacher trajectories, the local 14B reference has higher mean NLL than the 3B
student. Token alignment is identical for every step, all signal values are
finite, and the maximum numerical error in the recorded identity
`excess = nll_3b - nll_14b` is `1.67e-16`. This is a signal-distribution fact,
not an accuracy comparison or a conclusion about the pause hypothesis.

The final consolidated files are:

- `data/stage1b_signals_qwen25_3b/signals_qwen25_3b.jsonl` — all 2941 signal rows.
- `data/stage1b_signals_qwen25_3b/summary.json` — model revisions, selection
  rule, success counts, and overlap audit.

After validation, 48 temporary per-model checkpoints and shard outputs were
removed. The Stage 1b directory now contains only these two files.

## Verification

- Weighted-dataset, step-merge, pause-probe, model-initialization, and Stage 1b
  tests: 24 passed.
- Ruff checks over the touched Python files: passed.
- Slurm scripts: `bash -n` passed.
- Nested `verl/` repository remains clean at commit `e3573545`; no upstream
  file was modified.

Execution stops here as requested. Full Phase A arm training, the
`standard > base` precondition gate, the pause-versus-standard gate, and the
0.5B/1.5B/3B/7B Phase B ladder have not been started.
