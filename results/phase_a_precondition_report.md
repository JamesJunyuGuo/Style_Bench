# Phase A gate 1 report: distillation precondition failed

## Decision

The preregistered Phase A precondition did **not** pass. `standard` did not
significantly outperform `base`; it performed significantly worse on the frozen pilot
subset. Phase A stops here. No shared-k sweep, lambda sweep, pause arm, MMLU evaluation,
IFEval evaluation, or main pause-vs-standard gate was launched.

This is a failed experimental precondition, **not evidence for or against the pause
hypothesis**.

## Frozen protocol

- Student/base checkpoint: Qwen2.5-3B-Instruct with exactly one mean-initialized
  `<pause>` token.
- Retained Stage 1 data: 2,941 trajectories.
- Fixed split seed: `20260802`; 2,441 train / 500 held-out dev.
- Frozen GSM8K pilot subset: 400 test problems, seed `20260802`.
- Two run seeds: `20260802`, `20260803`.
- Three samples per problem, temperature 0.7, 1,024 maximum new tokens.
- Consecutive-pause cap: 32; `<pause>` stripped before answer extraction.
- `base`: the same untrained checkpoint evaluated under both run seeds.
- `standard`: two independently trained checkpoints, 114 optimizer steps each
  (2,441 rows, global batch 64, 3 epochs), LR `2e-5`, constant schedule.
- Shared training constraints: `max_length=2048`, `truncation=error`,
  `pad_mode=no_padding`, float32 `loss_mask`.
- Significance criterion: paired problem-cluster bootstrap over the 400 problems,
  10,000 replicates, seed `20260802`; pass only if the 95% CI lower bound for
  `standard - base` is strictly above zero.

The seven prepared core train parquets were validated before submission. Every file has
2,441 rows, the largest observed sequence is 1,177 tokens, pause insertion counts and
reweight-vector lengths match, and real `WeightedSFTDataset` reads confirmed
`no_padding` and `torch.float32` masks. The validation artifact is
`results/phase_a_data_validation.json`.

## Per-seed results

| Arm | Run/training seed | Correct | Wrong | Unparseable | Truncated | Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| base | 20260802 | 940 | 260 | 0 | 0 | 78.3333% |
| base | 20260803 | 954 | 245 | 0 | 1 | 79.5000% |
| standard | 20260802 | 863 | 334 | 0 | 3 | 71.9167% |
| standard | 20260803 | 859 | 339 | 0 | 2 | 71.5833% |

Each row contains 400 × 3 = 1,200 complete sample records. Across all four rows there
were 4,800 records, zero unparseable outputs, six truncated outputs, zero emitted pause
tokens, and zero pause-cap activations.

## Formal gate result

| Quantity | Result |
|---|---:|
| pooled base accuracy | 78.9167% |
| pooled standard accuracy | 71.7500% |
| paired difference, standard − base | **−7.1667 pp** |
| paired bootstrap 95% CI | **[−10.1667, −3.9583] pp** |
| precondition passed | **no** |

The entire interval is below zero. The gate therefore fails without ambiguity under the
specified criterion. The CPU gate job intentionally returned exit code 2 after writing
the result, so Slurm marks it `FAILED`; this encodes a failed statistical gate rather
than a pipeline or infrastructure failure.

## Execution and artifacts

- AI-portal array: `19627389`; all four tasks completed successfully.
- CPU bootstrap gate: `19627394`; result written successfully, then exited 2 because the
  precondition was false.
- Machine-readable gate: `results/phase_a/precondition_gate.json`.
- Per-run summaries and complete generations:
  `results/phase_a/precondition/{base,standard}/seed_*/`.
- Standard checkpoints:
  `checkpoints/phase_a/standard/seed_*/global_step_114/huggingface/`.
- Frozen data manifest: `data/phase_a/manifest.json`.

The prepared `slurm/phase_a_dev_sweeps.slurm` script was syntax-checked but **not
submitted**. No jobs exist for `pause_uniform`, `reweight_nll`, `pause_random`,
`pause_nll`, `pause_nll_lrcomp`, `pause_excess`, or `pause_depth`.
