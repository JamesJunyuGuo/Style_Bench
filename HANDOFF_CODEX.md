# Handoff to codex — SPEC 01

## What this project is

We are building a new paper on **reasoning-capability transfer in distillation**. The
question: when a small student is distilled on a large teacher's chain-of-thought, it
often learns surface form rather than reasoning ability. The 2026 literature responds by
*reweighting supervision* at existing token positions. We argue that where the student
lacks the computational depth to do a step in one forward pass, reweighting cannot help —
only **adding token positions** (`<pause>` tokens) can, because token positions *are* the
serial-compute budget.

Your job is Stage 1–3 of the pilot. **The full, authoritative design is in
`SPEC_01.md`. Read it completely before writing any code.** This document only gets you
oriented and states the boundaries.

## Read in this order

1. **`SPEC_01.md`** — the spec. Authoritative. If this handoff and the spec disagree,
   the spec wins.
2. `PROPOSAL.md` — why the paper exists, what claim each experiment supports.
3. `LITREVIEW.md` — optional, but read §"精读结果" if you want to know why specific
   controls are mandatory.

## Onboarding the local verl codebase

verl is checked out at `<repo>/verl`. We use its SFT trainer. These are the files that
matter, already located and verified — do not rediscover them:

| File | Why |
|---|---|
| `verl/verl/trainer/sft_trainer.py` | entry point; `SFTTrainer`, `run_sft`, `create_sft_dataset` |
| `verl/verl/trainer/sft_trainer.py` (`create_sft_dataset`, ~line 467) | **the custom dataset hook** — `data.custom_cls.path` / `.name`, loaded via `load_extern_object`. This is how we inject weighted loss masks without touching verl. |
| `verl/verl/workers/utils/losses.py` (`sft_loss`) | the loss. Uses `masked_sum(log_prob, loss_mask) / batch_num_tokens`. |
| `verl/verl/utils/torch_functional.py` (`masked_sum`, ~line 266) | **multiplicative**: `(values * mask).sum()`. Docstring says mask may be "Boolean or numeric". This is why a float `loss_mask` already *is* a per-token weight vector. |
| `verl/verl/workers/engine/fsdp/transformer_impl.py` (~line 677) | `batch_num_tokens = data["loss_mask"].sum()` — the **sum of weights**, not a token count. So the loss is a weighted mean and reweighting self-normalizes. |
| `verl/verl/utils/dataset/multiturn_sft_dataset.py` | the default dataset; model your custom class on it. Note `loss_mask = torch.ones_like(attention_mask)` is **integer** — yours must be float32. |
| `verl/examples/sft/` | working example configs to base yours on |

**Read `sft_loss` and `masked_sum` yourself and confirm the above before relying on it.**
The whole weighting scheme depends on those two functions behaving as described.

## Hard boundaries

These are not negotiable. Violating any of them invalidates the experiment or the
environment.

1. **Do not patch anything under `verl/`.** Standing project rule. The `custom_cls` hook
   makes it unnecessary. Your custom dataset class goes in `<repo>/src/data/`.
2. **Do not modify, clone, or pip-install into the conda env.** It is
   `$CONDA_PATH"verl"` = `/anvil/projects/x-cis250190/software/envs/verl`, in *shared*
   project space. If a package is genuinely missing, stop and report — do not install.
   (`trl` is absent by design; use verl's SFT trainer.)
3. **Run the three sanity checks in SPEC §2.3 before any real training run, and report
   their output.** The three traps they catch (pad-mode binarization, integer dtype,
   pause-token gradient dilution) all fail *silently* — normal-looking losses, no errors,
   invalid results.
4. **Do not start Phase B without explicit approval.** Phase A is 0.5B only and has a
   stated gate: if no `pause_*` arm beats `standard` at any `k`, stop and report. A null
   result there is a legitimate outcome, not a failure to fix.
5. **Do not drop the control arms** (`base`, `pause_uniform`, `pause_random`) or average
   across the four evaluation roles. Each exists to rule out a specific alternative
   explanation; SPEC §3.1 and §2.1 say which.
6. **Never print or copy the value of `OPENROUTER_API_KEY`** into scripts, logs, or
   reports. Reference it by name only.

## Slurm

**Use the `anvil-hpc` skill for all job scripts.** It has the account/partition
conventions, the verl+Ray/vLLM environment incantations for Anvil NVIDIA nodes, the
`RAY_TMPDIR` handling, and the validation steps. Do not hand-roll headers.

Resource shape per SPEC §4:

- **Stage 1 (teacher traces via OpenRouter)** — **CPU only**: `-A cis250190 -p shared`,
  16 CPUs, 1h walltime. No GPU. This is the main GPU-hour saving; do not spin up a GPU
  node to make API calls. Must be resumable via an on-disk response cache keyed by
  `problem_id`.
- **Stages 1b / 2 / 3 (signals, SFT, eval)** — GPU: `-A cis250190-ai -p ai` (H100) or
  `-A cis250190-gpu -p gpu` (4×A100).

Batch multiple arms per GPU job; queue wait will otherwise dominate wall-clock. Logs to
repo-local `logs/`. Every job resumable or cheap to re-run.

**Storage**: Anvil scratch deletes any file not *accessed* for 30 days — instantly, no
warning email. Tar completed checkpoints and move them to `/anvil/projects/x-cis250190/`.
Do not leave loose checkpoint shards on scratch; it also burns inodes (projects is at 65%
of its 1M file limit).

## Suggested order of work

1. Read the spec. Raise design questions **before** coding — do not resolve ambiguity by
   guessing.
2. Onboard verl per the table above; confirm `sft_loss` / `masked_sum` / `batch_num_tokens`
   behave as documented.
3. Write and run the three §2.3 sanity checks on a tiny job. **Report before proceeding.**
4. Stage 1: teacher trace generation (CPU job) + retention rate.
5. Stage 1b: the five placement signals, per student size.
6. Stage 2: Phase A arms on 0.5B, with the hyperparameter sweep.
7. Stage 3: pilot evaluation (400-problem GSM8K subset, 3 samples) + the negative control
   and regression guard.
8. Report against the SPEC §7 interpretation table. **Do not tune toward any particular
   outcome** — all listed outcomes are reportable.

## Reporting

Report what actually happened: failures, low retention rates, degenerate pause loops,
diverged arms, and every deviation from the spec with its reason. Do not silently drop
runs. An arm that fails to train is data.

Deliverables are enumerated in SPEC §6.
