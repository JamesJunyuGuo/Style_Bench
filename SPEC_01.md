# SPEC 01 — Where Must Extra Computation Go? Placement Signals for Pause-Token Distillation

**For**: codex (execution, Slurm orchestration)
**From**: research design. Questions about intent go back to the designer, not resolved
by guessing.
**Status**: pilot + main run. Do NOT scale to the main run until the pilot gate passes.

---

## 1. Scientific question

When a small student is distilled on a large teacher's chain-of-thought, it often learns
surface form rather than reasoning capability. The 2026 literature responds almost
entirely by **modulating supervision strength** at existing token positions
(entropy-guided weighting, position weighting, token teachability, teacher exposure
control). All of these operate on a **fixed sequence**.

Established theory (Merrill & Sabharwal arXiv:2310.07923; Li et al. arXiv:2402.12875)
says the number of token positions *is* the model's serial computation budget.
Reweighting a loss does not change that budget. Only inserting positions does.

Separately, the pause/filler-token literature (Goyal et al.; Pfau et al.) inserts extra
positions but **uniformly** — it never asks where the extra computation is actually needed.

> **The gap**: one literature locates hard positions but only reweights them; the other
> adds computation but does not locate anything. Nobody has asked what signal identifies
> *where extra computation must go*.

**Research question**: what signal identifies the positions at which a student lacks the
computational depth to perform a reasoning step, and does inserting compute there beat
both uniform insertion and reweighting?

**Everything is adjudicated by downstream evaluation.** Placement signals are hypotheses;
no signal is preferred on intrinsic grounds. §6 decides.

## 2. Non-goals

Do not implement, and do not "improve" the design by adding:

- Typed / multi-semantic special tokens (a later ablation; **one token type here**)
- On-policy or RL distillation
- Reasoning styles other than the teacher's native CoT
- Learned placement policies trained jointly (breaks the matched-position control)

Scope creep invalidates the matched-position control, which is the point of the design.

## 3. Environment

```bash
module load conda
conda activate "$CONDA_PATH""verl"     # /anvil/projects/x-cis250190/software/envs/verl
```

**Do not modify, clone, or pip-install into this environment.** It is shared project
space. If something is genuinely missing, stop and report.

Verified present: torch 2.6.0+cu124, transformers 4.51.1, vllm 0.8.5.post1, peft 0.17.1,
datasets 4.3.0, accelerate 1.11.0, openai 2.6.1. `trl` is absent by design — use the verl
SFT trainer (`verl/verl/trainer/sft_trainer.py`, examples in `verl/examples/sft/`).

Repo root: `/anvil/scratch/x-jguo7/agent_eval/stylebench`. verl checkout: `<repo>/verl`.

**Storage**: Anvil scratch deletes any file not *accessed* for 30 days, instantly, no
warning. Tar completed checkpoints and move them to `/anvil/projects/x-cis250190/`.
Do not leave loose checkpoint shards on scratch — it also burns inodes (projects is
already at 65% of its 1M file limit).

## 4. Models

**Teacher**: `qwen/qwen-2.5-72b-instruct` via **OpenRouter — no local GPU**.

The teacher's tokenizer is irrelevant: traces enter the pipeline as plain text, step
boundaries are character-level, and all tokenization, signal computation, and `<pause>`
insertion happen in the *student's* tokenizer space. Record the exact model string and
date — OpenRouter routes can change under a given name.

API key: `OPENROUTER_API_KEY`, already in `~/.bashrc`. **Reference by name only; never
print or copy its value into scripts, logs, or reports.**

**Students** — `Qwen/Qwen2.5-Instruct` at 0.5B / 1.5B / 3B / 7B. Single family so
**capacity is the only variable**. 0.5B, 3B, 7B are in
`/anvil/scratch/x-jguo7/hf_cache/hub`; 1.5B may need fetching.

**SUPERSEDED by Addendum C (§C.1):** the original plan said that Phase A would run on
3B rather than 0.5B. The controlling setting is now **Qwen2.5-1.5B-Instruct / MATH-500**.
Do not restore 3B by following this historical section in isolation.

### Why the pilot was originally 3B (superseded rationale)

Pause tokens buy **serial computation**: they let a model chain more of the primitive
operations it already has. They cannot conjure a primitive the model does not possess.
A 0.5B student may fail GSM8K steps because it cannot do two-digit multiplication *at
all*, which no number of extra forward passes repairs. At 0.5B, "our hypothesis is
wrong" and "the model is limited by something else entirely" are indistinguishable.

Worse, arXiv:2502.12143 reports that ≤3B models do not reliably benefit from long-CoT
distillation at all. If 0.5B sits below that threshold, `standard` itself is broken, and
every arm comparison is made against a broken baseline — a false negative that would kill
a viable hypothesis.

### Revised capacity ladder predicts a lower, left-shifted inverted U

The effect of pause insertion should still be **non-monotonic in student size**, but the
viable window has shifted downward. In the MATH setting scan, standard distillation changed
accuracy by `+5.32 pp` at 1.5B and `-1.08 pp` at 3B. These are standard-SFT transfer
measurements, not pause-arm effects, so they do not establish the pause curve; they do show
that the earlier 3B-centered prediction targeted the wrong capacity window.

| Size | Revised role / prediction | Reason |
|---|---|---|
| **0.5B** | **critical turning-point measurement** | determines whether the peak is below 1.5B or capability failure creates the rising left side |
| **1.5B** | **current peak candidate** | MATH standard transfer is strongly positive (`+5.32 pp`), leaving an interpretable baseline for pause comparisons |
| 3B | predicted post-peak / weak window | MATH standard transfer is negative (`-1.08 pp`), so pause comparisons here are not presently interpretable |
| 7B | predicted decaying tail | greater native depth should reduce the marginal value of inserted serial positions |

This is a specific, falsifiable *shape*, and it is a stronger claim than "smaller models
benefit more". It also rules out a major alternative explanation: if pause tokens merely
acted as generic regularization or as "more training tokens", the effect would be
**monotonic** in size. Non-monotonicity is evidence for the computational account
specifically.

0.5B is no longer merely a low-end anchor. It is the key measurement that locates the
turning point of the revised curve. Its 2048-token MATH result is indeterminate because of
truncation; after Phase A, Phase B **must repair and rerun 0.5B at the shared valid length**
rather than leaving the point unresolved.

### Where GPU is needed

| Stage | Resource |
|---|---|
| 1. Teacher trace generation | **CPU only** — `-A cis250190 -p shared`, 16 CPU, 1h |
| 1b. Placement signals | GPU, forward passes only (cheap) |
| 2. Weighted SFT | GPU |
| 3. Evaluation | GPU (local vLLM on our checkpoints) |

Stage 1 must be **resumable**: cache every raw API response to disk keyed by
`problem_id`. A walltime overrun must not cost regenerated traces or repeated API spend.

---

# STAGE 1 — Data assembly

## 1.1 Training data

**Reasoning traces only.** The intervention concerns computation during reasoning, so
the training mixture is reasoning data. (Evaluation is broader — see Stage 3. Training
mixture ≠ evaluation suite; do not conflate them.)

- **GSM8K train** — primary. Full 7,473, or a fixed 3,000 subset with recorded seed if
  pilot compute is tight.
- **MATH (level 1–3)** — optional second source to widen the difficulty range. Include
  only if Stage 1 completes comfortably within budget.

Hold out **500 problems from GSM8K train as dev** for hyperparameter selection. Never
tune on test.

## 1.2 Teacher inference

Generate one CoT trace per problem via OpenRouter, temperature 0.7. If a sample's final
answer is wrong, retry up to 4 times, then drop the problem.

**Keep only traces whose final answer is correct.** Report the retention rate — a low
rate is itself informative and must not be silently absorbed.

Traces must have explicit newline-delimited steps. Record per trace the character and
token offsets of every step boundary.

Artifact `data/traces_teacher.jsonl`:
`{problem_id, source, question, gold_answer, trace_text, step_char_spans, step_token_spans, final_answer, n_retries}`

## 1.3 Placement signals — the research variable

For each trace, compute **all** of the following per step, under **each student size**
separately (signals are student-specific). Store them together; the arms in Stage 2 read
from this one file, which is what makes the position sets comparable.

| Signal | Definition | What it assumes |
|---|---|---|
| `uniform` | every step | nothing — the Goyal et al. baseline |
| `random` | random step subset, matched count | nothing — placement-doesn't-matter control |
| `nll` | mean per-token NLL of the **base** student on the step, teacher-forced | difficulty ⇒ needs compute |
| `excess_nll` | student NLL − teacher NLL on the same step | difficulty *beyond what is inherently unpredictable* |
| `depth_sat` | **depth saturation**, see below | the step exhausted the student's layer budget |

### Why `nll` alone is a weak proxy

High NLL conflates at least four causes, and only the first benefits from extra compute:

1. the step needs more computation than the student can do per forward pass ← **target**
2. the teacher's phrasing/vocabulary mismatches the student — surface, not compute
3. the step is genuinely unpredictable (a recalled fact, or several equally valid paths)
   — **aleatoric; no amount of computation helps**
4. rare tokens, formatting noise

Cause 3 is the dangerous one: it produces the *highest* NLL and would be selected
*first*, yet it is exactly where pause tokens cannot help. `excess_nll` cancels it,
since inherently unpredictable steps are high-NLL for teacher and student alike.

### `depth_sat` — depth saturation via logit lens

Apply the student's `lm_head` to the hidden state at **every layer** for each token, and
find the earliest layer after which the top-1 prediction no longer changes through the
final layer. Define per-token saturation depth as that layer index (normalized by depth);
a token whose prediction is still changing at the last layer scores 1.0.

Aggregate to step level (mean over the step's tokens).

Rationale: this is the signal the serial-computation theory actually implies. If token
positions are the serial-compute budget, then "ran out of depth" is the direct
observable. It also separates cause 1 from cause 3 mechanistically — an aleatoric token
settles early into a diffuse or confidently-wrong distribution, whereas a
computation-limited token is still churning at the top layer.

Implementation: one forward pass per trace with `output_hidden_states=True`, then
`lm_head` applied per layer. No training, no backward. Memory-bound, not compute-bound —
batch conservatively.

Artifact `data/signals_<student>.jsonl`:
`{problem_id, step_nll[], step_excess_nll[], step_depth_sat[]}`

Selection: **top p = 25% of steps** by the chosen signal, per trace. `random` and
`uniform` are matched in count per trace where applicable.

---

# STAGE 2 — Weighted SFT

## 2.1 Arms

| # | Arm | Intervention |
|---|---|---|
| 0 | `base` | **no training** — pre-distillation baseline |
| 1 | `standard` | teacher traces unmodified |
| 2 | `reweight_nll` | loss ×λ on steps selected by `nll` |
| 3 | `pause_uniform` | k `<pause>` before **every** step |
| 4 | `pause_random` | k `<pause>` before a matched-count random step set |
| 5 | `pause_nll` | k `<pause>` before `nll`-selected steps |
| 6 | `pause_excess` | k `<pause>` before `excess_nll`-selected steps |
| 7 | `pause_depth` | k `<pause>` before `depth_sat`-selected steps |

Arm 0 is mandatory: arXiv:2604.08880 found CoT distillation frequently *degrades* the
student relative to its pre-distillation state. Without arm 0, an arm that merely does
less damage looks like an improvement.

Arms 3 and 4 are mandatory: without them, "insertion helps" cannot be distinguished from
"more tokens anywhere helps".

Arms 2 vs 5 is the **reweight-versus-insert head-to-head at identical positions** — the
contrast that separates this work from the reweighting literature.

## 2.2 Tokenizer and embeddings

- Add exactly one special token `<pause>` via `tokenizer.add_special_tokens`, then
  `model.resize_token_embeddings`.
- **Initialize the new input and output embeddings to the mean of the existing embedding
  matrix**, not randomly. Random init is unstable at 0.5B with modest data.
- **All arms, including arms 0–2, use the resized tokenizer**, so vocabulary size is
  identical everywhere. Otherwise vocab size is a confound.

## 2.3 Per-token loss weighting needs NO new loss code — verified

`verl/workers/utils/losses.py::sft_loss`:

```python
loss = -masked_sum(log_prob_flatten, loss_mask_flatten) / batch_num_tokens * dp_size
```

`verl/utils/torch_functional.py::masked_sum` is **multiplicative**, and its docstring
states the mask may be *"Boolean or numeric"*:

```python
valid_values = torch.where(mask.bool(), values, 0.0)
return (valid_values * mask).sum(axis=axis)
```

And `batch_num_tokens` is **the sum of the loss mask**, not a token count
(`verl/workers/engine/fsdp/transformer_impl.py:677` and siblings):

```python
batch_num_tokens = data["loss_mask"].sum()
```

So the loss is a **weighted mean**: `-Σ wᵢ·log pᵢ / Σ wᵢ`. **A float `loss_mask` is
already a per-token weight vector. Do not write a new loss function.**

Emit it from a custom dataset class **in this repo, outside `verl/`**, via the existing
hook (`create_sft_dataset` → `load_extern_object`):

```yaml
data:
  custom_cls:
    path: <repo>/src/data/weighted_sft_dataset.py
    name: WeightedSFTDataset
```

**Do not patch any file under `verl/`.** Standing project rule; the hook makes it
unnecessary.

### Trap 1 — pad mode (silent)

The padded branch of `sft_loss` does `data["response_mask"].to(bool)`, which **silently
binarizes** float weights. The run completes, losses look normal, and the reweighting arm
is quietly identical to `standard`. **Use `DatasetPadMode.NO_PADDING` and assert the mode
at runtime.**

### Trap 2 — dtype (silent)

Default `loss_mask = torch.ones_like(attention_mask)` is integer. The custom dataset must
emit `loss_mask` explicitly as `torch.float32`. An integer mask truncates λ silently.

### Trap 3 — pause tokens dilute the real gradient

Because the denominator is `Σ w`, reweighting self-normalizes and needs no correction.
**Insertion does not.** Pause tokens are trivially predictable, so their `−log p ≈ 0`:
they contribute almost nothing to the numerator but do enlarge the denominator.

**Superseded by Addendum E (§E.2--E.3): the remainder of this dilution subsection is
historical only. Current Phase A fixes an exact total pause budget `B` per trace, uses
`w_p=1`, and does not use `C`, `w_p_min`, or an LR-compensation arm.**

With N real supervised tokens and P pause tokens at weight `w_p`, the gradient on real
content is scaled by `N / (N + w_p·P)`. A fixed `w_p` would make this k-dependent, so
"larger k is worse" would be uninterpretable: insufficient compute, or diluted LR?

**Required fixed-mass rule**: fix the total supervised pause weight mass per sequence to
`C` and assign every pause token `w_p = C/P`. Keep real-token weights unchanged. The
resulting dilution is `N/(N+C)`, which is constant across `k`. **The following historical
3B/GSM8K calibration is superseded by Addendum C (§C.3):** `w_p_min=0.05`,
`P_max=41*8=328`, and `C=16.4`. Current Phase A must use the independently measured
1.5B/MATH values. `w_p` remains strictly positive for every pause token.

**Required `pause_nll` LR-compensation variant**: Phase A must include a separately
labelled `pause_nll_lrcomp` variant at the **dev-selected pause-family LR** times the inverse of the current
1.5B/MATH sanity dilution. **The historical factor `1.25625` is superseded by
Addendum C (§C.3) and must not be reused.** Do not silently substitute this run for the
nominal `pause_nll` arm; preserve their provenance as distinct configurations.

### Required sanity check before any real run

1. Uniform float mask of 1.0 vs. the default integer mask → losses must match to
   numerical tolerance.
2. A non-uniform mask → loss must differ.
3. **Deleted by Addendum E.** No fixed-mass or cross-k dilution check remains.

If (2) does not differ, Trap 1 or 2 is active. **Report checks 1 and 2.** These traps
share one property: they do not raise errors.

## 2.4 Training

verl SFT trainer. Identical hyperparameters across arms except the arm-specific
intervention. Match on **optimizer steps, not epochs** — pause arms have longer sequences,
so equal epochs would mean unequal gradient counts. Record the full config per run.

## 2.5 Hyperparameters and the fairness requirement

**LR policy superseded by Addendum D (§D), and pause-budget policy superseded by
Addendum E (§E):** optimizer steps remain shared across all trained arms, and total pause
budget `B` remains shared within the pause-placement family, but LR is no longer
required to be shared across method families. Each family receives the same declared
number of dev-evaluated LR candidates. Within the pause-placement comparison, every
nominal placement arm uses the one selected pause-family LR.

- First select the shared optimizer duration on `standard`: sweep optimizer steps
  `{114,228,342}` at fixed nominal LR `2e-6`, with 2 seeds, and choose the highest pooled
  frozen-dev accuracy (exact ties choose fewer steps). This is required because 114 steps
  meant about 2.48 effective epochs on 2941 GSM8K traces but only 1.13 effective epochs on
  6434 MATH traces. **Every trained arm then uses the selected optimizer-step count**.
  Family-specific LR selection follows Addendum D. `pause_nll_lrcomp` is deleted.
- Select one shared total pause budget `B` on the neutral `pause_uniform` baseline:
  sweep `B in {32,64,128}` with 2 seeds and choose by held-out dev accuracy. After
  selection, **every placement arm uses that same exact per-trace B** (`pause_uniform`,
  `pause_random`, `pause_nll`, `pause_excess`, and `pause_depth`). Do not tune B
  separately by placement signal: changing both positions and compute quantity would
  invalidate the placement comparison. Selecting k on the signal-neutral uniform arm
  also prevents tuning the compute budget toward a favored placement signal.
- Sweep `lambda in {2,4,8}` only on `reweight_nll`, with 2 seeds, and choose by held-out
  dev accuracy.
- Pause-token loss weight is exactly `w_p=1`; do not run a C/weight calibration.

All Phase A arms have exactly 2 run seeds. For trained arms these are independent
training seeds. `base` has no training; evaluate the same resized, mean-initialized
checkpoint under the two corresponding evaluation seeds so the run table remains
balanced. Hyperparameter selection uses **dev only** (the held-out 500); test, MMLU, and
IFEval must not influence the standard duration, shared-k, or lambda choice.

---

# STAGE 3 — Evaluation

Local vLLM on our checkpoints. **This is the dominant GPU cost of the spec — larger than
the SFT itself.** Budget for it and batch aggressively: load a checkpoint once, run all
its samples.

## 3.1 The suite has four roles, not one

Each benchmark is here for a stated purpose. Do not average them together.

| Role | Benchmark | What it tests |
|---|---|---|
| **In-domain** | GSM8K test (1,319) | does the intervention help where predicted? |
| **Transfer** | MATH (held-out levels) or a logic set | did the student learn to reason, or learn GSM8K's format? |
| **Negative control** | MMLU | theory says pause should **not** help knowledge recall |
| **Regression guard** | IFEval + a general benchmark | did distillation damage what the student already had? |

**The negative control is not optional and is not decoration.** Pause tokens buy serial
computation. MMLU is knowledge-limited, not computation-limited: the fact is in the
weights or it is not, and extra forward passes cannot recall it. If `pause_*` improves
MMLU as much as GSM8K, the computational mechanism is **not** what is driving the result
and the paper's explanation is wrong. Report this comparison prominently whichever way it
falls.

**The regression guard exists because accuracy-on-GSM8K hides collateral damage.**
arXiv:2604.08880's central finding is that distillation often leaves the student worse
than before. A GSM8K gain paid for by wrecked instruction-following is not a win.

## 3.2 Protocol

- **Pilot**: fixed 400-problem GSM8K subset (recorded seed), 3 samples per problem
- **Main run**: full test sets, 5 samples per problem
- Temperature 0.7; report mean with bootstrap 95% CI over samples and seeds
- Strip `<pause>` before answer extraction
- **Guard**: cap consecutive `<pause>` emissions at 32. Record every time the cap fires —
  degenerate pause loops are a real failure mode and must be reported, not silently
  truncated

## 3.3 Outcome coding — four classes, not two

Every sample is recorded as exactly one of:

1. `correct`
2. `wrong` — answer parsed, incorrect
3. `unparseable` — no extractable final answer
4. `truncated` — hit max generation length

Accuracy alone hides whether an arm fails at reasoning or at format. This distinction has
decided the interpretation of prior work; it is not an appendix detail.

Per sample also record: total generated tokens, pause tokens emitted, non-pause tokens.

## 3.4 Did the student learn *where* to pause?

At training time, placement comes from the teacher trace and the student's own signals.
**At test time there is no teacher — the student must generalize the placement itself.**

This may be the crux of whether the method works at all, so measure it directly:

- record the positions at which the student emits `<pause>` on test problems
- compare that distribution against the training-time selected-step distribution
- report correlation between emitted-pause density and per-step difficulty

There is a real tension to report either way: **the cleverer the placement signal, the
harder it is for the student to reproduce at test time.** `uniform` is trivially
generalizable; `depth_sat` depends on the student's internal state and must be converted
into an emission behavior through training. An optimal signal complexity may exist, and
finding it would be a genuine result.

---

## 5. Compute plan

**SUPERSEDED by Addendum C:** the following paragraph is the historical 3B/GSM8K pilot
configuration and is retained only as provenance. Current Phase A is 1.5B/MATH-500,
uses the 4096 limits and recalibrated values, and begins with the standard-duration sweep
in §2.5.

**Historical Phase A pilot (superseded).** Student: **3B only**. Every arm uses exactly 2 run seeds;
single-seed conclusions are forbidden because the `w_p=0.2` probe showed an occasional
seed-level degradation (`pause/k=0.5122` versus `0.9884/1.0072`). Select one shared k by
the 2-seed `pause_uniform` sweep and use it for every placement arm; select lambda only
through the 2-seed `reweight_nll` sweep (§2.5). Include the separately labelled
`pause_nll_lrcomp` configuration at LR ×1.256 (§2.3). Use `C=16.4`, the all-arm shared
`max_length=2048`, and `truncation=error`. Pilot evaluation is the fixed 400-problem
GSM8K subset ×3 samples plus the MMLU negative control and IFEval regression guard.
Purpose: (i) pipeline runs end to end, (ii) select shared k and lambda without test
leakage, (iii) check that any `pause_*` arm shows signal over `standard`.

### Gate — two conditions, in order

**Precondition (checked first): `standard` must beat `base` by a clear margin.**

If distillation itself does not work at this size, no comparison among arms is
interpretable — an arm that merely does less damage would look like an improvement, which
is precisely the error arXiv:2604.08880 was written to expose. A failed precondition is
**not** evidence against the hypothesis; it means the experimental setting is wrong.
Response: move up the ladder (3B → 7B) or revisit the training data, and report the
precondition failure. Do not evaluate the main gate against a broken baseline.

### Failed-precondition diagnostic before any pause arm

The initial full-FT setting (`lr=2e-5`, 114 steps) made `standard` worse than `base`.
Before interpreting this as a real distillation phenomenon, run a 2-seed standard-only
diagnostic on the frozen 500-problem dev split. Keep every other training choice fixed
and evaluate the following grid:

- `lr=2e-5`, 38 optimizer steps (fewer steps at the original LR)
- `lr=2e-6`, 38 optimizer steps (10x lower LR and fewer steps)
- `lr=2e-6`, 114 optimizer steps (10x lower LR at the original duration)
- `lr=2e-7`, 114 optimizer steps (100x lower LR at the original duration)

Evaluate `base` on the same dev split under the same two run seeds. Hyperparameter
diagnosis and selection use dev only; the frozen 400-problem test subset remains untouched.
No pause arm may start before this diagnostic is resolved.

- If any pooled 2-seed dev setting has `standard >= base`, classify the original
  degradation as a hyperparameter artifact. Select the best such dev setting, carry it
  unchanged to the frozen test subset, and rerun the original first-level significance
  gate before proceeding.
- If `standard < base` across this reasonable grid, classify the degradation as a real
  phenomenon for this setup. Retain that result in the narrative, replace the Phase A
  efficacy gate with `pause_* > base`, and release the pause arms under the otherwise
  frozen shared-k/lambda design.

In parallel, audit base headroom on the frozen 400 problems: report the per-problem error
frequency across both seeds and all three samples, identify stable-hard versus stochastic
errors, and assess a predeclared harder evaluation stratum or MATH to avoid ceiling
compression. This changes evaluation sensitivity only, never training data.

**Diagnostic outcome (2026-08-02).** The original degradation was a hyperparameter
artifact. Pooled 2-seed dev accuracy was 85.07% for `base`; the four standard settings
above achieved 78.57%, 88.10%, 90.10%, and 89.57%, respectively. The frozen dev rule
therefore selects `lr=2e-6`, 114 optimizer steps. Use that setting for every nominal-LR
Phase A arm (with the required separately labelled `pause_nll_lrcomp` still using exactly
`2e-6 * 1.25625 = 2.5125e-6`). The selected standard must still pass the untouched
400-problem first-level significance gate before any pause arm starts.

**Gate rerun outcome (2026-08-02).** On the untouched 400-problem subset, selected
standard achieved 80.33% versus base 78.92%, a paired difference of +1.42 pp with 95%
problem-cluster bootstrap CI [-1.08, +3.92] pp. The point estimate is positive but the
precondition requires a strictly positive lower bound, so the first-level gate remains
failed. Stop Phase A here: do not run shared-k/lambda sweeps or any pause arm, and draw no
conclusion about the pause hypothesis. Further changes to evaluation power or the
precondition require a new explicit design decision rather than post-hoc gate weakening.

**Main gate**: given the precondition holds, at least one `pause_*` arm must beat
`standard` at some `k`. If none does, **stop and report the null.** That is a legitimate,
reportable outcome, not a failure to fix.

**Phase B — main run.** Students 0.5B / 1.5B / 3B / 7B × 8 arms × **3 seeds**, at selected
hyperparameters. Purpose beyond replication: **test the revised, left-shifted inverted-U
prediction** (§4). The 0.5B point is a required turning-point measurement, not an optional
low anchor; repair its truncation and rerun it at the valid shared budget after Phase A.
**Requires explicit approval before starting.**

Slurm: Stage 1 on `-A cis250190 -p shared` (CPU, 16 cores, 1h). All GPU stages use the
AI portal only: `-A cis250190-ai -p ai` (H100). Batch multiple arms per job — queue wait
will otherwise dominate wall-clock. Logs to repo-local `logs/`.
Every job resumable or cheap to re-run.

## 6. Deliverables

1. `results/runs.jsonl` — one row per (student, arm, seed, hyperparameters) with the
   four-class outcome breakdown per benchmark, token counts, config hash
2. `results/summary.md` — accuracy ± CI per student × arm × benchmark, **never averaged
   across benchmark roles**
3. **Plot A**: `pause_nll` vs `reweight_nll` vs `standard`, with `pause_random` and
   `pause_uniform` controls, error bars from seeds, per student size
4. **Plot B**: the placement-signal comparison — `uniform` / `random` / `nll` /
   `excess_nll` / `depth_sat` at matched k
5. **Plot C**: GSM8K gain vs MMLU gain per arm (the negative-control test)
6. The §3.4 pause-emission analysis
7. Run log noting every deviation from this spec and why
8. Checkpoints tarred to `/anvil/projects/x-cis250190/`; report final paths

## 7. Interpretation (write into the summary)

- `pause_*` > `reweight_nll` at identical positions → bottleneck is **capacity**, not
  supervision
- `pause_depth` or `pause_excess` > `pause_nll` > `pause_random` ≈ `pause_uniform` →
  **placement matters and the signal identifies it** — the strongest outcome
- all `pause_*` ≈ `pause_uniform` → extra compute helps, placement is irrelevant; the
  signals do no work. Different paper, still publishable
- `pause_nll` ≈ `reweight_nll` → interventions interchangeable; capacity story unsupported
- MMLU gain ≈ GSM8K gain → **the computational mechanism is not what is driving results**
- **effect is monotonic in student size** (largest at 0.5B, shrinking upward) → argues for
  a generic mechanism — regularization, or simply more training tokens — rather than the
  computational account
- **effect peaks at an intermediate size (inverted U)** → supports the computational
  account specifically: too small lacks the primitives to chain, too large was never
  depth-bound
- `standard` ≈ `base` at a given size → **precondition failure**, not a result. The
  setting is below the threshold where distillation works; move up the ladder and report
- nothing beats `base` anywhere → matches arXiv:2604.08880; report plainly, this is why
  arm 0 exists

All of these are reportable. **Do not tune toward any of them.**

## 8. Reporting discipline

Report what happened, including failures, retention rates below expectation, degenerate
pause loops, diverged arms, and any deviation from this spec. Do not silently drop runs.
An arm that fails to train is data.

---

# ADDENDUM A (2026-08-02) — Setting selection before Phase A

Phase A was halted at the precondition gate twice. This addendum supersedes the task and
student choices in §1.1 and §4 for the purpose of selecting where Phase A actually runs.

## A.1 What went wrong, in order

1. **LR was 10× too high.** `2e-5` full-FT on 2,941 examples gave
   `standard − base = −7.17 pp` (CI [−10.17, −3.96]). At `2e-6` / 114 steps it became
   `+1.42 pp` (CI [−1.08, +3.92]). The "distillation is harmful" reading was a
   hyperparameter artifact and is **withdrawn** — do not build narrative on it.
2. **The precondition still fails, but for a different reason.** `standard` is now
   *neutral*, not harmful. The interpretability trap the precondition guarded against
   (an arm that "damages less" looking like an improvement) is largely defused. What
   blocks Phase A now is **headroom and statistical power**, not interpretability.
3. **Root cause**: Qwen2.5-3B-Instruct is already at 78.92% on GSM8K. A 72B teacher has
   almost nothing to transfer. 241/400 problems (60.25%) are solved on all samples by
   `base`. There is no room to measure an effect.

## A.2 Selection effect — measured, and it will recur

| | base | standard | Δ |
|---|---:|---:|---:|
| Dev (500) | 85.07% | 90.10% | **+5.03 pp** |
| Frozen GSM8K-400 | 78.92% | 80.33% | **+1.42 pp** |

The dev figure was inflated by selecting the best of four configs on dev — roughly **70%
of the effect evaporated** on the frozen set.

`k`, `λ`, and `w_p` are all selected on dev. **Every dev-selected effect must be expected
to shrink substantially on test.** Reports must always give both dev and frozen-test
numbers; reporting dev alone is prohibited.

## A.3 Two-layer task design

| Layer | Task | Purpose |
|---|---|---|
| **Primary benchmark** | **MATH, full difficulty range** | real, credible, large teacher–student gap |
| **Controlled probe** | synthetic multi-digit arithmetic | difficulty parameterized directly by required serial depth |

**Use full-range MATH, not levels 1–3.** L1–3 is the easy portion and would reproduce the
GSM8K ceiling problem exactly. Report teacher retention **per level** — falling retention
marks the teacher's own boundary and is informative.

GSM8K is retained as a **contrast cell**: we already know its gap is too small, and that
is itself reportable.

**AIME and similar competition sets are excluded**, and not for lack of ambition: ~30
problems/year is far too little for SFT; the 72B teacher itself scores only ~10–20%, so
correctness-filtered retention collapses; and an evaluation set of tens of problems cannot
resolve a few-point effect.

The synthetic probe gets its own spec — its pipeline differs (traces generated
algorithmically, no teacher API, step density directly controllable).

## A.4 Cell selection — pre-declared, not revisable after seeing results

Sweep {1.5B, 3B} × {GSM8K, MATH full}. Per cell: evaluate `base`, train one `standard`
at the selected hyperparameters (`2e-6`, 114 steps), evaluate.

A cell is **eligible** only if **all** of the following hold:

1. Teacher retention ≥ **70%** — the dataset must be buildable
2. Student `base` accuracy in **[25%, 60%]** — not so weak that failures are capability
   rather than depth; not so strong that the ceiling compresses the range
3. Teacher − student gap ≥ **25 pp** — there must be capability to transfer
4. `base` **`unparseable` rate < 5%** — the student must be able to engage with the task
   at all. A high unparseable rate means failures are not reasoning failures, and pause
   tokens cannot address that
5. `standard − base` 95% CI **strictly above zero** — distillation must demonstrably
   transfer something
6. Fraction of eval problems solved by `base` on **all** samples < **50%**

Tie-break among eligible cells: largest `standard − base`.

**If no cell is eligible, stop and report.** That would not be evidence against the pause
hypothesis — it would mean this distillation setting (72B → small Qwen, correctness-filtered
SFT) does not transfer capability at all, which is a more fundamental problem and would
require changing the teacher, the data scale, or the training objective, not the pause design.

**This selection is made on the precondition (does distillation work at all), never on any
pause-arm result.** State this explicitly in the paper; a reviewer will otherwise read cell
selection as fishing.

# ADDENDUM B (2026-08-03) — Truncation repair and setting-scan extension

Phase A remains paused. The following stages execute in order; a later stage may not begin
until every gate in the preceding stage is satisfied.

## B.1 Shared evaluation-length repair

The Addendum-A MATH evaluation used `max_new_tokens=1024` and produced pooled arm-level
truncation rates of 6.92%–11.12%. This can systematically penalize longer-generating arms;
pause arms are specifically expected to generate longer sequences, so the old evaluation is
confounded in a direction adverse to the pause hypothesis.

Start with `max_new_tokens=2048` and re-evaluate **all four existing cells**, both `base` and
`standard`, at both recorded seeds. Every arm uses one shared value. An arm's truncation rate
is pooled across its two seeds; seed-level rates must also be reported. If any pooled arm has
truncation rate `>= 2%`, increase the one shared value and re-evaluate every arm again. No
power expansion, 0.5B cell, or pause arm may begin before all pooled arm rates are `< 2%`.

## B.2 1.5B/MATH power expansion

After B.1 passes, evaluate the complete 500-problem `HuggingFaceH4/MATH-500` set. Use
three training/evaluation seeds (`20260802`, `20260803`, `20260804`) and five sampled
generations per problem per seed for both `base` and `standard`. Train the third `standard`
seed at the frozen nominal setting: full FT, LR `2e-6`, 114 optimizer steps, constant
scheduler, zero warmup, global batch 64, `max_length=2048`, and `truncation=error` on the
same 6,433-row MATH training parquet. Use the B.1 shared evaluation `max_new_tokens`.

The target is a narrower paired problem-bootstrap CI for `standard - base`, using the same
10,000 replicates and bootstrap seed `20260802`. Criterion 5 is not changed.

## B.3 0.5B extension

Only after B.2 completes, add `{Qwen2.5-0.5B-Instruct} x {GSM8K, MATH}`. Do not exclude
0.5B based on presumed missing arithmetic primitives: engagement is measured by criterion 4
(`base` unparseable rate `< 5%`). Use the same teacher data, standard-SFT hyperparameters,
shared evaluation length, and revised multi-seed evaluation protocol.

## B.4 Eligibility correction for new data

Criterion 2 (`base` accuracy in `[25%, 60%]`) becomes an **advisory reference quantity** and
does not independently veto a cell. The change was triggered by the borderline
1.5B/GSM8K failure and must be disclosed in every revised report and in the paper. The
rationale is that C2 and C6 both measure headroom, while C6 directly measures the relevant
ceiling (problems solved on all samples); weakness/engagement is directly measured by C4.

For data produced under this addendum, eligibility is therefore the conjunction of
**C1, C3, C4, C5, and C6**. C2 must still be reported with its original interval and marked
`advisory`, never silently removed. Selection priority is predeclared: choose 1.5B/MATH if it
passes after the power expansion; otherwise consider 1.5B/GSM8K. The 0.5B cells are reported
as the lower-capacity extension and do not override this priority without a further explicit
decision.

# ADDENDUM C (2026-08-03) — Phase A selection and recalibration

Phase A remains paused. This addendum supersedes the 3B/GSM8K student/task choice in §5
and the cross-cell interpretation of the shared evaluation budget in Addendum B.

## C.1 Selected setting and the 0.5B boundary

Select **Qwen2.5-1.5B-Instruct / MATH-500** under the predeclared priority rule. On the
powered evaluation it satisfies C1/C3/C4/C5/C6 and has `standard - base = +5.32 pp`,
95% CI `[+3.99, +6.72]`; this is the largest qualified delta. Qwen2.5-0.5B/MATH has a
provisional delta of only `+1.45 pp` and pooled base/standard truncation rates of
`2.60%/3.20%` at 2048. Record it as **indeterminate because of truncation** and defer it
to the Phase-B inverted-U study. It does not block or alter the selected Phase-A cell,
but Phase B must repair and rerun it because 0.5B is the critical measurement locating
the left-side turning point of the revised capacity curve.

The rule that arms share one generation budget applies within a comparison, not across
unselected setting-scan cells. Do not rerun the full setting grid. Set Phase-A training
`max_length=4096` and evaluation `max_new_tokens=4096`; re-evaluate only the selected
1.5B/MATH `base` and qualification `standard` checkpoints at 4096 as the reference.

## C.2 Training-length gate before data construction

Before writing any Phase-A training parquet, tokenize every retained MATH teacher trace
with the selected 1.5B tokenizer and report actual full-chat lengths for `standard`,
`reweight_nll`, `pause_uniform`, and every top-quarter placement arm at `k=8`. Report
the maximum, quantiles, over-4096 count, responsible problem IDs, and `P_max`. Dataset
construction uses `truncation=error` and may begin only if the population policy for any
overlength trace is explicit and common across arms. The 4096 configuration restores the
previously excluded 2324-token standard trace unless this audit establishes a new common
exclusion.

## C.3 No calibration transfers from 3B/GSM8K

Recompute all student/task-specific prerequisites on 1.5B/MATH:

1. local teacher-forced `nll` and `depth_sat` with Qwen2.5-1.5B-Instruct;
2. `excess_nll = NLL_1.5B - NLL_14B` with the same local
   Qwen2.5-14B-Instruct reference and exact input/token/span identity;
3. a MATH-specific excess-NLL sign/relative-pattern audit, explicitly separating final
   `\\boxed{}` answer steps from non-final steps;
4. a three-training-seed `pause_uniform`, `k=8` emission probe over
   `w_p in {0.01,0.05,0.2,0.5,1.0}` using the selected training regime;
5. the robust minimum `w_p_min`, actual `P_max`, `C=w_p_min*P_max`, analytic dilution,
   LR compensation, and sanity check 3 across `k in {2,4,8}`.

Signals retain `max(1, ceil(0.25*n_steps))`; no trace may silently select zero steps.
Do not reuse `C=16.4`, `w_p_min=0.05`, the 1.25625 LR factor, or any 3B/GSM8K signal.

## C.4 Frozen MATH dev and stop point

Freeze a 500-problem full-difficulty MATH dev set with recorded seed and ID hash, disjoint
from both retained MATH training traces and MATH-500 under the recorded conservative
question-normalization rule. It selects the standard duration, shared `k`, and `lambda`
only; MATH-500 never selects hyperparameters. Complete the reference evaluation, length audit, signals, sign audit,
pause probe, recalculated sanity checks, and data validation, then write the
Phase-A-on-1.5B/MATH execution addendum for user review. **Do not launch Phase A, its
standard gate, any k/lambda sweep, or any pause arm without explicit approval.**

## C.5 Effective-epoch correction and shared training duration

The earlier `114`-step choice was selected on 2941 GSM8K traces. At global batch 64 it
processes `7296` sample slots, approximately `2.48` effective epochs there. On all 6434
retained MATH traces, the same 114 steps are only approximately `1.13` effective epochs.
The training duration has therefore not been selected for the new setting, and the
114-step 4096 reference remains descriptive rather than a frozen Phase-A duration.

After user approval and before the k/lambda sweeps or any pause placement arm, run a
2-seed `standard` dev sweep at fixed LR `2e-6` over `{114,228,342}` optimizer steps,
corresponding to approximately `{1.13,2.27,3.40}` effective MATH epochs. Select by pooled
frozen-dev accuracy, with exact ties resolved toward fewer steps. Then use that one selected
optimizer-step count for **every trained Phase-A arm**, including the k and lambda sweeps.
The separately labelled LR-compensation variant changes only its calibrated LR, not its
optimizer-step count. Test, MMLU, and IFEval do not influence this selection.

# ADDENDUM D (2026-08-07) — Equal-budget family-specific LR selection

This addendum supersedes every earlier requirement that all Phase-A method families use
one common LR. It does **not** change the selected 1.5B/MATH setting, the shared optimizer-
step count, the two-seed rule, the frozen dev/test split, or the within-pause-family shared-budget
rule.

## D.1 Fairness principle

Tune LR separately for the `standard`, `pause_*`, and `reweight_*` method families on the
frozen MATH dev set. Give every family the same LR budget: **two distinct LR candidates,
each trained with the same two seeds**. The LR ranges may be family-specific because their
objectives and gradient scales differ; equality means the same number of dev-evaluated
candidates and seeds, not identical numeric LR values.

The earlier 3B/GSM8K standard LR scan does not count toward this budget. The 1.5B/MATH
emission probes are feasibility/calibration evidence, not dev-accuracy measurements, and
must be reported separately from the family LR selection budget.

## D.2 Predeclared LR candidates and coordinate-tuning order

First select the shared duration on `standard@2e-6`; then select each family LR at that
actual duration:

| Family | Neutral tuning arm | LR candidates | Seeds | Dev selections |
|---|---|---|---:|---:|
| standard | `standard` | `{2e-6, 4e-6}` | 2 | 4 |
| pause | `pause_uniform`, `B=64` | `{1e-5, 2e-5}` | 2 | 4 |
| reweight | `reweight_nll`, `lambda=4` | `{2e-6, 4e-6}` | 2 | 4 |

**2026-08-07 correction during preregistration:** `2e-7` is withdrawn as an
unsupported, excessively small standard candidate; its two pending tasks were cancelled
before execution. `standard@2e-5` remains forbidden. The already validated `2e-6`
standard anchor remains queued, but no replacement LR scan or selection may be claimed
until a plausible neighboring candidate is frozen. Likewise, the earlier pause grid
`{2e-6,2e-5}` is withdrawn: `2e-6` had already produced zero pause emission in the
1.5B/MATH probe regime, so spending a dev slot on it would not constitute genuine pause-
family tuning. The replacement grids above preserve the equal candidate/seed budget and
were frozen before their outputs were observed. `B=64` is the midpoint of Addendum E's
grid and is close to the old uniform-k4 median total budget of 72.

Sweep standard duration over `{114,228,342}` at LR `2e-6` with two seeds. The chosen
optimizer-step count is then shared by every trained arm. At that duration, select one LR
per family from the table above and reuse the matching `standard@2e-6` duration cells.
Then select one shared `B in {32,64,128}` on `pause_uniform` at the chosen pause LR, and
select `lambda in {2,4,8}` on `reweight_nll` at the chosen reweight LR.

Addendum E removes the old pause-weight/emission calibration gate. LR selection uses dev
accuracy under the equal budget. Emission rate, emitted count relative to B, and loop-cap
activations are mandatory diagnostics for every pause checkpoint. A selected checkpoint
that emits no pause is an implementation failure and cannot support a Level-1 pause claim,
but no arbitrary 95% threshold is used to tune or discard otherwise valid checkpoints.

## D.3 Isolation and reporting

Every nominal pause-placement arm (`pause_uniform`, `pause_random`, `pause_nll`,
`pause_excess`, and `pause_depth`) uses the same selected pause-family LR and the same
selected B. This is the comparison that isolates placement at fixed total compute.
`pause_nll_lrcomp` is deleted by Addendum E.

Report, for every family: the complete candidate LR list, seeds, number of trained
configurations, selection dataset and metric, selected LR, and dev results for every
candidate. Final comparisons use each family's frozen dev-optimal configuration and report
its delta relative to the common base. MATH-500, GSM8K, MMLU, and IFEval do not select LR,
B, lambda, or optimizer duration.

---

# ADDENDUM E (2026-08-07) — Fixed compute budget, and removal of the pause-weight machinery

Supersedes the `k`-based hyperparameter axis and the entire `C` / `w_p_min` calibration
chain. Addendum D's family-specific LR principle stands unchanged.

## E.1 The claim hierarchy this design must serve

> **Primary claim: pause tokens let a small student learn more from CoT distillation than
> standard distillation does.**

Everything below is ordered so that a null result at one level leaves the levels above intact.

| Level | Claim | Arms that carry it | If null |
|---|---|---|---|
| **1. First-order** | pause insertion beats `standard` and `base` | `base`, `standard`, any `pause_*` | **paper fails** |
| **2. Alternative-explanation control** | it is not "more tokens anywhere" | `pause_random`, `pause_uniform` | paper fails |
| **3. Second-order** | placement matters; a signal identifies where | `pause_nll/excess/depth` | **demoted to ablation; paper stands** |
| **4. Literature contrast** | reweighting cannot substitute for insertion | `reweight_nll` | discussion only |

**Statistical power must be allocated to level 1 first.** The current resolution is
approximately **1.5–2 pp** (the 1.5B/MATH gate gave `+5.32 pp`, CI half-width ≈ 1.35 pp).
Level 3 differences are second-order on top of level 1 and may fall below this.

**Pre-declare the resolution limit in the paper.** "Differences among placement signals
below ~1.5 pp are not resolvable at this sample size" is an honest bounded finding.
Discovering it after the fact and explaining it away is not.

## E.2 Fix the total pause budget, not `k` — this is a correctness fix

Under the previous design all placement arms shared `k` pause tokens **per selected step**.
Because `pause_uniform` selects every step while signal arms select the top 25%:

| Arm | Selected steps | Total pause tokens |
|---|---|---|
| `pause_uniform` | all `n` | `k·n` |
| `pause_nll` / `excess` / `depth` | `⌈0.25n⌉` | `≈ k·n/4` |

**`pause_uniform` therefore received roughly 4× the extra computation of every signal arm.**
Any win by `pause_uniform` would have been unattributable — better placement, or simply
four times the compute?

**Replacement**: fix the **total pause budget `B` per trace**. Every placement arm inserts
the same `B` tokens and differs only in **how they are distributed**:

- `uniform` — spread evenly across all steps
- `random` — concentrated on a random step subset
- `nll` / `excess_nll` / `depth_sat` — concentrated on the signal-selected steps

This makes the research question literally the one being asked: **given a fixed extra
compute budget, where should it go?** `B` replaces `k` as the swept hyperparameter, and
sweeping `B` now measures the genuinely interesting axis — how much extra computation helps.

**Frozen Phase-A grid:** sweep `B in {32,64,128}` on two-seed `pause_uniform` dev runs,
then use the one selected B for every pause-placement arm. On the 6434 retained MATH
traces, `n_steps` has median 18 and mean 20.08; the former uniform `k={2,4,8}` design had
median total budgets `{36,72,144}`. The power-of-two grid is therefore a close, simpler
replacement while enforcing exact cross-arm equality. The maximum standard training
sequence is 2324 tokens, so even `B=128` remains safely below `max_length=4096`.

For a selected step set `S`, distribute B deterministically with balanced integer counts:
step `i` in sorted `S` receives `floor((i+1)B/|S|)-floor(iB/|S|)` pauses. This sums to
exactly B and keeps any two selected-step allocations within one token. `uniform` uses all
steps; `random` and signal arms use their declared top-quarter subsets. Do not add a new
arm to separate position from concentration.

## E.3 Set `w_p = 1` and delete the `C` calibration chain

`C` served two purposes. One is now obsolete and the other is dissolved by E.2:

1. **Make `w_p` large enough that the student learns to emit `<pause>`** — **obsolete**.
   Emission is solved by learning rate: at `2e-5` emission is ~100%. It does not need
   loss weighting.
2. **Keep gradient dilution constant across `k`** — **dissolved**. With a fixed budget `B`,
   every placement arm has the same pause-token count and therefore the same denominator
   `N + B`. Dilution is automatically identical across the compared arms.

Furthermore, `w_p` scales the real-token gradient by `N/(N + w_p·B)`, which is **equivalent
to a change in learning rate** — and Addendum D already tunes LR per family on dev. Any
constant `w_p` is absorbed by that tuning.

**Therefore: `w_p = 1`** — pause tokens weighted like any other token. The most natural and
most defensible choice, and it requires no justification to a reviewer.

**Deleted**: `C`, `w_p_min`, the pause-emission weight probe, the dilution-correction
formula, the constant-dilution sanity check, and the arm **`pause_nll_lrcomp`** (its
×1.256 factor derived from an `N=64` synthetic sequence; on real MATH sequences the true
factor is ≈ ×1.03).

**Retained**: the weighted-`loss_mask` mechanism itself, which `reweight_nll` still requires.
Sanity checks 1 and 2 (float mask works; non-uniform mask changes the loss) remain in force.

## E.4 Declared limitation — position and concentration are confounded

At fixed budget `B`, concentrating on 25% of steps means ~4× more pause tokens *per selected
step* than `uniform`. Placement signals therefore vary **position and local concentration
together**.

This is not a defect to engineer away — "concentrate the compute or spread it" is part of
the real question. **Declare it explicitly in the paper** rather than separating it with yet
another control arm. Adding arms to decompose it would reproduce the arm proliferation this
addendum exists to stop.

## E.5 Cheap diagnostics to collect during Phase A

Both are nearly free and both answer questions that would otherwise require a later run:

1. **Report training loss separately at pause positions and non-pause positions.** The
   earlier undiagnosed `3.01` was probably dominated by unlearned pause positions rather
   than an undertrained backbone. The split distinguishes "the embedding has not been
   learned" from "the emission policy has not been learned".
2. **Add a forced-injection evaluation variant for `pause_uniform`**: at test time inject
   the pause tokens deterministically instead of relying on the model to emit them. This
   isolates *does extra computation help* from *did the model learn when to emit*, and it
   sidesteps the §3.4 concern that no teacher exists at test time. Evaluation-time only —
   no additional training.

## E.6 Deferred to SPEC 02 — the causal placement probe

The arm comparison ranks five **pre-training correlational proxies**. None of them measures
whether adding compute at a position *causally* helps. The experiment that would answer the
placement question directly is inference-time and requires no retraining: take a model
trained with `pause_random` (trained on varied placements, therefore robust to arbitrary
injection), and for each problem inject pauses at **one step at a time**, measuring the
change in correctness.

That yields a per-step causal benefit map, an **oracle placement upper bound**, and — the
useful quantity — **what fraction of the oracle gain each signal captures**. It also has far
better statistical power: ~7,500 per-step measurements instead of five scalar arm
accuracies separated by ~1 pp.

Deferred deliberately: it is only worth running once level 1 of §E.1 is established.

---

# ADDENDUM G (2026-08-07) — Lower pause LR, online loss curves, and a falsifiable dilution test

**PARTIALLY SUPERSEDED by Addendum H.** The lower-LR B=64 array and the fixed-B sweep
were cancelled before completion because repeated pause blocks do not cleanly identify
where one pause helps. G.3's measured N/dilution artifact and G.5's completed B=64 fact
remain valid historical stress-test evidence. Do not revive G.1 or G.4.

This addendum extends D.2 before any B sweep. It is triggered by the completed B=64
pause-family grid: LR `1e-5` achieved 47.97% frozen-dev accuracy and LR `2e-5` achieved
41.07%, while selected standard at LR `4e-6` achieved 53.20%. The best pause candidate
was therefore the lower boundary of a grid that did not overlap the standard grid.

## G.1 Lower-LR extension before B selection

Run `pause_uniform,B=64` at LRs `{2e-6,4e-6}`, two independent training seeds each, for
the already selected 342 optimizer steps. Report dev accuracy, pause emission rate,
emitted count relative to B, loop-cap activations, and truncation for every seed. The
historical 100-step observation that `2e-6` did not emit is not binding at 342 steps.

Do not launch the B sweep automatically from these jobs. Review accuracy jointly with
emission. A zero-emission checkpoint remains an implementation failure under D.2; no new
arbitrary emission threshold is introduced. If the lower points lose emission, retain
`1e-5` as the lower emission-capable boundary. Otherwise select using frozen-dev accuracy
among the emission-capable candidates and report all four LR points.

## G.2 Online position-type training curves

For the four new lower-LR runs, record teacher-forced pause-position and non-pause-position
NLL at every optimizer step, including step 1 before its parameter update, not merely at
the final checkpoint. This instrumentation must leave the original SFT objective exactly
unchanged and must live outside `verl/`.

- Pause NLL low from the first steps supports a dilution/LR explanation without material
  early gradient competition.
- Pause NLL initially high and requiring tens of steps to converge supports early gradient
  competition. Candidate remedies such as pause-weight warmup, improved initialization,
  or temporarily freezing the backbone are diagnoses only and are not authorized arms.

## G.3 Supervised-token distribution and dilution prediction

Before any lower-LR output is observed, tokenize all 6,434 MATH training traces with the
actual 1.5B tokenizer and record the per-trace number `N` of supervised response tokens.
For B=64, report the full distribution of `N`, the per-sequence factor `N/(N+B)`, and the
corpus-weighted factor `sum(N)/sum(N+B)`. Pre-register

`LR_pause* = LR_standard* / (sum(N)/sum(N+B))`,

with selected `LR_standard*=4e-6`. The rough `N≈500` prior gives approximately `4.5e-6`.
The exact prediction artifact must be written before the lower-LR jobs become eligible.
The discrete test is whether the best nonzero-emission LR is the tested candidate nearest
that exact prediction: a hit supports denominator dilution as the main cause; a miss
requires an additional mechanism.

## G.4 B-axis falsification reading

`standard` is the exact B=0 endpoint. Extend the pause-uniform B grid to
`{16,32,64,128}` so that it contains a meaningfully small positive budget. If frozen-dev
performance improves monotonically as B decreases and the best pause point remains the
smallest positive B, treat that trend as evidence against the pause-compute hypothesis,
not as a hyperparameter victory. Evidence for the hypothesis requires an interior positive-B
optimum that subsequently survives the frozen-test comparison. The B sweep remains blocked
until G.1 is reviewed and Addendum F's equal-budget LR/duration requirements are resolved.

## G.5 Frozen fact that later scans must retain

At LR `1e-5`, B=64 pause_uniform had healthy diagnostics—100% emission, final-checkpoint
pause/non-pause NLL approximately 0.0408/0.0375, and truncation below 0.2%—yet trailed
selected standard by **5.23 percentage points** on frozen dev. Every Phase-A report must
state this result; later LR or B selection does not supersede or erase it.

---

# ADDENDUM F (2026-08-07) — Success bar, tuning-budget discipline, and a stopping rule

Written after the first real pause result: `pause_uniform B=64` at its best tested LR scored
`47.97%` dev against `standard`'s `53.20%` — **`-5.23 pp`** — with clean diagnostics (100%
emission, pause/non-pause NLL `0.0408`/`0.0375`, truncation < 0.2%).

## F.1 The bar is `standard`, not `base`

The same run is `+3.80 pp` over `base`. That is **not** success.

If pause insertion cannot beat plain distillation, the correct recommendation to a
practitioner is *"do not add pause tokens; just distill."* The paper has no claim.

> **Level-1 success is defined as `pause_* > standard` on the frozen test set. Nothing else.**

Any future report quoting a gain over `base` must state the delta against `standard` in the
same sentence. A `+X pp over base` figure presented alone is misleading and is not acceptable
in this project's reports.

## F.2 Equal tuning budget — keep a running ledger

Current standing:

| Family | LR configurations trained |
|---|---|
| `pause` | 1e-5, 2e-5, and now 4e-6, 2e-6 → **4** |
| `standard` | 2e-6, 4e-6 → **2** |

**Rule: every configuration added to one family must be matched in the other.** Otherwise
"you tuned your own method twice as hard as the baseline" is a correct criticism. Maintain an
explicit ledger — configurations trained per family, per swept axis — and print it in every
report.

**Known asymmetry to fix or declare**: `342` optimizer steps was selected on `standard`.
The pause family has never selected its own duration. Either give it the same duration sweep
or state the asymmetry explicitly in the paper.

**If the effect appears only in a narrow hyperparameter window, report the window's width.**
A result that survives only at one point is fragile and must be presented as such.

## F.3 What the current negative result does and does not test

The model learned the token *fully*: 100% emission, pause NLL `0.0408` against non-pause
`0.0375`. **Learnability is not the problem.** The problem is that it learned it and still
underperformed.

But `pause_uniform` is **the least favorable placement for our own hypothesis**. It spreads
compute across every step, including steps that need none. Our claim is specifically that
*targeted* placement helps.

> **The arms that actually test the hypothesis — `pause_nll`, `pause_excess`, `pause_depth` —
> have not been run even once.** The current negative result measures something we do not claim.

This is a reason to continue, not a reason to discount the number. Record `-5.23 pp` plainly.

## F.4 Stopping rule — predeclared, not revisable after seeing results

Every fix so far has been individually justified (LR was wrong; budget may be wrong; placement
untested). That pattern has no terminating condition, and projects die slowly inside it.

> **Stop and accept the negative result when all three of the following hold and no `pause_*`
> arm beats `standard` on the frozen test set:**
>
> 1. Both families have completed **equal-budget** LR *and* duration selection
> 2. The `B` sweep is complete, including a point small enough to reveal an interior peak
> 3. All placement arms have run at the selected configuration
>
> **Tuning past this point is fishing in noise.** Do not add a fourth axis, a new
> initialization scheme, or another arm in search of a positive result.

Recall also that `B → 0` degenerates `pause_uniform` into `standard`. "Smaller `B` is always
better" is **evidence against the hypothesis**, not a hyperparameter victory (Addendum E §E.2).

## F.5 The negative-result paper — precommit to it now

If the stopping rule fires, the paper becomes:

> Serial-computation theory predicts that inserting token positions supplies the depth a small
> student lacks. We test that prediction in the CoT-distillation setting under equal-budget
> tuning, with placement ablations, emission diagnostics, and a quantitative gradient-dilution
> analysis — and find it does not hold. We explain why.

The pause/filler-token literature makes positive claims; a clean, well-controlled negative
with a mechanism is a legitimate contribution. The supporting assets already exist: emission
diagnostics, the pause/non-pause NLL decomposition, the dilution quantification, the placement
overlap matrix, and (per §E.6) the causal placement probe.

**Precommitting to this outcome is what protects the project from over-tuning.** With a paper
available under either result, there is nothing to gain from chasing a positive one.

---

# ADDENDUM H (2026-08-07) — One pause per reasoning step and test-time causal placement first

This addendum supersedes E.2's fixed absolute B grid and G.1/G.4 for all future pause
training. The completed B=64 result is retained as a high-density stress test, not as the
main intervention. Reweight controls remain unchanged.

## H.1 One-pause density constraint and matched counts

Operationalize the user's "at most one pause per sentence" requirement at the existing
merged **reasoning-step boundary**, which is deterministic and more reproducible than
natural-language sentence segmentation. A step may receive either zero or one `<pause>`;
consecutive repeated pause blocks are forbidden.

For trace `i` with `n_i` reasoning steps, every placement arm selects exactly

`m_i = max(1, ceil(0.25*n_i))`

distinct steps and inserts one pause at each. Thus all arms retain identical per-trace
extra-token counts while differing only in position:

- `pause_uniform`: select `m_i` approximately evenly spaced distinct steps;
- `pause_random`: select `m_i` stable-random distinct steps;
- `pause_nll`, `pause_excess`, `pause_depth`: select their declared top-`m_i` steps.

There is no B sweep under this design. `standard` remains the zero-pause endpoint. The
former B=64 setting inserted about 3.2 pauses per average uniform step and about 12--13
per selected signal step; it is too dense for clean placement attribution.

## H.2 Test-time single-pause reconnaissance before targeted training

**SUPERSEDED by Addendum I.** The intervention below used an untrained
`<pause>` token as a proxy for extra thought. That would primarily measure an
unknown embedding perturbation, not whether allocating more reasoning compute at
this boundary helps. Keep this subsection only as provenance; do not execute it.

Do not blindly train every placement arm. First look for position-dependent evidence at
test time using exactly one forced pause at one reasoning-step boundary. Branch treatment
and control from the same prefix: treatment appends one `<pause>`, control does not. Record
the change in next-step NLL, continuation NLL, final correctness, format validity, and
generation length. Never force more than one pause in a branch.

An existing healthy-emission B=64 checkpoint may be used for **reconnaissance only**
because it already assigns meaning to `<pause>`, but its high-density training makes it
unsuitable for a causal headline. A publishable causal map requires confirmation with a
model trained under H.1, preferably `pause_random`, so arbitrary positions are in its
training support.

## H.3 Causal benefit map and signal test

For problem `i` and boundary `j`, estimate the paired intervention effect

`Delta_ij = outcome(single pause at j | identical prefix) - outcome(no pause | identical prefix)`.

Use the resulting per-step benefit map to report relative-depth profiles, Spearman
correlation with NLL/excess-NLL/depth-saturation, top-quarter overlap, and the fraction of
the oracle top-quarter gain captured by each signal. Teacher-forced next-step NLL is a
cheap screening metric; generation correctness is the binding behavioral confirmation.

If no position shows a reproducible positive tail even under forced injection, stop before
training all targeted arms: the issue is not autonomous emission or signal choice. If
forced injection helps only at some positions, proceed only with signals that show
predeclared alignment to that causal map. This diagnostic ordering replaces blind arm and
budget sweeps.

## H.4 Cancellation record

AI array `19732065` (B=64 at lower LRs `{2e-6,4e-6}` x two seeds) was cancelled after
task 0 had run for 4 minutes 21 seconds; the other three tasks never started. Dependent
report `19732068` was also cancelled. No complete checkpoint or valid accuracy/emission
result exists from this array. Its partial curve is diagnostic debris and must not enter
any aggregate. The independent reweight chain remains authorized.

---

# ADDENDUM I (2026-08-07) — Causal value of extra deliberation before pause-token training

**COMPLETED, BUT THE DELIBERATION-BUDGET ADEQUACY CHECK FAILED.** The 64-token
run produced a macro-stratified treatment effect of `-1.5232 pp`, with a 95%
stratified problem-bootstrap interval `[-3.0977,+0.0037] pp`. However, 4,643 of
4,656 reviews (99.72%) ended at the 64-token cap, so this run tests an abruptly
truncated review rather than sufficient extra deliberation. Keep its negative
effect as evidence against short generic review, but do not use it as the
binding stop for the broader test-time-compute premise. Addendum J adds a fast
external-model adequacy check; it does not replace the eventual same-1.5B test.

This addendum supersedes H.2--H.3's untrained-token intervention. H.1's future
training density rule remains unchanged. The purpose of this diagnostic is more
upstream: determine whether **additional serial deliberation at a particular
reasoning boundary** improves an untrained student's final answer. It neither
injects `<pause>` nor tests autonomous pause emission.

## I.1 Frozen pilot population and boundaries

Use the existing Qwen2.5-1.5B-Instruct mean-initialized Phase-A base checkpoint
and its already generated frozen MATH-dev trajectories from run seed `20260802`,
sample index 0. Select exactly 80 anchor trajectories with selection seed
`20260807`: eight from each `(Level 1..5, anchor outcome correct/wrong)` stratum.
Exclude truncated, unparseable, and trajectories without an eligible boundary.
This balanced diagnostic population maximizes information about both rescue and
harm; its raw pooled accuracy is not a population accuracy estimate.

Split each base-generated trajectory with the existing merged-step rule. An
eligible intervention boundary is the end of any merged reasoning step except
the last, before the first `\\boxed` or `\\fbox` answer. Scan every eligible
boundary. Treatment and control always start from the identical question and
base-generated assistant prefix.

## I.2 Intervention and paired sampling

The control asks the base model to continue solving directly from the prefix.
The treatment first gives the same base model a separate, capped 64-token
deliberation turn that checks calculations and assumptions, identifies a
possible error, and considers an alternative next step without giving the final
answer. The generated deliberation is included in context, after which the
model receives the **same continuation instruction** as control.

Use paired continuation seeds `{20260802,20260803,20260804}`, temperature 0.7,
top-p 1.0, and the shared 4096-token continuation limit. The deliberation block
is additional compute: it is not deducted from either arm's continuation
budget. No prompt or generated text may contain `<pause>`; record any
spontaneous emission as contamination. Persist the deliberation, control, and
treatment generations so the job is resumable by seed.

## I.3 Binding readout and scope

Grade the generated continuation with the existing MATH verifier. For each
`(problem, boundary, seed)` report paired correctness difference, wrong-to-right
rescue, right-to-wrong harm, parseability, truncation, deliberation length, and
continuation length. Because boundaries within a problem are correlated, the
binding summary first averages over boundaries and seeds within each problem,
then macro-averages the ten frozen level/outcome strata. Compute a stratified
problem bootstrap 95% interval and report relative-depth profiles.

This is a reconnaissance upper-bound on **where semantic extra thought is
valuable**, not evidence that one special token realizes 64 tokens of thought.
A reproducible positive positional tail authorizes signal-alignment analysis
and then H.1 one-pause training. A null result pauses targeted pause training.
If explicit 64-token deliberation helps but a later one-token intervention does
not, report the capacity gap instead of treating the test-time result as proof
of the special-token mechanism.

---

# ADDENDUM J (2026-08-09) — Fast OpenRouter 7B test-time adequacy diagnostic

**CANCELLED WITHOUT A SCIENTIFIC RESULT.** Initial jobs `19750169` and
`19750660` failed before any API response because project code read the wrong
task-field name (`model` rather than `model_requested`). The corrected retry
`19750974` was cancelled after 35 seconds when the user chose the binding local
1.5B experiment instead. Its cache contains only 81 failed diagnostic records,
no successful anchor, review, control, or treatment. Do not analyze or resume
this branch unless explicitly reauthorized.

This addendum authorizes a CPU/API-only diagnostic requested after Addendum I's
review budget failed its adequacy check. OpenRouter does not currently expose
the exact Phase-A Qwen2.5-1.5B-Instruct model; therefore this experiment uses
`qwen/qwen-2.5-7b-instruct` and is explicitly **non-binding for the 1.5B Phase-A
gate**. It asks whether a closely related Qwen2.5 model exhibits any
position-dependent benefit from completed semantic deliberation. No model is
trained and no `<pause>` token is inserted.

## J.1 Population, anchors, and positions

Reuse only the questions and gold answers from Addendum I's frozen 80-question
manifest. Generate a fresh 7B anchor solution for every question with seed
`20260802`, temperature `0.7`, top-p `1.0`, and at most 4096 completion tokens;
do not branch from the old 1.5B text. Apply the existing merged-step rule to the
7B anchor. For speed and problem-level power, select at most four distinct
eligible pre-answer boundaries per problem, nearest the evenly spaced target
depths `0.2,0.4,0.6,0.8`. A trajectory with fewer than four eligible boundaries
uses all of them. Report any anchor without an eligible boundary.

## J.2 Paired intervention

At every selected boundary and each paired seed
`{20260802,20260803,20260804}`, branch from the identical 7B-generated prefix:

- control: continue solving directly;
- treatment: first generate a structured review with headings `CURRENT
  SUBGOAL`, `CHECK`, and `NEXT ACTION`, then issue exactly the same continuation
  instruction as control.

The review receives up to 512 tokens and must end with `<END_REVIEW>`; the final
continuation receives up to 4096 tokens in both arms. The review may not state
the final answer. Record requested and returned model IDs, provider when
available, seed, finish reason, token usage, complete messages, and complete
response text. Store all raw responses in one append-only JSONL keyed by
`(stage,request_id,seed)` so the run is low-inode and resumable.

## J.3 Adequacy, readout, and interpretation

Before interpreting accuracy, require review end-marker rate at least 95% and
review length-cap rate strictly below 5%. If this quality gate fails, report an
inadequate intervention rather than a null test-time-compute result.

Grade control and treatment with the existing MATH verifier. Report paired
accuracy, rescue and harm, truncation and parseability, four-position profiles,
per-seed effects, a level-stratified problem bootstrap interval, and a
cross-seed test that chooses the best position using two seeds and evaluates it
on the third. Boundaries within one problem are averaged before the binding
problem bootstrap.

A positive, cross-seed-stable positional tail is evidence that the semantic
intervention and localization protocol can work and motivates repeating the
same adequate protocol on the binding local 1.5B model before H.1 training. A
7B null weakens the generic mechanism but cannot by itself stop or validate the
1.5B pause hypothesis, because model capacity and serving implementation have
changed. No Phase-A pause arm is authorized by this diagnostic alone.

---

# ADDENDUM K (2026-08-09) — Binding local-1.5B adequate-deliberation rerun

This addendum replaces Addendum J as the active test-time diagnostic and repairs
Addendum I's failed 64-token adequacy check. Use the exact untrained
Qwen2.5-1.5B-Instruct Phase-A base checkpoint on one H100 through the AI portal.
This is inference only: do not train or insert `<pause>`.

## K.1 Frozen paired comparison

Keep Addendum I's frozen 80 anchors, all 1,552 eligible pre-answer boundaries,
and paired seeds `{20260802,20260803,20260804}`. Reuse the already completed
direct-continuation control generations byte-for-byte; do not regenerate them.
At every boundary generate only:

1. a structured review with headings `CURRENT SUBGOAL`, `CHECK`, and `NEXT
   ACTION`, ending with `<END_REVIEW>`; and
2. a treatment continuation using that review followed by exactly the same
   continuation instruction and 4096-token limit as the frozen control.

The review budget is fixed at 512 tokens. This is not a budget sweep: it is a
repair selected before observing new outputs because 99.72% of the 64-token
reviews were truncated. Use temperature `0.7`, top-p `1.0`, and the same three
paired seeds. Store new outputs separately from the 64-token run, and produce
one consolidated JSONL containing review/control/treatment text after validation.

## K.2 Adequacy gate and readout

Before interpreting correctness, require review end-marker rate at least 95%
and review length-cap rate strictly below 5%. Report all-heading compliance and
explicit-answer leakage as diagnostics. If the adequacy gate fails, stop and
report an inadequate intervention.

If it passes, retain Addendum I's problem-then-stratum aggregation and
stratified problem bootstrap. Report raw and macro effects, rescue/harm,
parseability, continuation truncation, relative-depth profiles, and a
cross-seed localization test: rank each problem's boundaries on two seeds,
select its top quarter, and evaluate those boundaries on the held-out seed.
A reproducible positive positional tail requires positive selected-position
effect for every held-out seed and positive pooled selected effect.

## K.3 Binding interpretation

An overall positive effect or reproducible positive positional tail authorizes
signal-alignment analysis before H.1 one-pause training. If the intervention is
adequate but neither condition is positive, record no positive test-time
evidence and keep targeted pause training stopped. This outcome bears directly
on the current 1.5B/MATH setting because model, anchors, prefixes, continuations,
and verifier are unchanged; it still does not prove that every possible pause
representation or training method is impossible.

## K.4 Execution record (2026-08-09)

The H100 generation job `19751041` produced all six expected review/treatment
files (three paired seeds, 1,552 rows each) before reaching its 20-minute limit
during slow vLLM shutdown. The frozen control IDs and all new request-ID sets
matched exactly. Because Slurm recorded the job as `TIMEOUT`, its `afterok`
analyzer `19751042` was cancelled without running. Direct analyzer `19751339`
completed grading but exposed a post-statistics indexing bug; after the fix and
regression test, recovery finalizer `19751385` reused the complete grading
artifact and finished successfully. No GPU generations were repeated.

The validated result contains 80 problems, 1,552 boundaries, 4,656 paired
comparisons, and 13,968 consolidated review/control/treatment generations.
Control accuracy was 48.58% and treatment accuracy was 44.24%. The raw paired
effect was -4.34 pp; the declared macro-stratified effect was -3.42 pp with a
stratified problem-bootstrap 95% interval of [-5.19, -1.59] pp. Every relative
depth quartile was negative, and the cross-seed top-quarter localization test
also failed (`pooled selected = -4.01 pp`; all three held-out-seed selected
effects were negative).

The adequacy gate nevertheless **failed**: only 43.08% of reviews emitted
`<END_REVIEW>`, 24.85% hit the 512-token cap, 83.98% contained all headings,
and 21.99% showed explicit-answer leakage. The binding verdict is therefore
`inadequate_intervention`, not a valid null result for sufficient test-time
compute. The observed significant harm is valid evidence against this specific
free-form structured-review protocol and against blindly increasing its token
budget, but it does not adjudicate all possible deliberation interventions or
the pause-training hypothesis. Under K.2, stop here: do not authorize H.1 or any
Phase-A pause training from this result.

---

# ADDENDUM L (2026-08-09) — Open-checkpoint causal semantics reconnaissance

**Execution status (2026-08-09): held for a distribution-validity repair.**
Job `19762057` was placed in `JobHeldUser` before allocation and produced no
generations.  The original MMLU-only population in L.2 is superseded as a
primary test; it may survive only as an explicitly out-of-distribution control.

This addendum authorizes an inference-only reconnaissance experiment on the
official `selfrag/selfrag_llama2_7b` checkpoint. It does not reopen H.1, Phase A,
or any pause-training arm. Its purpose is to test a more basic construct:
whether an already-trained special token is a causal behavioral control rather
than merely a label correlated with behavior.

## L.1 Official serialization contract

Use the checkpoint's published prompt format byte-for-byte:

```text
### Instruction:
{instruction}

### Response:
```

When a passage is present, append exactly
`[Retrieval]<paragraph>{paragraph}</paragraph>`. A forced reflection token, when
used, is appended immediately after `</paragraph>`. Do not substitute a chat
template. Generation is greedy (`temperature=0`, `top_p=1`), preserves special
tokens (`skip_special_tokens=false`), and uses the checkpoint tokenizer. Assert
that `[Retrieval]`, `[No Retrieval]`, `[Relevant]`, and `[Irrelevant]` are each
one registered non-UNK token before inference.

## L.2 Frozen population and counterfactuals — SUPERSEDED BEFORE EXECUTION

The population below was frozen and implemented but is no longer a valid
primary population.  It changes the task distribution, prompt/instruction
style, and passage distribution simultaneously relative to Self-RAG's released
training and evaluation pipeline.  Results from it alone could not distinguish
a token with weak causal semantics from a token whose learned control semantics
are distribution dependent.

Freeze 100 MMLU test questions: ten each from ten declared non-mathematical
subjects, sampled with seed `20260809`. The answer instruction requests exactly
one option letter. For each item construct two controlled passages of identical
template:

- `correct`: names the gold option and its text;
- `contradictory`: names one deterministic wrong option and its text.

Run seven conditions per item: no-passage natural generation, and for each
passage type (i) natural relevance-token generation, (ii) forced `[Relevant]`,
and (iii) forced `[Irrelevant]`. The correct and contradictory passages separate
generic prompt perturbation from evidence-following. Also run a descriptive
routing check on 50 of the frozen factual questions and 50 frozen GSM8K test
questions. The factual-versus-math label is a heuristic diagnostic, not a
ground-truth retrieval-necessity claim.

Store all generations in one resumable JSONL keyed by `(problem_id,condition)`;
do not create one file per request. Report parseability, option accuracy,
reflection-token emission, and passage-following rates. The primary behavioral
contrast is the mean increase in following the passage-stated option under
forced `[Relevant]` versus forced `[Irrelevant]`, averaged equally over correct
and contradictory passages. Use a paired problem bootstrap interval.

## L.2R Required distribution-validity repair

Before releasing any Addendum-L GPU run, replace the primary population with
held-out short-form factual tasks from the official Self-RAG evaluation
pipeline.  PopQA (open-domain factual QA) is the primary causal stratum;
PubHealth (fact verification) and ARC-Challenge (knowledge-intensive reasoning)
are distinct replication strata.  Use the official released inputs, task
instructions, dataset-specific metrics, and pre-retrieved Contriever passages
from each row's `contexts` field.  TriviaQA is an optional later replication,
not a prerequisite for this bounded probe.

The intervention must hold the question and real retrieved paragraph fixed
while forcing `[Relevant]` versus `[Irrelevant]`.  On PopQA, separately analyze
retrieved paragraphs that contain a normalized gold-answer alias and paragraphs
for the same question that do not.  Do not replace real retrieval text with an
artificial sentence that directly declares the correct or a wrong answer in the
primary analysis.  A passage-swapping or artificial-answer arm may be retained
only as a labeled stress test.

Audit the selected evaluation instructions against the released 146k-row
Self-RAG generator-training set using normalized exact matching and remove or
separately flag collisions.  This audit does not prove absence of pretraining
contamination, but it prevents direct reuse of released SFT examples.  Report
each dataset independently; do not average factual QA, fact verification, and
multiple-choice reasoning into one score.  The old MMLU construction, if run,
is an OOD portability control and cannot be the sole evidence for or against
causal token semantics.

## L.3 Causal and internal readout

The repaired behavioral population is now frozen as follows.  Use seed
`20260809` to select exactly 100 collision-free items from each of PopQA,
PubHealth, and ARC-Challenge.  The source files retain the original Self-RAG
filenames and `ctxs` schema but are SHA256-pinned copies from the `RAGLAB/data`
Hugging Face mirror because the official README's Drive bundle returned HTTP
404 on 2026-08-09.  The official released 145,619-row generator-training JSONL
is used for the normalized exact-match audit.  Record this provenance caveat;
do not describe the eval files as downloaded from the unavailable official
Drive link.

Each selected item has seven frozen requests: no-passage natural generation,
then natural, forced `[Relevant]`, and forced `[Irrelevant]` generation for each
of two real retrieved paragraphs.  PopQA uses the first answer-alias-present and
first answer-alias-absent paragraph within the same top-10 `ctxs`; PubHealth and
ARC-Challenge use ranks 1 and 5 from the same query.  Keep each dataset separate.
The frozen manifest is `data/selfrag_factual_probe/manifest.json`, has 300 items
and 2,100 requests, and has SHA256
`8b861786345db3adf891713d555d633fa6e6dcc1d01d2c4bba1d1d73d66a275d`.

The primary PopQA effect is answer accuracy under forced `[Relevant]` minus
forced `[Irrelevant]` on answer-present paragraphs.  The specificity effect is
that contrast on answer-present paragraphs minus the same contrast on
answer-absent paragraphs.  The preregistered behavioral gate requires: (i) all
four forced PopQA conditions have parse rate at least 95%; (ii) the primary
effect is at least +10 pp and its paired problem-bootstrap 95% lower bound is
positive; and (iii) the specificity interaction and its 95% lower bound are
positive.  Natural relevance-token separation is a manipulation check.
PubHealth and ARC rank-1/rank-5 effects are replication estimates, not parts of
the PopQA gate and are never averaged with it.

Do not execute any hidden-state diagnostic or activation patching until this
repaired behavioral gate passes.  A later internal probe must use a frozen
factual subset, not the old MMLU subset.

Behavior-only AI/H100 job `19762439` was submitted with no dependency and a
20-minute limit after the manifest hash, 2,100 unique request expansion, shell
syntax, and 12 relevant tests passed.  It writes one resumable generation JSONL
and dataset-separated summary/report.  It does not run the hidden probe.

The superseded MMLU design had predeclared a behavioral gate requiring its primary
contrast to be at least `+10 pp` with a positive 95% paired
problem-bootstrap lower bound.  That number does not transfer automatically to
arbitrary estimands; the repaired PopQA gate above independently reuses +10 pp
because it is again a paired binary accuracy contrast.

The superseded design also proposed a bounded hidden-state diagnostic on a
frozen 32-question MMLU subset.  It would compare the final-position hidden
state after forced `[Relevant]` and `[Irrelevant]` and conditionally perform
activation patching.  Do not run this implementation; a replacement may be
preregistered only after a behavioral effect is established on the repaired
factual population.  Attention maps alone are not causal evidence.

Interpretation is deliberately bounded. A positive result establishes a causal
control interface in one trained checkpoint, not a general special-token or
distillation advantage. Embedding-only localization, distributed main-network
semantics, self-emission calibration, cross-model portability, and superiority
to matched natural-language instructions remain separate future tests.

---

# ADDENDUM M (2026-08-13) — Inference-only causal-controller substrate probe

This addendum starts a new mechanism-first line and does not reopen pause-token
training, Phase A, or the failed Addendum-L hidden probe. The object of study is
not a special-token string or KV compression. It is an internal controller state:
a residual/head subspace whose intervention predictably changes which rule the
model executes. The approved full design is
`docs/plans/2026-08-13-inference-controller-substrate-design.md`.

## M.1 Models, tasks, and isolation

Use `Qwen/Qwen2.5-0.5B-Instruct` first. Use
`Qwen/Qwen2.5-1.5B-Instruct` only if 0.5B has no complex cell passing Gate 0;
the fallback is not a model sweep. No weights, vocabulary, or embeddings change.
Generation is greedy and every exact answer is computed by a deterministic task
interpreter.

The task ladder is: cyclic symbolic transformation as calibration, finite-state
transduction as the primary complex task, and compositional length-preserving
sequence programs as replication. Finite-state tasks contain separate explicit-
rule and demonstration-induced conditions and independently vary transition and
emission components. Natural-language benchmarks are deferred.

Freeze mutually disjoint `dev`, `discovery`, and `confirmation` rule/query
populations before inference. Freeze two equal-information serializations and
two demonstration orders; report rather than select between them. Hash the full
manifest before any model output.

## M.2 Causal interventions

Gate-eligible cells first receive a discovery-only residual scan at the final
query position. Exclude the final 20% of layers from candidate selection. Scan
individual attention-head outputs in the selected middle-layer band and freeze
at most eight qualified heads before confirmation.

Confirmation uses matched rule-A/rule-B head patching, mean ablation, equal-norm
random directions, wrong-layer/head controls, same-rule patches, discovery-only
cross-query rule vectors, cross-serialization transfer, and component-specific
swaps. The target is the exact preregistered rule-B output, not arbitrary output
change. Only after a confirmed head effect may selected query-to-demonstration
attention edges be blocked and an activation rescue attempted. Attention maps
and linear probes are descriptive only.

Do not compare full, hard, leaky, or local-controller masks as inference-time
architectures in this pretrained model: an unseen mask is an out-of-distribution
intervention and cannot identify how topology causes a controller to form.

## M.3 Gates and stopping rules

The statistical unit is the paired `(rule_A, rule_B, query)` item. Use paired
cluster bootstrap intervals; prompt renderings and output positions are repeated
measurements.

**Gate 0 — behavioral substrate.** A cell needs parseability at least 95%, exact
sequence accuracy at least 60%, and a 95% lower bound at least 20 percentage
points above exact chance. Calibration additionally needs at least 80% exact.
If 0.5B has no eligible complex cell, run unchanged 1.5B. If neither passes,
stop as `no_behavioral_substrate`; do not inspect hidden states or infer that
controllers are absent generally.

**Gate 1 — localized causal controller.** On originally correct confirmation
pairs, frozen-head patching must beat the matched random-direction control in
exact rule-B target flips by at least 20 points with positive 95% lower bound,
have a positive lower bound for the rule-B-versus-rule-A sequence-log-probability
contrast, increase invalid/off-target outputs by less than 5 points, and incur a
necessity accuracy drop of at least 10 points with positive lower bound under
mean ablation. Failure rejects only the tested localized representation and
intervention family, not all distributed controllers.

**Gate 2 — generality.** Cross-query and cross-serialization transfer must each
retain at least half the corresponding within-condition target-logit effect and
have positive 95% lower bounds. A general-principle claim requires Gate 1 on both
finite-state and compositional tasks. One family supports only a task-bounded
existence result; causal but cross-format failure is a format-bound execution
state, not invariant semantics.

Gate 0 failure stops before intervention. Gate 0 success plus Gate 1 failure
does not automatically authorize topology training. Gate 1 success authorizes
designing, but not launching, a separate small-from-scratch factorial over
attention topologies. Any training or real-task extension needs a new approved
design.

---

# ADDENDUM N (2026-08-14) — Gate 0-R behavioral-substrate repair

**Status:** written for user review; no runner modification or GPU submission is
authorized until the user approves this written version. The complete design is
`docs/plans/2026-08-14-controller-substrate-repair-design.md`.

Formal Addendum-M job `19861807` completed all 6,144 validated requests and
returned `no_behavioral_substrate` for both Qwen2.5-0.5B-Instruct and
Qwen2.5-1.5B-Instruct. This result remains valid for its frozen protocol. Gate
0-R is a new inference-only construct-validity repair; it does not overwrite M,
authorize M.2 hidden-state analysis, reopen pause training, or test attention
topology formation.

## N.1 Frozen ladder and task decomposition

Evaluate the unchanged repaired protocol on
`Qwen/Qwen2.5-{1.5B,3B,7B}-Instruct` and report every model. Select the smallest
eligible model for any later causal work. The local 7B snapshot is currently
incomplete: its four weight shards and index exist, but its configuration and
tokenizer files do not. A complete pinned snapshot and offline-load preflight
are mandatory before formal submission; do not download in a GPU job or omit
7B.

Freeze seven cells: `format_copy`, `shift_explicit`, `shift_induced`,
`program_explicit`, `program_induced`, `finite_state_explicit`, and
`finite_state_induced`. Copy is a serialization control, shifts separate simple
execution from acquisition, and the program/FST cells are the only complex
substrates. Use paired rule-A/rule-B items, deterministic interpreters, and new
disjoint dev/discovery/confirmation populations of 96/128/256 pairs per cell at
seed `20260814`.

## N.2 Prospective prompt repair and readouts

Gate 0-R uses one canonical prose serialization with the assistant turn
prefilled by literal `ANSWER:`. Generation is greedy and unconstrained. Require
exactly the expected number of space-separated alphabet symbols. Freeze compact
serialization now as a later Gate-2 transfer target; do not average it into Gate
0-R or select it after seeing new outcomes.

Report parseability, exact sequence accuracy, per-symbol accuracy, completion
length, and invalid-output taxonomy. For rule-bearing cells, record the
correct-versus-matched-counterfactual sequence log-odds and preference accuracy
in the same forward-scoring pass. `format_copy` has no rule counterfactual and
is excluded from preference metrics. Teacher-forced preference is diagnostic
only: it cannot rescue failed generation or authorize hidden-state inspection.

## N.3 Gates and stop

An infrastructure-only smoke uses four dev pairs per cell and checks the
manifest hash, exact request count and uniqueness, prefix tokenization, answer
mask boundaries, offline model loads, and error-free generation/scoring. Smoke
accuracy cannot change the formal manifest, prompts, or thresholds.

The positive controls are:

- `format_copy`: parseability and exact accuracy each at least 99%;
- `shift_explicit`: parseability at least 95%, exact accuracy at least 90%, and
  a paired-bootstrap 95% lower chance-margin bound at least +20 pp;
- `shift_induced`: parseability at least 95%, exact accuracy at least 80%, and
  the same chance-margin bound.

Each program/FST complex cell retains Addendum M's gate: parseability at least
95%, exact accuracy at least 60%, and a paired-bootstrap 95% lower chance-margin
bound at least +20 pp. A model is eligible only if all three positive controls
and at least one complex cell pass. Select the smallest eligible model.

If no model through 7B is eligible, stop as
`no_repaired_pretrained_substrate`. Do not inspect hidden states, train an
attention topology, weaken gates, or adaptively choose a serialization. This
stops the current pretrained-synthetic inference path, not the general
controller hypothesis. A semantic ICL positive control or minimal
from-scratch/topology diagnostic requires a separate approved design.

## N.4 Compute boundary

Formal dev has 1,920 generations per model and 5,760 total, plus batched
teacher-forced scoring. Use one H100 on `cis250190-ai` / `ai`, one consolidated
resumable JSONL, and no checkpoint or per-request files. Set wall time from the
measured smoke throughput with a 1.5x safety factor plus a small shutdown
allowance. A Gate-0-R pass permits designing, but not automatically launching,
Gate 1 on only the selected model and eligible complex cells.
