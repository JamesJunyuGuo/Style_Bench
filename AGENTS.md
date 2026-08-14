# Agent Instructions for the StyleBench Workspace

## Scope and instruction priority

These instructions apply from this workspace root downward. The nested `verl/`
checkout has its own `verl/AGENTS.md`; follow both files when inspecting that
checkout, with the nearer file taking precedence for upstream contribution rules.

Read project documents in this order:

1. `SPEC_01.md` — authoritative experimental design and gates.
2. `HANDOFF_CODEX.md` — execution summary and environment boundaries.
3. `PROPOSAL.md` and `LITREVIEW.md` — background only.

If the documents disagree, `SPEC_01.md` wins. In particular, `PROPOSAL.md` and
parts of `LITREVIEW.md` describe an older reasoning-style-distillation direction;
do not execute that design unless the user explicitly replaces `SPEC_01.md`.
`PLAN.md` is obsolete by its own header.

## Active research question

The active pilot tests whether adding serial-compute positions with one `<pause>`
token type can outperform reweighting supervision at the same reasoning-step
positions, and which student-specific placement signal best identifies those
positions. Downstream evaluation adjudicates every signal; do not prefer or tune
toward a desired result.

The work covered by the handoff is Stages 1–3. SPEC Addendum C supersedes the
original pilot cell: Phase A is now Qwen2.5-1.5B-Instruct trained on retained
full-difficulty MATH traces and evaluated in-domain on MATH-500. Phase B is not
authorized until both ordered pilot gates pass and the user explicitly approves it.

## Research reasoning and epistemic discipline

- Treat every idea from the user or an agent as a hypothesis to test, not a
  conclusion to defend. Do not agree merely because the user proposed it. State
  disagreements directly and explain the evidence and trade-off.
- Before launching a new experimental family, report: existing supporting
  evidence, the strongest counterargument, hidden assumptions and confounds,
  the cheapest discriminating or falsifying experiment, and the result that
  would make us abandon or revise the idea. Clearly distinguish verified fact,
  inference, and proposal.
- SFT and weighted-SFT data construction must have an explicit causal or
  mechanistic rationale. Motivation alone, an attractive narrative, or a
  correlational placement score is insufficient.
- Whenever a construct-valid test-time analogue exists, run an inference probe
  before expensive training. Test the aggregate effect, positional
  heterogeneity, and cross-seed reproducibility. Derive any training placement
  policy on data disjoint from the final evaluation set; guard against
  evaluation leakage, adaptive prompt search, and winner's curse.
- A sufficiently powered, adequate, and construct-valid negative test-time
  result normally stops the corresponding training proposal. An inadequate
  intervention is neither positive evidence nor a binding null, and it is not
  permission to keep changing prompts or budgets until a favorable result
  appears.
- Test-time evidence is a strong default prerequisite, not an absolute veto.
  A minimal training diagnostic may proceed after a negative or unavailable
  inference probe only if the train-test mechanism mismatch is stated
  concretely (for example, an untrained special token has no learned semantics),
  with a preregistered prediction, success threshold, compute cap, and stopping
  rule. Do not silently use this exception to rescue a favored hypothesis.
- Prefer the smallest experiment that separates competing explanations. Do not
  launch broad arm grids while the intervention, measurement, or causal premise
  is unresolved. Preserve negative results and failed gates as first-class
  evidence.
- `SPEC_01.md` remains authoritative for concrete frozen experiments and gates.
  If these general principles imply a design change, update and obtain approval
  for the SPEC before executing the changed experiment.

## Non-negotiable experimental boundaries

- Do not modify anything under `verl/`. Put project code under root-level paths
  such as `src/data/`, and use verl's external custom-dataset hook.
- Do not modify, clone, or install packages into
  `/anvil/projects/x-cis250190/software/envs/verl`. If a dependency is missing,
  stop and report it. `trl` is intentionally absent.
- Never print, copy, or persist the value of `OPENROUTER_API_KEY`; reference the
  environment variable by name only.
- Keep the mandatory arms: `base`, `standard`, `reweight_nll`,
  `pause_uniform`, `pause_random`, `pause_nll`, `pause_excess`, and
  `pause_depth`.
- In Phase A, every arm has exactly 2 run seeds. Trained arms use independent
  training seeds; `base` uses the two corresponding evaluation seeds on its one
  untrained checkpoint. Do not decide either gate from a single seed. This is
  required by the seed-sensitive degradation observed in the `w_p=0.2` probe.
- SPEC Addendum E deletes `pause_nll_lrcomp`, `C`, `w_p_min`, the pause-weight
  probe, and sanity check 3. Every pause token has unit loss weight (`w_p=1`).
- All arms, including `base` and non-pause arms, must use the tokenizer resized
  with exactly one `<pause>` special token. Initialize its input and output
  embeddings to the mean of the existing embedding matrix.
- Select the top 25% of steps per trace for signal-based arms. Match random and
  uniform counts as specified. Signals are computed separately for each student.
- Match training arms on optimizer steps, not epochs, but do not force LR to be
  shared across method families. SPEC Addendum D gives standard, pause, and
  reweight exactly two dev-evaluated LR candidates with 2 seeds each. The
  original grids standard `{2e-7,2e-6}` and pause `{2e-6,2e-5}` were withdrawn
  before their disputed cells ran: `2e-7` was unsupported and excessively small,
  while the pause `2e-6` point was already known not to emit. Keep `2e-6` as the
  standard anchor and `2e-5` as the emission-validated pause anchor;
  `standard@2e-5` is forbidden. Freeze plausible replacement candidates before
  observing their outputs and preserve the equal candidate/seed budget. Select family LR on its neutral tuning arm, then sweep standard
  duration `{114,228,342}` and carry the selected optimizer-step count to every
  trained arm. Addendum H supersedes the fixed-B axis: every step receives at
  most one pause and every placement arm selects the same
  `m_i=max(1,ceil(0.25*n_i))` distinct steps per trace. Do not run a B sweep.
  Emission rate, emitted pause count, and cap activations remain diagnostics,
  not a weight-calibration gate.
  Sweep `lambda in {2,4,8}` only on 2-seed `reweight_nll` at the selected
  reweight LR. MATH-500, GSM8K, MMLU, and IFEval never select hyperparameters.
- Do not average the four evaluation roles together: in-domain, transfer,
  negative control, and regression guard must remain separate.
- Record all failures and deviations, including rejected teacher traces,
  low retention, divergence, unparseable or truncated outputs, and pause-loop
  cap activations. A failed arm is data, not permission to omit it.

## Required gates

Before any real training run, run and report the two retained `SPEC_01.md` section 2.3
sanity checks:

1. A uniform float mask of 1.0 matches the default integer-mask loss.
2. A non-uniform float mask changes the loss.
Use `DatasetPadMode.NO_PADDING` and assert it at runtime. Emit `loss_mask` as
`torch.float32`. Pause tokens use the same unit loss weight as other supervised tokens.

After Phase A, first require `standard` to beat `base` by a clear margin on the
selected 1.5B/MATH pilot. If this precondition fails, report the precondition failure and stop;
do not draw a conclusion about the pause hypothesis. Only if it passes, test
whether any `pause_*` arm beats `standard` at the selected B; otherwise report the null
and stop. Even if both gates pass, Phase B still requires explicit approval.
Phase B's capacity ladder is 0.5B / 1.5B / 3B / 7B and tests the revised,
left-shifted inverted-U effect. MATH standard transfer was +5.32 pp at 1.5B
and -1.08 pp at 3B; these are not pause effects, but they move the viable
window to 1.5B or lower. The truncated 0.5B point is a required turning-point
measurement and must be repaired after Phase A, not left as a low-end anchor.

## Verified verl integration map

The following was checked against nested checkout commit `e3573545` on
2026-08-01. Re-verify if the checkout moves.

- `verl/verl/trainer/sft_trainer.py`
  - `SFTTrainer` is the model-engine SFT trainer launched with `torchrun`.
  - `create_sft_dataset` loads `data.custom_cls.path` and `.name` through
    `load_extern_object`, so project code can supply a dataset without patching
    verl.
- `verl/verl/workers/utils/losses.py::sft_loss`
  - In `NO_PADDING`, it left-shifts the jagged `loss_mask` and passes it to
    `masked_sum`.
  - In padded mode, it converts `response_mask` to Boolean, which destroys
    numeric weights.
- `verl/verl/utils/torch_functional.py::masked_sum`
  - It accepts Boolean or numeric masks and computes `(valid_values * mask).sum()`.
- `verl/verl/workers/engine/fsdp/transformer_impl.py`
  - `batch_num_tokens` is the distributed sum of `data["loss_mask"]`, so the SFT
    objective is normalized by total weight. Equivalent normalization exists in
    the other current engine implementations.
- `verl/verl/utils/dataset/multiturn_sft_dataset.py`
  - The default assistant `loss_mask` comes from `torch.ones_like(attention_mask)`
    and is therefore integer-valued.
- `verl/verl/utils/dataset/dataset_utils.py`
  - `SFTTensorCollator` creates jagged nested tensors for `NO_PADDING`.
- `verl/verl/trainer/config/sft_trainer_engine.yaml`
  - Current defaults include `data.pad_mode: no_padding` and the external
    `custom_cls` fields.
- `verl/examples/sft/gsm8k/run_qwen2_5_0_5b_fsdp.sh`
  - Current Qwen2.5-0.5B FSDP launch reference; it uses `torchrun -m
    verl.trainer.sft_trainer` and Hydra overrides.

The SFT data path is therefore:

`project dataset -> SFTTensorCollator -> TrainingWorker/model engine -> sft_loss`

Use the existing loss. Do not introduce a replacement loss implementation.

## Environment, Slurm, and storage

- Activate the shared environment with `module load conda` and
  `conda activate "$CONDA_PATH""verl"`.
- Use the `anvil-hpc` skill for every Slurm script and Anvil job operation.
- Stage 1 teacher calls are CPU-only: account `cis250190`, partition `shared`,
  16 CPUs, 1 hour. Cache every raw response by `problem_id` so retries are
  resumable and do not repeat API spend.
- All GPU work uses the AI portal: H100 on `cis250190-ai` / `ai`. Do not submit
  this project to the GPU portal. Batch multiple arms per job.
- Keep logs under root-level `logs/`. Make every job resumable or cheap to rerun.
- Scratch files can disappear after 30 days without access. Tar completed
  checkpoints and move them to `/anvil/projects/x-cis250190/`; do not leave loose
  checkpoint shards on scratch.

## Git and workspace safety

- `verl/` is its own Git repository. Scope its checks explicitly, for example
  `git -C verl status --short --branch`.
- The workspace root resolves to a much broader Git top-level at
  `/anvil/scratch/x-jguo7`; broad root Git status is noisy and potentially
  misleading. Do not stage, commit, reset, clean, pull, or push unless the user
  explicitly requests it and the exact repository scope is confirmed.
- Preserve user changes and artifacts. Never use destructive Git or filesystem
  commands to clean unrelated state.

## Current execution status

As of 2026-08-09:

- SPEC Addendum L's original MMLU-only causal-semantics probe is superseded as a
  primary test because task, prompt, and artificial-passage distribution shift
  were confounded with token semantics.  Job `19762057` was put in
  `JobHeldUser` before allocation and has produced no generations; do not
  release it.  Its manifest (100 MMLU plus 50 GSM8K routing controls, seed
  `20260809`, SHA256
  `b5a944b99554ce36f56c694615084c20245fa8f68f7511a2adbd401b9d0e0bcb`)
  is retained only as provenance and a possible OOD control.  Before any new
  Addendum-L run, preregister a repaired primary test using official held-out
  PopQA, PubHealth, and ARC-Challenge inputs, task formats, dataset metrics, and
  released Contriever `contexts`; keep each dataset separate, audit normalized
  exact collisions against the released Self-RAG generator-training data, and
  force `[Relevant]` versus `[Irrelevant]` while holding the real question and
  paragraph fixed.  This repair is prepared: seed `20260809`, 100 items each
  from PopQA/PubHealth/ARC-Challenge, 300 total items and 2,100 requests.  The
  manifest is `data/selfrag_factual_probe/manifest.json`, SHA256
  `8b861786345db3adf891713d555d633fa6e6dcc1d01d2c4bba1d1d73d66a275d`;
  the complete data audit is `results/selfrag_factual_probe_data_prep.md`.
  Normalized exact matching found no selected-item collision with the official
  145,619-row released generator-training JSONL.  Eval files are pinned
  `RAGLAB/data` mirrors of the original filenames/schema because the official
  Drive link returned HTTP 404; disclose this provenance.  The PopQA gate uses
  the answer-present forced-token effect and its answer-present-minus-absent
  specificity interaction.  Do not run the old hidden-state probe or activation
  patching; a factual hidden probe is allowed only if the repaired behavior gate
  passes.  Behavior-only AI/H100 job `19762439` was submitted with no dependency
  and a 20-minute limit after 12 tests passed; it expands the manifest to 2,100
  unique requests and writes one resumable JSONL.  The superseded job `19762057`
  remains in `JobHeldUser` and must not be released.

- SPEC Addendum H supersedes the fixed-B pause design for future training. Every
  reasoning step may receive at most one pause; each arm selects exactly
  `m_i=max(1,ceil(0.25*n_i))` distinct steps per trace. Do not run a B sweep or
  revive high-density repeated-pause blocks. E/G remain historical provenance;
  F's success bar, tuning ledger, and stopping discipline remain binding.
  Every pause token has unit loss weight. Do not run or revive `C`, `w_p_min`, a
  pause-weight probe, sanity check 3, dilution compensation, or `pause_nll_lrcomp`.
  Record pause/non-pause token losses and the forced-injection `pause_uniform`
  evaluation during Phase A. Predeclare that placement differences below roughly
  1.5--2 pp are unresolved at the current sample size.
- SPEC Addendum I's local 1.5B 64-token deliberation diagnostic completed on
  jobs `19733008 -> 19733009`. It used 80 anchors, 1,552 boundaries, and three
  paired seeds. The macro-stratified effect was -1.5232 pp with 95% interval
  [-3.0977,+0.0037] pp, but 4,643/4,656 reviews (99.72%) hit the 64-token cap.
  Interpret it as evidence against abruptly truncated generic review, not a
  binding test that sufficient extra computation cannot help.
- SPEC Addendum J was cancelled without a scientific result. Jobs `19750169` and
  `19750660` failed before any API call because code read `task["model"]`
  instead of the stored `model_requested`; corrected retry `19750974` was then
  cancelled after 35 seconds when the user chose the binding local model. Its
  cache has 81 error rows and zero successful responses. Do not resume it.
- SPEC Addendum K's binding local-1.5B 512-token deliberation diagnostic is
  complete. H100 job `19751041` generated all expected rows before timing out
  only during slow vLLM shutdown; its `afterok` analyzer `19751042` therefore
  never ran. Direct analyzer `19751339` finished grading but failed in a
  post-statistics indexing bug; fixed recovery finalizer `19751385` reused that
  grading and completed. The validated result has 80 problems, 1,552
  boundaries, 4,656 pairs, and 13,968 consolidated generations. Control was
  48.58%, treatment 44.24%; the macro-stratified delta was -3.42 pp with 95%
  CI [-5.19,-1.59] pp, all depth bins were negative, and cross-seed selected
  positions pooled at -4.01 pp. However only 43.08% of reviews emitted
  `<END_REVIEW>` and 24.85% hit the 512-token cap, failing the preregistered
  adequacy gate (>=95% marker, <5% cap). Binding verdict:
  `inadequate_intervention`, not a sufficient-compute null. Do not authorize
  H.1 or Phase-A pause training; the result supports stopping blind token-budget
  increases for this free-form review protocol. Authoritative artifacts are
  `results/extra_deliberation_scan_1p5b_math_512/{summary.json,report.md,all_generations.jsonl}`.
- SPEC Addendum D supersedes the all-family shared-LR rule. Standard, pause, and
  reweight each receive two declared LR candidates with two seeds on frozen dev;
  nominal pause-placement arms then share the one selected pause LR and B. Frozen
  grids at the selected duration are standard `{2e-6,4e-6}`, pause
  `{1e-5,2e-5}` on `pause_uniform,B=64`, and reweight `{2e-6,4e-6}` on
  `reweight_nll,lambda=4`. No arbitrary 95% emission threshold selects LR, but
  zero emission is an implementation failure. `standard@2e-5` is forbidden and
  was never submitted.
- The corrected two-seed standard duration sweep is complete on the frozen
  500-problem MATH dev set at three samples/problem. Pooled accuracies at
  114/228/342 optimizer steps were 49.17%/51.33%/52.60% versus the common base
  at 44.17%; the predeclared dev selector chose 342 steps. Carry 342 steps to
  every trained arm. This is dev selection, not the final base-vs-standard gate.
- CPU job `19721937` constructed all 15 exact fixed-B parquets (five pause
  placements x `B={32,64,128}`), each with 6434 rows and `w_p=1`. Its Slurm
  state is FAILED only because the wrapper compared jq's numeric `1.0` to the
  string `1`; the manifest and all parquets passed subsequent validation, and
  the wrapper check is repaired. Do not rebuild these datasets unnecessarily.
- On 2026-08-07 the user approved the first 342-step family-LR batch. AI array
  `19727499` runs only `standard@4e-6` for the two true seeds; reuse the completed
  `standard@2e-6` 342-step cell. AI array `19727501` runs the equal-budget pause
  grid `pause_uniform,B=64` at LRs `{1e-5,2e-5}` x two true seeds, with unit
  pause weights. It also records emission, emitted count/B, cap activations, and
  final-checkpoint teacher-forced pause/non-pause NLL on a deterministic 64-row
  training sample. CPU selector `19727505` has
  `afterok:19727499:19727501` and writes the family choices. Requested limits are
  1:10 and 1:15 based on the observed 342-step runtime. Do not submit B=32/128,
  nominal placement arms, reweight, or final Phase-A comparisons until this
  selector is reviewed.
- The selector completed successfully: standard selected `4e-6` (53.20% dev) and
  the initial pause grid selected its lower boundary `1e-5` (47.97% dev at B=64).
  Despite 100% emission, final pause/non-pause NLL about 0.0408/0.0375, and less
  than 0.2% truncation, B=64 trails selected standard by 5.23 pp. Addendum G now
  requires a lower pause-LR extension `{2e-6,4e-6}` x two seeds before any B
  sweep. Those runs must log online pause/non-pause NLL for all 342 steps. The
  exact MATH supervised-token N distribution and pure-dilution LR prediction
  must be written before the lower-LR jobs become eligible. Do not let later
  selection erase the current -5.23 pp fact.
- Addendum-G/reweight jobs were submitted as a fail-closed graph on 2026-08-07.
  CPU job `19732064` builds the three 1.5B/MATH reweight parquets, records all
  6434 supervised response-token counts, and freezes the B=64 dilution prediction.
  Both AI arrays depend on it: `19732065` runs pause_uniform B=64 at lower LRs
  `{2e-6,4e-6}` x two seeds and logs online pause/non-pause NLL for all 342 steps;
  `19732067` runs reweight_nll lambda=4 at LRs `{2e-6,4e-6}` x two seeds. CPU
  report `19732068` follows the pause array but does not release the B sweep.
  The reweight chain is `19732067 -> 19732070 -> 19732072 -> 19732073`: select
  LR, run lambda `{2,8}` x two seeds while reusing lambda=4, then select lambda.
  Pause/reweight AI limits are 1:15/1:10. No B sweep or placement arm is queued.
- The high-density pause branch was then withdrawn. Array `19732065` was cancelled
  after task 0 ran 4m21s; its other three tasks never started. Dependent report
  `19732068` was cancelled. There is no complete checkpoint or valid result from
  this array; exclude its partial training curve from every aggregate. CPU job
  `19732064` completed and its N/dilution statistics remain a valid B=64 stress-test
  diagnostic. The independent reweight chain `19732067 -> 19732070 -> 19732072 ->
  19732073` remains queued. Before any targeted pause training, prioritize an
  exactly-one-pause test-time causal placement probe as specified by Addendum H.

- SPEC Addendum C selects Qwen2.5-1.5B-Instruct/MATH-500 by the predeclared
  qualified-cell rule and largest qualified delta. Qwen2.5-0.5B/MATH is
  indeterminate because of truncation and is deferred to the Phase-B inverted-U
  study; it does not block Phase A. Phase A remains paused pending a user-approved
  execution addendum.
- Root configs now freeze `max_length=4096`, `max_new_tokens=4096`,
  `truncation=error`, and `pad_mode=no_padding`. Do not rerun the full setting
  grid at 4096. The stale final-report job `19637484` was cancelled.
- CPU audit job `19650112` measured all 6434 retained MATH traces with the actual
  1.5B tokenizer. Standard, pause-uniform k=8, and representative top-quarter k=8
  maxima are 2324, 2524, and 2380 tokens, respectively; all are below 4096.
  `max_steps=68`, so actual `P_max=544`. The former 2324-token exclusion is
  restored and the new standard parquet must contain all 6434 traces.
- The frozen full-difficulty MATH dev contains 500 problems selected with seed
  `20260802`. A conservative NFKC/lowercase/alphanumeric collision audit removed
  `math_dev_02638` and `math_dev_04656`, then refilled their Level 1/Level 3
  positions with `math_dev_00546` and `math_dev_00414`. The current ID SHA256 is
  `feb20f57ee547e920e91bc2b3d588c47d9b7edba33f1a05e3240986af023e1d7`;
  overlap with retained MATH train and MATH-500 is zero under that rule.
- The queued 114-step 4096 base/standard reference is descriptive, not the final
  Phase-A duration. After user approval, run the 2-seed standard duration sweep
  `{114,228,342}` first, before k/lambda or any placement arm, and carry the
  selected step count to every trained arm.
- Current Addendum-C dependency graph: `19650177 -> 19650186 -> 19650202`
  builds/evaluates/analyzes the 4096 base/standard reference. Signal-array tasks
  `19650141_0` through `_8` failed because the local snapshot guard incorrectly
  required a sharded `model.safetensors.index.json` even though the complete
  1.5B checkpoint uses a single `model.safetensors`. The guard now accepts either
  representation, and retry array `19661170` contains only shards 0--8. Merge job
  `19650143` now depends on `afterany:19650141,afterok:19661170`, then feeds audit
  job `19650203`; its consolidation validation remains the binding check that all
  24 shards completed successfully.
  `19650156 -> 19650157 -> 19650158 -> 19650207` runs the new three-seed MATH
  emission probe and derives `w_p_min`, `C`, sanity #3, and LR compensation.
  Final job `19650248` depends on all three branches and writes a validated draft
  addendum only. None of these jobs launches a Phase-A pause arm or k/lambda sweep.
- The first 14/15 completed 1.5B/MATH emission-probe runs emit zero `<pause>`
  tokens, including two seeds at `w_p=1.0`, so no candidate in the current grid
  can satisfy the all-seed reliability rule. This is an optimization-calibration
  failure, not a pause-efficacy result. A read-only chain audit found 39,880 pause
  strings in the 256-row training parquet; a tokenized sample had 152/152 pause
  positions supervised at weight 1.0; the tokenizer and tied output embedding are
  preserved in the saved checkpoint. The 1.5B probe used LR `2e-6`, versus `2e-5`
  in the successful historical 3B probe. At `w_p=1.0`, 1.5B loss remained 3.01
  after 100 steps and its pause-row update norm was 0.00590, versus loss about 0.07
  and update norm 0.07744 in the 3B control. Diagnostic AI job `19672666` changes
  only the 1.5B probe LR to `2e-5` for one seed at `w_p=1.0`; it is not a Phase-A
  arm and must not be used as a silent formal hyperparameter selection.
- The same audit found that `trainer.seed` is not consumed by the current verl
  SFT trainer: FSDP retained `engine.seed=42`, and `DistributedSampler` used its
  default seed, so the nominal three probe seeds were not independent training
  seeds. Do not interpret their agreement as seed robustness. Future probe runs
  must pass the run seed through project-local `data.dataset_order_seed`,
  `engine.seed`, `engine.full_determinism=true`, and `PYTHONHASHSEED`, without
  modifying `verl/`. The project dataset implements and tests deterministic,
  seed-dependent row permutations; an actual 256-row integration check preserved
  supervised float32 masks and all 152 pause positions in the checked sample.
  Keep job `19672666` on the old seed wiring so it remains a clean LR-only
  diagnostic; apply the corrected wiring to the formal three-seed rerun.
- On 2026-08-04 the obsolete pending task `19650157_14` and its stale
  consolidation/calibration/draft jobs `19650158`, `19650207`, and `19650248`
  were cancelled. The replacement is a fail-closed chain:
  `19672666 -> 19673929 -> 19673930_[4] -> 19673931 -> 19673933_[0-3,5-14]
  -> 19673934`. The first gate is intentionally diagnostic rather than formal:
  `19673929` admits the corrected-seed smoke only if at least 5/64 samples emit
  and there are zero cap activations, so a material recovery from the historical
  0% is not hidden by the final 95% criterion. Task `19673930_[4]` smoke-tests
  `w_p=1.0`, seed `20260802` with corrected dataset/FSDP seeds. The second gate
  `19673931` retains the formal criterion of emission rate >=0.95, pause/k in
  [0.75,1.25], and zero cap activations before releasing the other 14 true-seed
  runs. Sub-formal recovery is diagnostic progress, not reliable emission; it
  must trigger further optimization diagnosis rather than the full scan. Results and
  checkpoints use new `pause_probe_1p5b_math_seedfix_lr2e5` directories, so no
  invalid old run can be silently reused. `19673934` validates and consolidates
  960 generations only after every corrected task succeeds. This chain remains
  an emission calibration, not Phase A or a pause-efficacy experiment.
- Do not reuse the historical 3B/GSM8K `w_p_min=0.05`, `P_max=328`, `C=16.4`,
  LR factor 1.25625, or signal files for current Phase A. Those values remain
  useful only as historical provenance below.

- SPEC Addendum B (2026-08-03) freezes a strict execution order while Phase A pause
  arms remain stopped. First, all four existing base/standard qualification cells are
  re-evaluated at one shared generation limit, initially `max_new_tokens=2048`; every
  pooled cell/arm truncation rate must be strictly below 2%, or the one shared limit is
  raised and the complete grid rerun. No MATH-500 power expansion, 0.5B extension, or
  pause arm may start before this gate passes.
- After the truncation gate, 1.5B/MATH is powered on all 500 MATH-500 problems with
  five samples/problem and seeds `20260802/20260803/20260804`. Only afterward are the
  0.5B GSM8K and MATH cells run. Under Addendum B, C2 is advisory; eligibility binds on
  C1/C3/C4/C5/C6. This correction was triggered by the borderline 1.5B/GSM8K C2
  failure and must be disclosed in reports and paper text. Selection priority is powered
  1.5B/MATH if eligible, otherwise 1.5B/GSM8K.
- The Addendum-B dependency chain submitted on 2026-08-03 is:
  `19637293` (powered 1.5B/MATH GPU array) -> `19637297` (power/truncation analysis)
  -> `19637471` (0.5B mean-initialized pause base) -> `19637473` (0.5B GSM8K and
  MATH-500, three seeds, base+standard) -> `19637482` (0.5B analysis/consolidation)
  -> `19637484` (one final Markdown/JSON report). Every edge is `afterok`; no Phase-A
  or pause-arm job is part of the chain. The 0.5B runs use five samples/problem/seed,
  the frozen GSM8K-400 and complete MATH-500, and the shared evaluation limit 2048.

- `src/data/weighted_sft_dataset.py` is implemented outside `verl/`. It asserts
  `no_padding`, emits `torch.float32` masks, accepts aligned per-token
  `loss_weights`, and uses fixed per-sequence pause mass `C` with `w_p=C/P`.
- A Qwen2.5-3B-Instruct `pause_uniform`, `k=8` short probe trained weights
  `0.01/0.05/0.2/0.5/1.0` for 100 optimizer steps at each of training seeds
  `20260802/20260803/20260804`, using one fixed 256-train/64-eval split. The
  robust minimum is `w_p_min=0.05`: all three seeds emit in 64/64 samples,
  mean pause/k is `0.9810` with range `0.9687–0.9907`, and cap activations are
  zero. `w_p=0.01` fails one seed at 93.75% emission; that run has the probe's
  only three unparsed outputs, each an immediate `<|im_end|>`. `w_p=0.2` has seed-sensitive
  pause/k `0.5122/0.9884/1.0072`. Accuracy was not computed. See
  `results/pause_probe_multiseed/summary.json`; all 960 complete generations are
  consolidated in `all_generations.jsonl`, with temporary per-run result files pruned.
- With full-data `max_steps=41` and `k_max=8`, use `P_max=328` and the robust
  fixed mass `C=w_p_min*P_max=16.4`. All three section 2.3 sanity checks pass in
  `results/sanity_checks_c_from_multiseed_probe.json`. Check 3 has analytic
  dilution `64/(64+16.4)=0.7960199005`, measured `0.7960198854` at each of
  `k=2,4,8`, and zero cross-k spread. Runtime checks confirm `no_padding` and
  `torch.float32` loss masks.
- Stage 1 smoke job `19607435` completed successfully for exactly 100 GSM8K
  train problems. It made 109 cached API attempts, retained 98 correct traces,
  and had no API/transport errors. Artifacts are under
  `data/stage1_smoke_100/`; the human-readable audit is
  `results/stage1_smoke_100_report.md`.
- After merging pure math delimiters and lines with fewer than three
  alphanumeric characters, splitting produces 4–22 steps; none are unbreakable.
  Five traces merge 46 fragment lines in total, and the former 36-step trace is
  now 22 steps.
- Using the Qwen2.5-3B-Instruct tokenizer, the observed full-chat maximum is 484
  tokens for standard SFT and 648 tokens for `pause_uniform` at `k=8` in this 100-problem
  smoke. This is not a full-data upper bound.
- Root-level `configs/sft_common.yaml` sets the current all-arm shared values
  `max_length: 4096`, `truncation: error`, and `pad_mode: no_padding`. Do not
  override them per arm; the nested verl config remains untouched.
- Stage 1 3000-subset array job `19609507` completed all ten shards at seed
  `20260801`: 2941/3000 retained (98.03%), 3243 API attempts, and 18 transport
  error attempts. The 3B tokenizer maxima are 849 standard tokens and 1177
  `pause_uniform` k=8 tokens. See `results/stage1_3000_report.md`.
- Raw Stage 1 attempts were validated and compacted from 3243 files into
  `data/stage1_3000_seed20260801/raw_attempts.jsonl`; the original `raw/` tree
  was removed to protect the HPC inode quota. Root-level consolidated retained,
  failed, and summary files are present; per-shard provenance remains.
- The retained Stage 1 step spans were reprocessed after fixing display-math
  opener handling; five records changed and character/token overlap is now zero.
- Stage 1b on the 3B student completed in AI-portal array job `19611657` with
  local Qwen2.5-14B-Instruct as the teacher-forced reference. Consolidation job
  `19611658` validated 2941/2941 successful records, zero failures, exact
  student/reference token alignment, and zero overlapping source-span tokens.
  `excess_nll` is exactly `3B NLL - 14B NLL`; NLL, excess-NLL, and depth-sat
  each select `max(1, ceil(0.25*n_steps))`, so the minimum selected count is 1.
  The authoritative files are
  `data/stage1b_signals_qwen25_3b/signals_qwen25_3b.jsonl` and `summary.json`;
  validated temporary shards were pruned.
- The 14B reference is Qwen2.5-14B-Instruct, not base. A full scoring audit found
  identical rendered text, token IDs, offsets, and step spans between 3B/14B.
  The negative mean excess NLL is dominated by final-answer steps: mean excess
  is `-1.8622` on final steps but only `-0.0306` elsewhere. Global stepwise
  Spearman is `0.9563`, median within-trace Spearman `0.9451`, and median
  top-quarter overlap `1.0`; five manual traces show coherent relative patterns.
  Keep within-trace excess ranking, but report the calibration caveat. See
  `results/excess_nll_sign_diagnostic.md`.
- The integrated execution report is
  `results/excess_nll_and_multiseed_probe_report.md`; the earlier
  `track_a_stage1b_integrated_report.md` contains superseded single-seed
  `w_p_min=0.01` / `C=3.28` values and is historical only. Full Phase A arm
  training, evaluation gates, and Phase B have not run. Any future GPU work must
  use the AI portal (`cis250190-ai` / `ai`).
- On 2026-08-13 the user approved SPEC Addendum M, an inference-only
  causal-controller substrate probe. It replaces the broad claim that a special
  token itself should be the controller with the narrower question of whether a
  residual/head state causally controls rule execution and which native
  attention paths transport it. The binding design is
  `docs/plans/2026-08-13-inference-controller-substrate-design.md`; the execution
  plan is `docs/plans/2026-08-13-inference-controller-substrate-implementation.md`.
  Run Qwen2.5-0.5B-Instruct first and use 1.5B only after the frozen behavioral
  fallback condition. Calibration is cyclic symbolic transformation; primary
  and replication tasks are finite-state transduction and compositional sequence
  programs. Dev/discovery/confirmation are disjoint. Do not inspect hidden
  states before Gate 0, select candidates outside discovery, treat attention
  maps as causal evidence, compare unseen masks as pretrained architectures, or
  launch any training/real-task extension. No Addendum-M job has been submitted
  yet. This last sentence is superseded by the submission record below.
- Addendum-M execution began on 2026-08-13 with a fail-closed two-job Gate-0
  chain. Non-scientific five-minute H100 smoke `19857319` validates local model
  loading, exact output parsing, teacher-forced logprob, fallback wiring, and
  consolidated resume behavior on 12 paired items. Formal Gate-0 job `19857362`
  has `afterok:19857319`, a 20-minute limit, and uses the frozen 1,920-item
  manifest `data/controller_probe_phase0/manifest.json`, file SHA256
  `6585a30a3ed0081fb6eca88306ddaf3d31196c21ffe99f4c2d7bca436f0d1a44`.
  The manifest has repeated rule-pair groups with distinct queries so
  cross-query controller transfer is identifiable. Gate 0 evaluates 3,072 dev
  requests per model and loads 1.5B only if 0.5B has no eligible complex cell.
  No hidden-state, attention-path, training, or natural-language job is
  submitted. A queued or submitted job is not a result.
- The first Addendum-M smoke `19857319` is an infrastructure failure, not a
  scientific result. It generated all 32 expected 0.5B smoke rows, then failed
  in Gate-0 analysis because the module entrypoint called `main()` before the
  later `gate0` definition was executed. Its rows are unique but use the
  pre-repair smoke manifest/prompt and are excluded. The dependent formal job
  `19857362` never allocated and was cancelled from
  `DependencyNeverSatisfied`. The repair moves the entrypoint last, adds a
  regression test, batches teacher-forced logprob scoring, uses SDPA for the
  behavior-only stage, regenerates the isolated smoke manifest at SHA256
  `9b217e8089320f9ec7fd7016f0524d31891a7fb53b71a6d91171c9256ba2c9dd`,
  and writes to `results/controller_probe_phase0_smoke_v2`. Seventeen tests
  pass. Corrected five-minute smoke `19857705` is queued; no replacement formal
  job is submitted until its measured runtime is reviewed. This sentence is
  superseded: `19857705` completed in 96 seconds with all 64 unique rows for
  both models and validated the infrastructure. Its one-pair-per-cell outcomes
  were 0% exact for both models and are a strong warning, not the formal Gate 0.
  To keep the binding behavioral gate within its measured compute budget,
  formal Gate 0 defers teacher-forced logprob until a cell becomes eligible;
  this changes no prompts, outputs, samples, thresholds, or behavioral metric.
  Eighteen tests pass. Formal behavior-only Gate-0 job `19861807` was submitted
  without a dependency at 20 minutes using the unchanged 1,920-item manifest;
  it runs 0.5B first and the frozen 1.5B fallback only after 0.5B has no eligible
  complex cell. No hidden-state job is queued.
- Formal Addendum-M behavior job `19861807` completed all 6,144 validated rows
  (3,072 per model) in 2m26s and returned `no_behavioral_substrate`. Neither
  Qwen2.5-0.5B-Instruct nor 1.5B-Instruct had an eligible complex cell; hidden
  analysis remains unauthorized. The result is a protocol-bounded substrate
  failure, not evidence that controllers are absent generally. The compact
  serialization strongly reduced parseability, but prose-only exact accuracy
  still peaked at only 4.17%, so format alone cannot rescue the result.
- Addendum N now specifies a prospective inference-only Gate-0-R repair for
  user review. It freezes a copy -> explicit/induced shift -> explicit/induced
  program -> explicit/induced FST ladder, canonical prose with assistant
  `ANSWER:` prefill, diagnostic matched-answer log-odds, new seed `20260814`,
  and a 1.5B/3B/7B capacity ladder. All positive controls plus one complex cell
  must pass; otherwise stop as `no_repaired_pretrained_substrate`. Do not change
  the runner or submit the smoke until the user approves the written Addendum N.
  The local 7B snapshot currently has weights/index only and must pass a complete
  offline-load preflight before formal submission.
- The user approved the written Addendum N on 2026-08-14. New project-local
  modules `src/controller_probe_repair_tasks.py` and
  `src/controller_probe_repair.py` preserve Addendum-M code and implement the
  schema-v2 task ladder, canonical assistant prefill, unconstrained greedy
  generation, matched teacher-forced log-odds, consolidated resume validation,
  and fail-closed model gates. The focused plus legacy controller suite passed
  38 tests. The frozen formal manifest has 3,360 items at seed `20260814`, SHA256
  `eecc513e9f6f4956dc73d6bb6d93df46702ae6003f4a7a98af1c97c6ece9f515`,
  and exactly 1,920 dev requests per model. The four-pair-per-cell smoke manifest
  SHA256 is `0e8335e8e7676fb4ef639e8acd5bb57b76da21b585c720812e1c0cc94e4534f7`
  with exactly 80 requests per model.
- Shared-CPU job `19897412` completes only the missing pinned 7B metadata and
  validates config/tokenizer plus all four existing weight shards offline.
  AI/H100 smoke `19897424` has `afterok:19897412`, a 10-minute limit, and runs
  240 consolidated requests across 1.5B/3B/7B with answer-mask and dual-score
  assertions. Behavioral smoke accuracy cannot change the formal design. No
  formal Gate-0-R, hidden-state, Gate-1, or training job has been submitted;
  the formal wall time must be derived from the completed smoke first.
- The Gate-0-R preparation/smoke chain completed successfully. CPU job
  `19897412` populated the pinned 7B config/tokenizer metadata and validated all
  eight required snapshot files offline in 1m12s. AI/H100 smoke `19897424`
  completed 240/240 unique rows across all three models in 2m09s; prefix token,
  answer-mask, correct-logprob, counterfactual-logprob, and consolidated-row
  assertions passed. Smoke behavior is non-binding but informative: 7B achieved
  100% copy exact and 75% explicit-shift exact on eight requests, with 100%
  correct-over-counterfactual preference on explicit shift. It does not pass or
  fail the formal gate.
- Formal Gate-0-R AI/H100 job `19930137` was submitted without a dependency
  using the immutable formal manifest SHA
  `eecc513e9f6f4956dc73d6bb6d93df46702ae6003f4a7a98af1c97c6ece9f515`.
  It runs exactly 5,760 dev generations plus batched dual-answer scoring and
  writes one resumable JSONL. The requested 1h10m is based on smoke 2m09s:
  subtract about 22s of model loading, scale throughput by 24, apply the frozen
  1.5x safety factor, then add shutdown allowance. No hidden-state, Gate-1, or
  training job is queued; only the validated formal result may decide Gate 0-R.
- A CPU-only overlap audit of all 2941 Stage 1b rows is complete. `uniform` uses
  its actual all-step arm definition; `random` uses stable seed `20260802`; the
  other signals use their stored top-quarter selections. The full mean, median,
  quantile/histogram distributions, and exact-set match rates are in
  `results/signal_selection_overlap_report.md` and
  `results/signal_selection_overlap.json`. The user accepted this matrix before
  releasing the gate-1 run described below.
- The user released Phase A with a revised shared-hyperparameter design: select
  one k only through a 2-seed `pause_uniform` dev sweep, share it across every
  placement arm, select lambda only through a 2-seed `reweight_nll` dev sweep,
  and use 2 run seeds for every arm. `SPEC_01.md` records the exact rule.
- Phase A gate 1 then **failed** on the frozen 400-problem GSM8K subset ×3
  samples. AI array `19627389` completed all four base/standard tasks. Pooled
  base accuracy was 0.789167 and pooled standard accuracy was 0.717500; the
  paired problem-bootstrap difference `standard-base` was -0.071667 with 95%
  CI [-0.101667, -0.039583]. CPU gate job `19627394` wrote
  `results/phase_a/precondition_gate.json` and intentionally exited 2 because
  the precondition was false. See `results/phase_a_precondition_report.md`.
- The initial failed distillation precondition was diagnosed as a hyperparameter
  artifact, not a real standard-SFT degradation. No conclusion about the pause
  hypothesis follows from the original failed run.
- The authorized diagnostic uses 2 seeds per setting on the frozen 500-dev split:
  `(lr,steps)=(2e-5,38),(2e-6,38),(2e-6,114),(2e-7,114)`, with every other
  training choice unchanged. Evaluate base-dev at both run seeds. If any pooled
  setting has `standard >= base`, select the best on dev and rerun the original
  frozen-test significance gate. The completed grid had pooled dev accuracies
  78.57%, 88.10%, 90.10%, and 89.57%, respectively, versus base 85.07%.
  Therefore use `lr=2e-6`, 114 optimizer steps for all nominal-LR Phase A arms;
  the required `pause_nll_lrcomp` LR is `2.5125e-6`. The selected-standard frozen
  test rerun achieved 0.803333 versus base 0.789167, but the paired difference
  +0.014167 had 95% problem-bootstrap CI [-0.010833, 0.039167]. The first-level
  gate therefore still failed its preregistered significance criterion. Phase A
  is stopped; no pause arm or shared-k/lambda sweep is authorized, and no
  conclusion about the pause hypothesis is supported. The never-satisfied
  downstream jobs were cancelled. See
  `results/phase_a_standard_hparam_and_headroom_report.md`.
  This paragraph is historical 3B/GSM8K provenance. Addendum C supersedes its
  114-step and LR-compensation choices for current 1.5B/MATH Phase A.
- SPEC Addendum A setting selection completed on 2026-08-03. Full-difficulty
  MATH Stage 1 retained 6434/7500 traces (85.79%): Level 1 558/564 (98.94%),
  Level 2 1314/1348 (97.48%), Level 3 1499/1592 (94.16%), Level 4 1505/1690
  (89.05%), Level 5 1556/2304 (67.53%), and the two source rows labelled
  `Level ?` both retained. Active final-generation records had zero API errors
  and zero symbolic-grade timeouts. The low-inode compactor produced one raw,
  retained, failed, and summary file and removed the shard/cache intermediates.
- The MATH teacher maximum standard-SFT length was 2324 tokens. To preserve the
  frozen shared `max_length=2048` and `truncation=error`, the common MATH
  standard training parquet explicitly excludes exactly
  `math_train_02616` (Level 5, 2324 tokens); it contains 6433 traces. Teacher
  retention still reports all 6434 correctness-filtered traces. Both models and
  seeds use this identical filtered parquet; no sequence was truncated.
- Addendum A AI array `19628332` completed all eight tasks with exit code 0,
  and analyzer `19629324` completed with exit code 0. The four eligibility rows
  are: 1.5B/GSM8K `PASS FAIL PASS PASS PASS PASS`; 3B/GSM8K
  `PASS FAIL FAIL PASS FAIL FAIL`; 1.5B/MATH-full
  `PASS PASS PASS PASS FAIL PASS`; 3B/MATH-full
  `PASS FAIL FAIL PASS FAIL PASS`. No cell satisfies all six preregistered
  criteria. Phase A remains stopped; do not launch any pause arm or interpret
  this as evidence against the pause hypothesis. The authoritative integrated
  artifacts are `results/setting_scan_addendum_a_report.md` and
  `results/setting_scan_addendum_a.json`.
