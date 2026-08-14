# Phase 0 Inference-Only Controller Substrate Probe — Research Design

**Status:** Proposed for user review. No implementation or job submission is
authorized by this document alone.

**Research question:** Does a pretrained small language model already form an
internal state that causally controls execution of a rule, and which native
attention paths write and read that state?

This is not a KV-cache or semantic-compression study. A controller may be a
residual-stream subspace, a set of attention-head outputs, or another internal
state; it need not be a special token. The probe is inference-only. It diagnoses
an existing controller substrate but cannot establish how a new attention
topology causes that substrate to form during training.

## 1. Claims and non-claims

The strongest claim Phase 0 may support is:

> In a specified pretrained model and task family, a localized internal state
> causally and selectively controls subsequent rule execution, and specified
> attention paths transport that state.

Phase 0 must not claim that:

- an attention topology caused the controller to form during pretraining;
- a special-token string is a controller;
- attention weights alone establish a causal mechanism;
- an in-distribution causal state is an invariant semantic representation;
- a result on one synthetic task is a general principle.

## 2. Models and capacity fallback

- Primary model: `Qwen/Qwen2.5-0.5B-Instruct`.
- Capacity fallback: `Qwen/Qwen2.5-1.5B-Instruct`, used only if the primary
  model fails the frozen behavioral substrate gate in Section 7.
- No weights, tokenizer vocabulary, or embeddings are modified.
- Generation is greedy. Exact answers and teacher-forced answer log
  probabilities are both recorded.
- The same tokenizer serialization and intervention code must be used for both
  models. Model-specific chat templates may differ only if the official
  tokenizer itself renders them differently; rendered prompts are persisted.

The 1.5B fallback is a capacity diagnosis, not a second opportunity to tune
prompts after seeing 0.5B results.

## 3. Frozen task ladder

All tasks have automatically computed counterfactual outputs. Items are
constructed in paired form: the query and nuisance properties are held fixed,
while the rule changes from `r_A` to `r_B`.

### 3.1 Calibration: cyclic symbolic transformation

Use a tokenizer-audited symbol alphabet and a hidden cyclic shift. Demonstrations
identify the shift; the query contains held-out symbol sequences. This is an
implementation and basic rule-induction control, not a headline task.

### 3.2 Primary: finite-state transduction

For input sequence `x_1, ..., x_T`, a rule specifies transition and emission
components:

```text
q_t = T_r(q_{t-1}, x_t)
y_t = E_r(q_t, x_t)
```

The model emits the complete sequence `y_1, ..., y_T`. Complexity varies only
along frozen axes: number of states, alphabet size, sequence length, and the
number of rule components changed between paired items.

Two conditions separate rule acquisition from rule execution:

- `explicit`: a compact transition/emission table is supplied;
- `induced`: only identifying input-output demonstrations are supplied.

Paired interventions independently vary the transition component, emission
component, or both. This permits component-specific counterfactual tests rather
than measuring arbitrary output change.

### 3.3 Replication: compositional sequence programs

A hidden length-preserving program composes two or three primitives selected
from a frozen grammar such as symbol substitution, cyclic rotation, reversal,
and adjacent-pair swap. Degenerate pairs that produce identical target outputs
are removed before model inference. Component-swap tests vary one program
operator at a time.

### 3.4 Why natural-language benchmarks are deferred

Factual QA, MATH, and open-ended reasoning introduce parametric memory,
ambiguous intermediate states, and evaluator noise. They are external-validity
tests only after a controller is causally identified here.

## 4. Data separation and prompt discipline

- `dev`: behavioral feasibility only. No activation claims.
- `discovery`: locate candidate layers, positions, and attention heads.
- `confirmation`: estimate every reported causal effect using candidates frozen
  from discovery.
- Rule families and query sequences are disjoint across the three splits, not
  merely different renderings of the same underlying item.
- Freeze two equal-information prompt serializations and two demonstration
  orders before inference. Report all strata; do not select the best
  serialization on confirmation data.
- Every counterfactual pair matches query, prompt length when possible,
  demonstration count, output length, and answer-token frequency.
- Validate that output symbols tokenize as intended. Tokenization failures are
  construction failures, not unparseable model outputs.
- Store a hash of the complete manifest before any model generation.

Proposed initial sizes per eligible task-condition cell are 96 paired dev items,
128 paired discovery items, and 256 paired confirmation items. The final counts
may be reduced before launch only on a runtime preflight and must then be frozen
without looking at model outcomes.

## 5. Inference and causal interventions

### 5.1 Behavioral substrate

Run unmodified greedy inference and teacher-forced scoring. Report exact-sequence
accuracy, per-symbol accuracy, parseability, answer log probability, and results
by task, condition, complexity, serialization, and demonstration order.

### 5.2 Residual-stream discovery

For a matched pair with the same query, patch the residual state from the
`r_B` run into the `r_A` run at the final query position, one layer at a time.
Measure movement from the factual `r_A` answer toward the preregistered
counterfactual `r_B` answer. The final 20% of layers are excluded from candidate
selection because a late residual replacement can be a trivial logit rewrite.

### 5.3 Attention-head discovery

Within the discovery-selected middle-layer band, patch individual attention-head
outputs from `r_B` into `r_A`. Rank heads by paired target-logit effect on the
discovery split. Freeze the top eight heads, or all heads with a positive
bootstrap lower bound if fewer than eight qualify, before confirmation.

### 5.4 Confirmation interventions

On confirmation data, run exactly these interventions:

1. simultaneous patch of the frozen head set on matched `A <- B` pairs;
2. mean ablation of the frozen head set to test necessity;
3. equal-norm random-direction and wrong-layer/head controls;
4. same-rule/different-example patch to measure nonspecific disruption;
5. cross-query rule-vector transfer, where the rule-direction estimate is built
   only from discovery examples and applied to unseen confirmation queries;
6. cross-serialization transfer to distinguish causal execution from invariant
   rule semantics;
7. transition-only and emission-only swaps for the finite-state task, and
   single-operator swaps for compositional programs.

The target outcome is the exact output under `r_B`, not merely any change away
from `r_A`.

### 5.5 Attention-path intervention

Only after the frozen head patch has a confirmed effect, block the selected
heads' query-to-demonstration attention edges and renormalize their remaining
attention. Measure behavioral loss, then test whether restoring the frozen
controller activation rescues that loss. This is a causal path test. Attention
maps are descriptive and cannot pass a gate.

Inference-time hard/leaky bottleneck masks are not compared as candidate model
architectures in Phase 0. Applying an unseen topology to a pretrained model is
an out-of-distribution intervention and cannot identify topology-formation
principles.

## 6. Metrics and statistical units

The sampling unit is the underlying paired `(rule_A, rule_B, query)` item.
Prompt renderings and output positions are repeated measurements, not
independent samples. Use a paired cluster bootstrap over items for 95%
intervals.

Primary controller metrics are:

- exact counterfactual target-flip rate;
- change in sequence log-probability difference
  `log p(y_B) - log p(y_A)`;
- invalid or off-target generation increase;
- necessity accuracy drop under mean ablation;
- cross-query transfer effect;
- cross-serialization transfer effect;
- component selectivity: changed output positions predicted by the swapped
  transition, emission, or program component versus unintended positions.

Per-token accuracy and representational similarity are secondary. Linear-probe
accuracy and attention concentration cannot establish a controller.

## 7. Frozen gates and stopping rules

### Gate 0: behavioral substrate

A task-condition cell is eligible for internal analysis only if dev
parseability is at least 95%, exact-sequence accuracy is at least 60%, and its
paired-bootstrap lower bound is at least 20 percentage points above its exact
chance baseline. The calibration task additionally requires at least 80% exact
accuracy.

If 0.5B has no eligible complex task cell, run the unchanged manifest on 1.5B.
If neither model has an eligible complex cell, stop with
`no_behavioral_substrate`; do not inspect hidden states and do not infer that
controllers are absent in general.

### Gate 1: localized causal controller

On originally correct confirmation pairs, the frozen-head intervention must:

- improve exact `r_B` target flips over the matched random-direction control by
  at least 20 percentage points with a positive 95% lower bound;
- produce a positive 95% lower bound for the sequence-log-probability contrast;
- increase invalid/off-target outputs by less than 5 percentage points; and
- show a necessity drop of at least 10 percentage points with a positive 95%
  lower bound under mean ablation.

Failure is evidence against a localized controller under the tested
representation and intervention family, not evidence that the model has no
distributed controller.

### Gate 2: controller generality

- Cross-query transfer must retain at least half the matched-query target-logit
  effect and have a positive 95% lower bound.
- Cross-serialization transfer must retain at least half the within-format
  effect and have a positive 95% lower bound.
- A general-principle claim requires Gate 1 confirmation on both finite-state
  transduction and compositional programs. One passing family supports only a
  task-bounded existence result.

If Gate 1 passes but cross-serialization Gate 2 fails, report a causal but
format-bound execution state, not an invariant semantic controller.

## 8. Relation to subsequent topology training

- Gate 0 failure stops Phase 0 and triggers task/model redesign, not training.
- Gate 0 success plus Gate 1 failure does not automatically authorize broad
  topology training. A separately approved minimal from-scratch diagnostic may
  test the concrete train-test mismatch that topology training is supposed to
  create a controller absent from the pretrained model.
- Gate 1 success authorizes designing the small-from-scratch factorial over
  full, hard-bottleneck, leaky-bottleneck, and local-plus-controller attention.
- No real-LLM fine-tuning or natural-language benchmark follows without a
  separate design and approval.

## 9. Execution architecture and storage

- Project-local code only; do not modify `verl/`.
- CPU preprocessing writes one consolidated manifest plus its hash.
- Hidden-state inference uses Hugging Face Transformers rather than vLLM because
  layer/head hooks and causal interventions are required.
- GPU execution uses one H100 on `cis250190-ai` / `ai`. The Slurm time request
  is set only after a CPU request-count and short GPU throughput preflight; do
  not request a generic long wall time.
- One resumable consolidated generation/intervention file is used. Activation
  summaries are stored in one consolidated tensor file; do not create files per
  example, head, or layer.
- No checkpoint is produced.
- A single fail-closed runner evaluates 0.5B Gate 0 first and loads 1.5B only if
  the frozen fallback condition is met. Expensive discovery and confirmation
  stages run only for eligible cells.

## 10. Required implementation verification

Before launch, tests must cover paired construction, split disjointness,
counterfactual answer calculation, tokenizer assumptions, deterministic
manifest hashing, patch target locations, intervention isolation, clustered
statistics, fallback logic, consolidated resume keys, and gate enforcement.
A tiny random-weight model test must show that a deliberately injected known
activation produces the expected patched forward pass; this validates hook
wiring but is not a scientific result.

