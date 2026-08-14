# Gate 0-R Controller Substrate Repair — Research Design

**Status:** Written after user approval of the direction on 2026-08-14. The
frozen written design still requires user review before runner changes or GPU
submission.

## 1. Decision and purpose

Formal Addendum-M job `19861807` completed all 6,144 requests but returned
`no_behavioral_substrate`: neither Qwen2.5-0.5B-Instruct nor
Qwen2.5-1.5B-Instruct approached the behavioral gate. This is a valid negative
result for that frozen model/task/prompt combination. It is not evidence that
internal controllers are absent generally.

Gate 0-R is a new inference-only construct-validity repair. It asks whether the
failure came from output-format compliance, rule acquisition, compositional
execution, or model capacity. It does not inspect hidden states, train a model,
or alter the Addendum-M result.

## 2. Competing explanations

The repair distinguishes four explanations:

1. **Serialization failure:** the model cannot reliably express a known symbol
   sequence in the requested format.
2. **Acquisition failure:** the model can execute an explicit rule but cannot
   infer the same rule from demonstrations.
3. **Composition/state failure:** the model handles a one-operation rule but not
   a compositional program or finite-state process.
4. **Capacity failure:** the repaired protocol works only above 1.5B.

The strongest counterargument is that making the task easier may reveal only a
trivial instruction-following state, not an abstract controller. For that
reason, format copying and single shifts are controls only. They cannot
authorize hidden-state analysis without a passing complex cell.

## 3. Frozen model ladder

Evaluate `Qwen/Qwen2.5-{1.5B,3B,7B}-Instruct` under the same new manifest and
runner. This is a declared capacity ladder, not an adaptive fallback. Select the
smallest model that passes all positive controls and at least one complex cell
for any later Gate-1 work. Report all three models even if a smaller one passes.

The 1.5B and 3B local snapshots are complete. As of 2026-08-14 the local 7B
snapshot contains its four weight shards and index but lacks the configuration
and tokenizer files. Formal submission is blocked until an offline load
preflight verifies a complete pinned 7B snapshot. Do not download from within a
GPU job, change the shared environment, or omit 7B silently.

## 4. Frozen task ladder

Every rule-bearing item is a paired `(rule_A, rule_B, query)` item with the same
query, answer length, alphabet, and nuisance properties. Exact answers come from
the deterministic interpreter.

1. `format_copy`: copy a supplied A--H sequence exactly. This measures output
   serialization only and is not a controller task.
2. `shift_explicit`: execute an explicitly stated cyclic shift over A--H.
3. `shift_induced`: infer the same one-operation shift from demonstrations.
4. `program_explicit`: execute an explicitly listed two-operation,
   length-preserving program.
5. `program_induced`: infer the same two-operation program from demonstrations.
6. `finite_state_explicit`: execute a supplied transition/emission rule.
7. `finite_state_induced`: infer the finite-state rule from demonstrations.

The program grammar is frozen to cyclic shift, reverse, and adjacent-pair swap.
Reject degenerate pairs whose rule-A and rule-B answers match. The finite-state
interpreter and paired transition/emission changes remain those already tested
under Addendum M.

Use new mutually disjoint `dev`, `discovery`, and `confirmation` rule/query
populations with seed `20260814`. Freeze 96/128/256 paired items per cell,
respectively. Only dev is generated in Gate 0-R. Discovery and confirmation
remain untouched until Gate 0-R passes.

## 5. Prompt and output contract

Gate 0-R uses one canonical prose serialization. The assistant turn is prefixed
with literal `ANSWER:` and the model generates only the continuation. Persist
the fully rendered prompt, prefix token IDs, completion, and tokenized answer.
The parser accepts exactly the required number of space-separated symbols from
the task alphabet and no explanation.

This prose-plus-prefill choice is a transparent prospective repair motivated by
Addendum M's large compact/prose parse gap. The old compact format is not
deleted or selected against on new outcomes: freeze it now as the later Gate-2
cross-serialization target and do not include it in Gate 0-R model selection.

Use greedy, unconstrained decoding for the primary behavioral result.
Constrained decoding is forbidden as the Gate-0 result because it would erase
the parseability construct.

## 6. Behavioral readouts

For every free-generation request report:

- parseability;
- exact sequence accuracy;
- per-symbol accuracy on length-valid parsed outputs;
- completion length and invalid-output taxonomy.

For every rule-bearing request, also score the exact correct answer and the
matched counterfactual answer by a teacher-forced forward pass. Report paired
sequence log-odds and preference accuracy
`P(log p(y_correct) > log p(y_counterfactual))`. For `format_copy`, score only
the supplied answer and exclude it from preference metrics because it has no
rule counterfactual. These readouts are diagnostic: teacher-forced preference
cannot compensate for failed free generation and cannot by itself authorize
hidden-state analysis.

The statistical unit is the paired item. Cluster repeated side/order
measurements by pair and use a paired 10,000-draw bootstrap interval. Report
model, task, acquisition condition, and demonstration order separately before
any aggregate.

## 7. Gates and stopping rules

### Infrastructure smoke

Use four dev pairs per cell. It passes only if the manifest hash matches, all
expected requests are present and unique, the assistant prefix tokenization is
validated, teacher-forced masks cover exactly the answer continuation, and no
load/generation/scoring error occurs. Behavioral accuracy from the smoke is not
used to change prompts, task parameters, thresholds, or the formal manifest.

### Positive controls

- `format_copy`: parseability and exact accuracy each at least 99%.
- `shift_explicit`: parseability at least 95%, exact accuracy at least 90%, and
  the paired-bootstrap lower bound at least 20 percentage points above exact
  chance.
- `shift_induced`: parseability at least 95%, exact accuracy at least 80%, and
  the same chance-margin criterion.

### Complex-cell eligibility

For each of `program_explicit`, `program_induced`, `finite_state_explicit`, and
`finite_state_induced`, require parseability at least 95%, exact accuracy at
least 60%, and a paired-bootstrap 95% lower bound at least 20 percentage points
above exact chance.

A model is Gate-0-R eligible only if all three positive controls and at least
one complex cell pass. If several models pass, select the smallest. If no model
through 7B passes, stop as `no_repaired_pretrained_substrate`. Do not inspect
hidden states, train an attention topology, weaken thresholds, or select a
prompt serialization after the result.

Failure modes have distinct readings:

- failed copy: invalid output/prompt interface;
- copy passes but explicit shift fails: basic execution substrate absent;
- explicit passes but induced fails: acquisition rather than execution fails;
- shift passes but every complex cell fails: no complex behavioral substrate;
- only a larger model passes: capacity-bounded substrate.

## 8. Request count and compute boundary

For each model, dev contains 96 pairs per cell and two sides per pair. Explicit
and copy cells have one rendering; induced cells have forward and reverse
demonstration orders. The formal request count is therefore 1,920 generations
per model and 5,760 across the three-model ladder, plus batched teacher-forced
scoring of the correct and matched counterfactual answers.

Use one H100 on `cis250190-ai` / `ai`. Set the formal wall time from the measured
smoke throughput with a 1.5x safety factor and a small fixed shutdown allowance;
do not request a generic long limit. Store one consolidated resumable JSONL and
one summary/report. No checkpoints or per-request files are produced.

## 9. What follows a pass or failure

If Gate 0-R passes, Gate 1 may be redesigned for only the selected model and
eligible complex cells, using untouched discovery/confirmation splits. Gate 1
does not launch automatically.

If Gate 0-R fails through 7B, abandon the current pretrained-synthetic inference
path. The next choice must be separately approved: either an established
semantic in-context-learning positive control, with its lexical/pretraining
confounds stated, or a minimal from-scratch training diagnostic with a compute
cap and preregistered topology prediction. Neither follows automatically.

Inference-only evidence can identify whether a pretrained model already uses a
controller. It cannot establish that a particular attention topology caused the
controller to form; that question ultimately requires controlled training after
a valid causal readout exists.
