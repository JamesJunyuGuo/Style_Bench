# `excess_nll` sign diagnostic

## Verdict

The local reference is **Qwen2.5-14B-Instruct**, not the base model. The
negative aggregate mean is not caused by a prompt, tokenizer, span, or causal
shift mismatch. It is driven mainly by the final `Final answer` step, where the
14B Instruct model assigns substantially higher NLL to the exact answer and
format tokens than the 3B Instruct model.

The stepwise relative pattern is coherent rather than scrambled:

- all 31,124 steps: 3B-versus-14B Pearson `0.9726`, Spearman `0.9563`;
- per-trace Spearman: mean `0.9237`, median `0.9451`, p10 `0.8214`, minimum
  `0.4286`;
- top-25% hardest-step overlap: mean `0.8882`, median `1.0`, p10 `0.6667`;
- the global mean `excess_nll` is `-0.2037`;
- on final steps it is `-1.8622` (`3B=3.8360`, `14B=5.6982`);
- on all 28,183 non-final steps it is only `-0.0306`
  (`3B=0.3788`, `14B=0.4094`).

This is not a perfectly constant offset—the final-answer line has a much larger
offset—but adding or subtracting any global calibration constant cannot change
the within-trace `excess_nll` ranking. More importantly, the manual checks below
show that positive excess often moves the selected steps away from
format/restatement surprise and toward the arithmetic or decision step. The
signal is therefore usable as currently computed. The paper should report the
negative mean and the final-answer calibration effect explicitly.

## Model identity

- Student resolved path:
  `checkpoints/pause_probe/base_mean_initialized`
- Student provenance: Qwen2.5-3B-Instruct revision
  `aa8e72537993ba99e69dfaafa59ed015b17504d1`, with one mean-initialized
  `<pause>` token. The original vocabulary rows were not changed.
- Reference resolved path:
  `/anvil/scratch/x-jguo7/cache/huggingface/hub/models--Qwen--Qwen2.5-14B-Instruct/snapshots/cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8`
- The cached 14B model card states `base_model: Qwen/Qwen2.5-14B`, tags the
  checkpoint as `chat`, names it `Qwen2.5-14B-Instruct`, and explicitly says it
  is the instruction-tuned 14B model.

## Exact scoring-construction comparison

Both phases call the same `_render_and_align` function in
`src/stage1b_signals.py`; only the loaded model/tokenizer and the returned
signal differ.

| Component | 3B student | 14B reference | Equal? |
|---|---|---|:---:|
| messages | user question + assistant retained trace | same | yes |
| explicit system message | none | none | yes |
| implicit system prompt | `You are Qwen, created by Alibaba Cloud. You are a helpful assistant.` | same | yes |
| chat template | Qwen2.5 Instruct template | byte-identical template | yes |
| `add_generation_prompt` | false | false | yes |
| tokenizer `add_special_tokens` | false | false | yes |
| context | complete system + question + complete teacher trace | same | yes |
| scored span | tokens overlapping each merged `step_char_span` | same | yes |
| causal target | target at position `t`, logits from `t-1` | same | yes |

Across all 2941 traces, the recorded 3B and 14B sequence lengths and per-step
token counts are identical, and both overlap audits are zero. All values are
finite. The maximum numerical error in
`excess_nll = nll_3b - nll_14b` is `1.67e-16`.

## Complete same-trajectory input and diff

Problem: `gsm8k_train_00002`.

The complete 3B input is:

```text
<|im_start|>system
You are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>
<|im_start|>user
Betty is saving money for a new wallet which costs $100. Betty has only half of the money she needs. Her parents decided to give her $15 for that purpose, and her grandparents twice as much as her parents. How much more money does Betty need to buy the wallet?<|im_end|>
<|im_start|>assistant
Betty needs $100 to buy the wallet.
She currently has only half of the money she needs, which is 100 / 2 = $50.
Her parents decided to give her $15.
Her grandparents gave her twice as much as her parents, which is 15 * 2 = $30.
Therefore, Betty received an additional 15 + 30 = $45.
Adding this to the money Betty already had, she now has 50 + 45 = $95.
Thus, Betty still needs 100 - 95 = $5 to buy the wallet.
Final answer: 5.<|im_end|>
```

The complete 14B input is byte-for-byte the same:

```text
<|im_start|>system
You are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>
<|im_start|>user
Betty is saving money for a new wallet which costs $100. Betty has only half of the money she needs. Her parents decided to give her $15 for that purpose, and her grandparents twice as much as her parents. How much more money does Betty need to buy the wallet?<|im_end|>
<|im_start|>assistant
Betty needs $100 to buy the wallet.
She currently has only half of the money she needs, which is 100 / 2 = $50.
Her parents decided to give her $15.
Her grandparents gave her twice as much as her parents, which is 15 * 2 = $30.
Therefore, Betty received an additional 15 + 30 = $45.
Adding this to the money Betty already had, she now has 50 + 45 = $95.
Thus, Betty still needs 100 - 95 = $5 to buy the wallet.
Final answer: 5.<|im_end|>
```

The unified text diff and token diff are both empty. The full input ID arrays,
token strings, and offset mappings were also compared: all three are identical.

## Manual inspection of five traces

Step numbers below are zero-based. “Hardest” is ranked by mean token NLL in
that step.

### 1. Typical high-agreement trace: `gsm8k_train_00002`

- Within-trace Spearman: `0.9524`.
- 3B hardest: step 7 `Final answer: 5.`, step 0 problem restatement, step 1
  half-of-100 calculation.
- 14B hardest: step 7 `Final answer: 5.`, step 0 problem restatement, step 4
  `15 + 30 = 45` conclusion.
- Excess hardest: step 3 `15 * 2 = 30`, step 5 `50 + 45 = 95`, step 2 the
  `$15` premise.
- Human check: the final answer and opening are not the main computation; they
  are exact-number/phrasing surprises. The positive-excess ranking moves toward
  the arithmetic chain, which is reasonable.

### 2. Worst observed rank correlation: `gsm8k_train_06471`

- Question requires converting two dozen to 24, then adding 7.
- Within-trace Spearman: `0.4286`; top-quarter overlap is nevertheless `1.0`.
- 3B hardest: final answer, opening restatement, `7 + 24 = 31`.
- 14B hardest: final answer, opening restatement, `2 dozen = 24` conversion.
- Excess hardest: `7 + 24 = 31`, the add-operation setup, then the two-dozen
  premise.
- Human check: the 14B-only third choice (dozen conversion) and the 3B-only
  third choice (addition) are exactly the two substantive operations. The
  low correlation is a reordering of small lower-ranked scores, not a
  semantically nonsensical pattern.

### 3. Median-agreement trace: `gsm8k_train_01575`

- Question requires `200*10`, then `2000*20`, then subtracting the `$2000`
  shearing cost.
- Within-trace Spearman: `0.9451`; top-quarter overlap `0.75`.
- Both models rank the final answer, the `10 pounds/sheep` premise, and the
  opening production setup as their three hardest steps.
- Excess hardest: revenue-calculation setup, `200*10=2000`, and transition to
  calculating revenue.
- Human check: raw 14B NLL overweights answer formatting and restatement, while
  excess selects the multi-stage computation setup. This is the intended
  cancellation behavior.

### 4. Most-negative mean excess: `gsm8k_train_06742`

- Question requires doubling 4 to 8 and then 8 to 16.
- Within-trace Spearman: `1.0`; the two models have the same complete rank
  order.
- Both models rank final answer, opening, and first doubling as hardest.
- The very negative trace mean comes from `Final answer: 16.`:
  `3B=5.7072`, `14B=11.0957`, excess `-5.3885`.
- Excess ranks the second doubling highest.
- Human check: the relative pattern is fully intact. The sign is an exact-answer
  token calibration effect, not a scrambled difficulty estimate.

### 5. Most-positive mean excess: `gsm8k_train_04744`

- Question requires computing linemen use, remaining water, how many skill
  players can drink, then how many must wait.
- Within-trace Spearman: `0.9833`.
- 3B hardest: final answer, first calculation setup, final “how many wait”
  decision.
- 14B hardest: final answer, first calculation setup, `12*8=96`.
- Excess hardest: `30/6=5`, the setup for how many can drink, and the first
  calculation setup.
- Human check: the excess ranking emphasizes the central division/decision
  steps and is semantically reasonable.

## Decision for downstream arms

Keep the current `excess_nll` artifact and ranking. No re-forward or alternate
reference model is warranted from this diagnostic. Treat the absolute negative
mean as a calibration offset dominated by final-answer tokens, do not interpret
zero as a meaningful difficulty boundary, and use only within-trace rankings as
specified. Preserve this caveat in the paper and report the final-versus-
non-final breakdown.
