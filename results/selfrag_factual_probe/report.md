# Self-RAG factual causal-token probe

- Model: `selfrag/selfrag_llama2_7b`
- Validated generations: 2100
- PopQA behavioral gate: **False**
- Hidden probe authorized: **False**

## Dataset-specific paired effects

Effects are forced `[Relevant]` minus forced `[Irrelevant]`; datasets are not averaged.

### popqa

- `delta_primary_context`: 7.00 pp, 95% CI [2.00, 12.00]
- `delta_contrast_context`: 1.00 pp, 95% CI [-3.00, 5.00]
- `causal_interaction`: 6.00 pp, 95% CI [0.00, 12.00]
- `natural_relevance_separation`: 4.00 pp, 95% CI [-1.00, 9.00]

### pubhealth

- `delta_primary_context`: -3.00 pp, 95% CI [-8.00, 1.00]
- `delta_contrast_context`: -4.00 pp, 95% CI [-9.00, 0.00]
- `causal_interaction`: 1.00 pp, 95% CI [-3.00, 6.00]
- `natural_relevance_separation`: 5.00 pp, 95% CI [-7.00, 17.00]

### arc_challenge

- `delta_primary_context`: -1.00 pp, 95% CI [-4.00, 2.00]
- `delta_contrast_context`: -1.00 pp, 95% CI [-5.00, 3.00]
- `causal_interaction`: 0.00 pp, 95% CI [-4.00, 4.00]
- `natural_relevance_separation`: 0.00 pp, 95% CI [-7.00, 7.00]

## Gate

- Minimum PopQA forced-condition parse rate: 100.00%
- Primary answer-present effect >=10 pp with positive CI lower bound: False
- Answer-present minus answer-absent interaction positive with positive CI lower bound: False
