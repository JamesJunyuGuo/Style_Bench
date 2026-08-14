# Self-RAG factual probe data-preparation report

- Manifest: `data/selfrag_factual_probe/manifest.json`
- Manifest SHA256: `8b861786345db3adf891713d555d633fa6e6dcc1d01d2c4bba1d1d73d66a275d`
- Selection seed: `20260809`
- Selected items: 300 (100 per dataset)
- Frozen generation requests: 2100
- Released Self-RAG training rows audited: 145619

## Dataset retention

| Dataset | Source | Eligible | Selected | Source-to-selected | Exclusions |
|---|---:|---:|---:|---:|---|
| popqa | 1399 | 1036 | 100 | 7.15% | context_ineligible=359, duplicate_eval_query=4 |
| pubhealth | 987 | 987 | 100 | 10.13% | none |
| arc_challenge | 1172 | 1166 | 100 | 8.53% | duplicate_eval_query=2, invalid_schema=4 |

## Frozen design

Each item has seven conditions: no-passage natural generation plus natural, forced `[Relevant]`, and forced `[Irrelevant]` generation for each of two real retrieved paragraphs. PopQA uses answer-present and answer-absent paragraphs from the same top-10 retrieval list. PubHealth and ARC-Challenge use rank-1 and rank-5 paragraphs from the same query.

All datasets remain separate in analysis. No behavioral output was observed while selecting this manifest.

## Source integrity

- `popqa`: `3b9ae00ff8ad42995bf5b0f7c5b920e369c8be2c2f2772d3a8cf728d4795efc3` (1399 rows)
- `pubhealth`: `64d854f919f21be94862935ee0354c451b13088a4302d7c8f87c71cb3b2cc9c0` (987 rows)
- `arc_challenge`: `6aeb8fb5694dc5cdc9c9e1ebf5c0d31289b18e4dfa7e5bdaa97a6e397be2c34a` (1172 rows)
- `selfrag_train`: `c58e3687be56240ee3b6876f954723dcc1d572f94bb29def40be7d3c3cc26ef1` (145619 rows)
