# Extra-deliberation causal scan

This is a balanced reconnaissance diagnostic, not a population accuracy estimate.
It uses semantic extra deliberation and never injects `<pause>`.

- Problems: 80
- Unique boundaries: 1552
- Paired generations: 4656
- Control accuracy: 48.5825%
- Treatment accuracy: 44.2440%
- Raw paired delta: -4.3385%
- Macro-stratified paired delta: -3.4242%
- Stratified problem-bootstrap 95% CI: [-5.1909%, -1.5919%]
- Rescue / harm: 371 / 573
- Truncated control / treatment: 44 / 110
- Unparseable control / treatment: 0 / 1
- `<pause>` string contamination: 0

## Relative-depth profile

| Bin | Pairs | Control | Treatment | Paired delta | Rescue | Harm |
|---|---:|---:|---:|---:|---:|---:|
| Q1 | 1062 | 50.66% | 45.76% | -4.90% | 10.26% | 15.16% |
| Q2 | 1212 | 49.50% | 43.89% | -5.61% | 8.00% | 13.61% |
| Q3 | 1257 | 48.45% | 44.31% | -4.14% | 7.00% | 11.14% |
| Q4 | 1125 | 45.78% | 43.11% | -2.67% | 6.84% | 9.51% |

## 512-token adequacy and binding interpretation

- Review mean / max tokens: 303.78 / 512
- End-marker rate: 43.08%
- Length-cap rate: 24.85%
- All-headings rate: 83.98%
- Explicit-answer leakage diagnostic: 21.99%
- Adequacy gate: FAIL
- Binding verdict: `inadequate_intervention`

### Cross-seed top-quarter position selection

| Held-out seed | Problems | Selected | Unselected |
|---:|---:|---:|---:|
| 20260802 | 80 | -1.43% | -2.87% |
| 20260803 | 80 | -5.44% | -3.88% |
| 20260804 | 80 | -5.17% | -2.43% |
