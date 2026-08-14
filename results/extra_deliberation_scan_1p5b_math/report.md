# Extra-deliberation causal scan

This is a balanced reconnaissance diagnostic, not a population accuracy estimate.
It uses semantic extra deliberation and never injects `<pause>`.

- Problems: 80
- Unique boundaries: 1552
- Paired generations: 4656
- Control accuracy: 48.5825%
- Treatment accuracy: 46.7569%
- Raw paired delta: -1.8256%
- Macro-stratified paired delta: -1.5232%
- Stratified problem-bootstrap 95% CI: [-3.0977%, +0.0037%]
- Rescue / harm: 371 / 456
- Truncated control / treatment: 44 / 72
- Unparseable control / treatment: 0 / 0
- `<pause>` string contamination: 0

## Relative-depth profile

| Bin | Pairs | Control | Treatment | Paired delta | Rescue | Harm |
|---|---:|---:|---:|---:|---:|---:|
| Q1 | 1062 | 50.66% | 48.12% | -2.54% | 10.08% | 12.62% |
| Q2 | 1212 | 49.50% | 46.95% | -2.56% | 8.25% | 10.81% |
| Q3 | 1257 | 48.45% | 48.29% | -0.16% | 8.11% | 8.27% |
| Q4 | 1125 | 45.78% | 43.56% | -2.22% | 5.51% | 7.73% |
