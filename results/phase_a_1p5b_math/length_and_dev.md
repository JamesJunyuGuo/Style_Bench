# 1.5B/MATH Phase-A length audit and dev freeze

- Retained traces audited: 6434
- Training max_length: 4096
- k: 8
- max steps: 68
- P_max: 544
- Common overlength traces: 0

| Arm family | Median | P90 | P95 | P99 | Maximum | >4096 | Argmax IDs |
|---|---:|---:|---:|---:|---:|---:|---|
| standard / reweight | 514 | 969 | 1066 | 1183 | 2324 | 0 | math_train_02616 |
| pause_uniform k=8 | 665 | 1209 | 1335 | 1502 | 2524 | 0 | math_train_02616 |
| top-quarter placement k=8 | 555 | 1027 | 1135 | 1257 | 2380 | 0 | math_train_02616 |

## Frozen dev

- Problems: 500
- Seed: 20260802
- Exact-question overlap with MATH-500: 0
- Conservative collision overlap with retained train: 0
- Problem-ID SHA256: `feb20f57ee547e920e91bc2b3d588c47d9b7edba33f1a05e3240986af023e1d7`
- Replaced train-colliding dev rows: 2
- Removed IDs: math_dev_02638, math_dev_04656
- Replacement IDs: math_dev_00546, math_dev_00414
