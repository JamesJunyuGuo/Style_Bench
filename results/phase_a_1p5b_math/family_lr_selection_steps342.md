# Phase-A family LR selection: 1.5B / MATH

Dev-only selection at the frozen 342-optimizer-step duration. Both families use two candidate LRs and two independent training seeds per candidate.

## Standard family

| LR | Seed accuracies | Pooled accuracy | Truncation |
|---:|---:|---:|---:|
| 2e-06 | 52.53%, 52.67% | 52.60% | 0.23% |
| 4e-06 | 54.00%, 52.40% | 53.20% | 0.17% |

Selected standard LR: **4e-06**.

## Pause family: pause_uniform, B=64

| LR | Seed accuracies | Pooled accuracy | Emission by seed | Mean emitted / B | Cap hits | Pause NLL | Non-pause NLL |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1e-05 | 47.13%, 48.80% | 47.97% | 100.00%, 100.00% | 0.987 | 2 | 0.0408 | 0.0375 |
| 2e-05 | 40.47%, 41.67% | 41.07% | 100.00%, 100.00% | 0.973 | 1 | 0.0384 | 0.0286 |

Selected pause LR: **1e-05**.
Pause family ready for the B sweep: **True**. A zero-emission seed is treated as an implementation failure; no arbitrary 95% emission threshold selects LR.

The pause/non-pause losses are final-checkpoint teacher-forced NLLs on the same deterministic 64-example training sample, not online training-loss curves.
