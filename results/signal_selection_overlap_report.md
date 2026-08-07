# 3B placement-signal top-25% overlap audit

## Scope and definitions

- Input: `data/stage1b_signals_qwen25_3b/signals_qwen25_3b.jsonl`
- Validated trajectories: **2,941/2,941**; every row is `status=ok`.
- Steps per trajectory: min 3, median 9, mean 10.583, max 41.
- Selected steps for `random` / `nll` / `excess_nll` / `depth_sat`:
  `max(1, ceil(0.25 * n_steps))`; min 1, median 3, mean 3.045, max 11.
- `uniform` follows the actual `pause_uniform` arm in SPEC §1.3/§2.1 and selects
  **every step**. It is therefore not a same-cardinality top-25% set. Its comparisons
  are reported with Jaccard; the result is mechanically determined by the selected-set
  size and must not be read as signal agreement.
- `random` uses fixed seed **20260802**. Each step is ranked by SHA-256 of
  `seed:problem_id:step_index`, and the lowest ranks are selected. This makes the set
  reproducible and independent of JSONL row order.
- Primary five-way metric: Jaccard = `|A intersect B| / |A union B|`.
- For the four equal-cardinality top-25% sets, overlap@k is additionally reported as
  `|A intersect B| / k`. Exact match means the complete selected-index sets are equal.

All stored signal sets passed count, uniqueness, and bounds validation. This was a CPU-only
analysis; no signal was recomputed and no training or GPU job was started.

## Mean Jaccard matrix

| | uniform | random | nll | excess_nll | depth_sat |
|---|---:|---:|---:|---:|---:|
| **uniform** | 1.0000 | 0.2967 | 0.2967 | 0.2967 | 0.2967 |
| **random** | 0.2967 | 1.0000 | 0.2080 | 0.2032 | 0.2061 |
| **nll** | 0.2967 | 0.2080 | 1.0000 | 0.1625 | 0.2245 |
| **excess_nll** | 0.2967 | 0.2032 | 0.1625 | 1.0000 | 0.2452 |
| **depth_sat** | 0.2967 | 0.2061 | 0.2245 | 0.2452 | 1.0000 |

The four `uniform` off-diagonal entries are identical because every top-25% set is a
subset of the all-step uniform set. Per trajectory their Jaccard is exactly `k/n_steps`.

## Pairwise Jaccard distributions

| Pair | Mean | Median | P10 | P25 | P75 | P90 | Min | Max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| uniform–random | 0.2967 | 0.2857 | 0.2500 | 0.2667 | 0.3333 | 0.3333 | 0.2500 | 0.4000 |
| uniform–nll | 0.2967 | 0.2857 | 0.2500 | 0.2667 | 0.3333 | 0.3333 | 0.2500 | 0.4000 |
| uniform–excess_nll | 0.2967 | 0.2857 | 0.2500 | 0.2667 | 0.3333 | 0.3333 | 0.2500 | 0.4000 |
| uniform–depth_sat | 0.2967 | 0.2857 | 0.2500 | 0.2667 | 0.3333 | 0.3333 | 0.2500 | 0.4000 |
| random–nll | 0.2080 | 0.2000 | 0.0000 | 0.0000 | 0.3333 | 0.4000 | 0.0000 | 1.0000 |
| random–excess_nll | 0.2032 | 0.2000 | 0.0000 | 0.0000 | 0.3333 | 0.4286 | 0.0000 | 1.0000 |
| random–depth_sat | 0.2061 | 0.2000 | 0.0000 | 0.0000 | 0.3333 | 0.4000 | 0.0000 | 1.0000 |
| nll–excess_nll | **0.1625** | 0.1429 | 0.0000 | 0.0000 | 0.3333 | 0.3333 | 0.0000 | 1.0000 |
| nll–depth_sat | 0.2245 | 0.2000 | 0.0000 | 0.0000 | 0.3333 | 0.5000 | 0.0000 | 1.0000 |
| excess_nll–depth_sat | **0.2452** | 0.2000 | 0.0000 | 0.0000 | 0.3333 | 0.5000 | 0.0000 | 1.0000 |

Jaccard histogram counts (`N=2,941` for every pair):

| Pair | =0 | (0,.25] | (.25,.50] | (.50,.75] | (.75,1) | =1 |
|---|---:|---:|---:|---:|---:|---:|
| uniform–any top-25% set | 0 | 636 | 2,305 | 0 | 0 | 0 |
| random–nll | 935 | 986 | 907 | 17 | 0 | 96 |
| random–excess_nll | 988 | 927 | 913 | 28 | 0 | 85 |
| random–depth_sat | 951 | 959 | 926 | 15 | 0 | 90 |
| nll–excess_nll | 1,252 | 863 | 778 | 44 | 1 | 3 |
| nll–depth_sat | 804 | 878 | 1,176 | 53 | 0 | 30 |
| excess_nll–depth_sat | 779 | 917 | 1,058 | 51 | 0 | 136 |

## Equal-cardinality top-25% overlap@k

This is the most direct interpretation of “what fraction of selected steps overlap” for
`random` / `nll` / `excess_nll` / `depth_sat`, because both sets have the same `k`.

| Pair | Mean | Median | P10 | P25 | P75 | P90 | Min | Max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| random–nll | 0.3011 | 0.3333 | 0.0000 | 0.0000 | 0.5000 | 0.5714 | 0.0000 | 1.0000 |
| random–excess_nll | 0.2943 | 0.3333 | 0.0000 | 0.0000 | 0.5000 | 0.6000 | 0.0000 | 1.0000 |
| random–depth_sat | 0.2988 | 0.3333 | 0.0000 | 0.0000 | 0.5000 | 0.5714 | 0.0000 | 1.0000 |
| nll–excess_nll | **0.2455** | 0.2500 | 0.0000 | 0.0000 | 0.5000 | 0.5000 | 0.0000 | 1.0000 |
| nll–depth_sat | 0.3314 | 0.3333 | 0.0000 | 0.0000 | 0.5000 | 0.6667 | 0.0000 | 1.0000 |
| excess_nll–depth_sat | **0.3462** | 0.3333 | 0.0000 | 0.0000 | 0.5000 | 0.6667 | 0.0000 | 1.0000 |

The three random-control means are tightly grouped around 0.30. Against that fixed-seed
reference, `nll–excess_nll` overlaps less (0.2455), while `nll–depth_sat` (0.3314) and
`excess_nll–depth_sat` (0.3462) overlap more. This is descriptive, not an inferential
test over random seeds.

## Completely identical selection sets

| Pair | Identical trajectories | Fraction |
|---|---:|---:|
| uniform–random | 0 / 2,941 | 0.0000% |
| uniform–nll | 0 / 2,941 | 0.0000% |
| uniform–excess_nll | 0 / 2,941 | 0.0000% |
| uniform–depth_sat | 0 / 2,941 | 0.0000% |
| random–nll | 96 / 2,941 | 3.2642% |
| random–excess_nll | 85 / 2,941 | 2.8902% |
| random–depth_sat | 90 / 2,941 | 3.0602% |
| nll–excess_nll | **3 / 2,941** | **0.1020%** |
| nll–depth_sat | 30 / 2,941 | 1.0201% |
| excess_nll–depth_sat | **136 / 2,941** | **4.6243%** |

The complete machine-readable result, including exact empirical value counts for every
pair and both metrics, is `results/signal_selection_overlap.json`. The reproducible
implementation is `src/analyze_signal_overlap.py`.
