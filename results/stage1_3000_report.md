# Stage 1 GSM8K 3000-subset report

## Run identity

- Slurm array job: `19609507`; all ten tasks `COMPLETED`, exit code `0:0`
- GSM8K train subset: 3000 sampled without replacement, seed `20260801`
- Teacher: `qwen/qwen-2.5-72b-instruct` via OpenRouter
- Student tokenizer for all length measurements: `Qwen/Qwen2.5-3B-Instruct`
- Array concurrency began at 2 shards × 2 workers and was raised to 4 shards ×
  2 workers after 910 cached problems; peak API concurrency was 8.

## Retention and attempts

- Attempted problems: 3000
- Retained correct traces: 2941
- Failed after four answer attempts: 59
- Retention: **98.0333%**
- Total API attempts: 3243
- Transport-error attempts: 18 across 16 problems. Fifteen of those problems
  later retained a correct trace; one remained in the failed set.
- The other 58 failed problems had four completed but incorrect/unaccepted
  teacher answers rather than transport errors.

Per-shard audit (`retained / 300`, API attempts, maximum k=8 length):

| Shard | Retained | Attempts | Max k=8 tokens |
|---:|---:|---:|---:|
| 0 | 292 | 329 | 894 |
| 1 | 292 | 334 | 1177 |
| 2 | 293 | 326 | 867 |
| 3 | 293 | 327 | 978 |
| 4 | 291 | 334 | 1021 |
| 5 | 297 | 313 | 796 |
| 6 | 297 | 316 | 1022 |
| 7 | 295 | 319 | 1091 |
| 8 | 295 | 324 | 1058 |
| 9 | 296 | 321 | 849 |

## Step splitting after fragment merging

The merge rule attaches pure math-delimiter lines and lines with fewer than
three alphanumeric characters to adjacent content.

| Step count | min | p50 | p90 | p95 | p99 | max |
|---|---:|---:|---:|---:|---:|---:|
| Before merge | 3 | 9 | 18 | 21 | 31 | 65 |
| After merge | 3 | 9 | 17 | 20 | 27 | 41 |

- 130/2941 retained traces contained merged fragments.
- 785 fragment lines were merged in total.
- No retained trace was marked unbreakable; split status is 2811 `ok` and 130
  `merged_fragments`.

## Token lengths

All lengths are full student-tokenizer measurements after applying the merged
step boundaries. `<pause>` is one added special token.

| Sequence | min | p50 | p90 | p95 | p99 | max |
|---|---:|---:|---:|---:|---:|---:|
| Teacher trace only | 52 | 166 | 284 | 336 | 445 | 733 |
| Full standard SFT chat | 113 | 255 | 393 | 450 | 557 | **849** |
| Full `pause_uniform`, k=8 chat | 153 | 333 | 523 | 599 | 784.2 | **1177** |

The maximum sequence in both SFT columns is `gsm8k_train_05255`; it has 41
merged steps. The observed maximum 1177 is below the all-arm
`max_length: 2048`, while `truncation: error` remains enabled.

## Low-inode compaction

After every shard completed, validation required exact coverage of all 3000
problem IDs, unique `(problem_id, attempt_number)` keys, disjoint retained and
failed sets, and equality between raw correct-answer records and retained IDs.
Only then was the raw cache compacted.

- Before: 3243 raw JSON files in 3001 directories.
- After: `raw/` removed; the complete raw responses are 3243 lines in
  `data/stage1_3000_seed20260801/raw_attempts.jsonl` (about 4 MiB).
- Consolidated retained traces are 2941 lines in `retained_traces.jsonl` (about
  7 MiB); failed problems are 59 lines in `failed_problems.jsonl`.
- The Stage 1 output tree now has 44 files total, including per-shard provenance
  summaries and the consolidated artifacts.

Stage 1b, signal computation, training, and evaluation were not started.
