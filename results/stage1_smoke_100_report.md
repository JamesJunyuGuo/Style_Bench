# Stage 1 GSM8K 100-problem smoke report

## Run identity

- Slurm job: `19607435`
- Final state: `COMPLETED`, exit code `0:0`
- Elapsed: `00:07:13`
- Teacher requested and returned: `qwen/qwen-2.5-72b-instruct`
- Subset: 100 GSM8K train problems sampled without replacement, seed `20260801`
- Temperature: `0.7`
- Maximum answer attempts per problem: 4
- Raw responses cached by `problem_id` and attempt number

## Retention and retries

- Attempted problems: 100
- Retained correct traces: 98
- Failed after four attempts: 2
- Retention rate: 98%
- Total API attempts: 109
- API/transport errors: 0
- All 109 answers used the explicit `Final answer:` marker; no fallback answer extraction was used.
- Of the 98 retained traces, 97 succeeded on attempt 1 and one succeeded on attempt 4.
- Both failed problems produced a parseable but wrong answer on all four attempts:
  - `gsm8k_train_03715`: predicted 95 four times; gold 115.
  - `gsm8k_train_05458`: predicted 192 four times; gold 172.

## Newline step splitting

- Merge rule: a pure math-delimiter line, or any line with fewer than three
  alphanumeric characters, is attached to adjacent content. Opening delimiters
  prepend the next content line; closing delimiters and other fragments append
  to the preceding content line.
- Before merging: min 4, p50 10, p90 16.3, p95 19.45, p99 26.3, max 36.
- After merging: min 4, p50 10, p90 16, p95 17.3, p99 22, max 22.
- No retained trace was unbreakable: every trace yielded at least four non-empty lines.
- Five traces merged 46 formatting-fragment lines in total:
  `04064` 15→11, `04927` 36→22, `05108` 19→11, `05224` 25→17,
  and `06388` 26→14.
- Exact before histogram (`steps: traces`): 4:1, 5:7, 6:12, 7:9, 8:8,
  9:9, 10:7, 11:12, 12:5, 13:8, 14:2, 15:4, 16:4, 17:2, 19:3,
  22:2, 25:1, 26:1, 36:1.
- Exact after histogram: 4:1, 5:7, 6:12, 7:9, 8:8, 9:9, 10:7,
  11:14, 12:5, 13:8, 14:3, 15:3, 16:4, 17:3, 19:2, 22:3.

## Token lengths

Lengths use the cached `Qwen/Qwen2.5-3B-Instruct` tokenizer with `<pause>` added as one special token. The k=8 measurement preserves the original trace verbatim and inserts eight `<pause>` tokens at each merged step start.

| Sequence | min | p50 | p90 | p95 | p99 | max |
|---|---:|---:|---:|---:|---:|---:|
| Teacher trace only | 75 | 169.5 | 268.6 | 297.55 | 364.15 | 369 |
| Full standard SFT chat | 139 | 261 | 362.5 | 414.95 | 472.36 | 484 |
| Full `pause_uniform`, k=8 chat | 184 | 341.5 | 483.5 | 540.85 | 646.06 | 648 |

All arms now share `max_length: 2048` and `truncation: error` through
`configs/sft_common.yaml`. This smoke gives an observed k=8 maximum of 648, not
a full-data upper bound.

## Complete trace examples and actual splits

### Shortest trace: `gsm8k_train_06071`

- Trace tokens: 75
- Standard SFT tokens: 139
- k=8 uniform-pause SFT tokens: 187
- Split result: 6 steps, no blank lines, no fragmentation flag

Raw trace:

```text
Bob orders a pizza with 8 slices.
He eats half of the pizza.
Half of 8 slices is 8 / 2 = 4 slices.
Each slice is 300 calories.
The total calories Bob consumed is 4 slices * 300 calories/slice = 1200 calories.
Final answer: 1200.
```

Actual non-empty-line split:

1. `Bob orders a pizza with 8 slices.`
2. `He eats half of the pizza.`
3. `Half of 8 slices is 8 / 2 = 4 slices.`
4. `Each slice is 300 calories.`
5. `The total calories Bob consumed is 4 slices * 300 calories/slice = 1200 calories.`
6. `Final answer: 1200.`

### Near-median trace: `gsm8k_train_04472`

- Trace tokens: 169
- Standard SFT tokens: 244
- k=8 uniform-pause SFT tokens: 324
- Split result: 10 steps, no blank lines, no fragmentation flag

Raw trace:

```text
First, calculate the total calories Jimmy consumes from the cookies.
Each cookie contains 50 calories, and Jimmy eats 7 cookies.
So, the total calories from cookies are 50 * 7 = 350 calories.
Next, determine how many more calories Jimmy needs to reach 500 calories.
The total desired calories are 500, and he has already consumed 350 calories from cookies.
So, the remaining calories needed are 500 - 350 = 150 calories.
Now, calculate how many crackers Jimmy needs to eat to consume the remaining 150 calories.
Each cracker contains 15 calories.
So, the number of crackers needed is 150 / 15 = 10 crackers.
Final answer: 10.
```

Actual non-empty-line split:

1. `First, calculate the total calories Jimmy consumes from the cookies.`
2. `Each cookie contains 50 calories, and Jimmy eats 7 cookies.`
3. `So, the total calories from cookies are 50 * 7 = 350 calories.`
4. `Next, determine how many more calories Jimmy needs to reach 500 calories.`
5. `The total desired calories are 500, and he has already consumed 350 calories from cookies.`
6. `So, the remaining calories needed are 500 - 350 = 150 calories.`
7. `Now, calculate how many crackers Jimmy needs to eat to consume the remaining 150 calories.`
8. `Each cracker contains 15 calories.`
9. `So, the number of crackers needed is 150 / 15 = 10 crackers.`
10. `Final answer: 10.`

### Longest trace and fragmentation example: `gsm8k_train_04927`

- Trace tokens: 369
- Standard SFT tokens: 470
- k=8 uniform-pause SFT tokens: 646
- Split result: 36 raw non-empty lines become 22 merged steps; 14 delimiter fragments merged

Raw trace:

```text
To find the average height of the trees that Jackie climbed, we need to follow these steps:

1. Identify the heights of all the trees Jackie climbed.
2. Add the heights together.
3. Divide the total height by the number of trees to find the average.

**Step 1: Identify the heights of the trees.**

- The first tree is 1000 feet tall.
- The next two trees are each half as tall as the first tree, so they are:
  \[
  \frac{1000}{2} = 500 \text{ feet tall}
  \]
- The last tree is 200 feet taller than the first tree, so it is:
  \[
  1000 + 200 = 1200 \text{ feet tall}
  \]

**Step 2: Add the heights together.**

The total height of all the trees is:
\[
1000 + 500 + 500 + 1200
\]

Let's break this down:
\[
1000 + 500 = 1500
\]
\[
1500 + 500 = 2000
\]
\[
2000 + 1200 = 3200
\]

So, the total height of the trees is 3200 feet.

**Step 3: Divide the total height by the number of trees to find the average.**

Jackie climbed 4 trees, so the average height is:
\[
\frac{3200}{4} = 800 \text{ feet}
\]

Final answer: 800.
```

Actual merged-step split:

1. `To find the average height of the trees that Jackie climbed, we need to follow these steps:`
2. `1. Identify the heights of all the trees Jackie climbed.`
3. `2. Add the heights together.`
4. `3. Divide the total height by the number of trees to find the average.`
5. `**Step 1: Identify the heights of the trees.**`
6. `- The first tree is 1000 feet tall.`
7. `- The next two trees are each half as tall as the first tree, so they are:`
8. `\[\n\frac{1000}{2} = 500 \text{ feet tall}\n\]`
9. `- The last tree is 200 feet taller than the first tree, so it is:`
10. `\[\n1000 + 200 = 1200 \text{ feet tall}\n\]`
11. `**Step 2: Add the heights together.**`
12. `The total height of all the trees is:`
13. `\[\n1000 + 500 + 500 + 1200\n\]`
14. `Let's break this down:`
15. `\[\n1000 + 500 = 1500\n\]`
16. `\[\n1500 + 500 = 2000\n\]`
17. `\[\n2000 + 1200 = 3200\n\]`
18. `So, the total height of the trees is 3200 feet.`
19. `**Step 3: Divide the total height by the number of trees to find the average.**`
20. `Jackie climbed 4 trees, so the average height is:`
21. `\[\n\frac{3200}{4} = 800 \text{ feet}\n\]`
22. `Final answer: 800.`
