# 1.5B/MATH excess-NLL sign audit

`excess_nll` is recomputed as local Qwen2.5-1.5B-Instruct NLL minus local
Qwen2.5-14B-Instruct NLL on identical teacher-forced tokens.

## Relative-pattern checks

- Global student/reference Spearman: 0.932394.
- Median within-trace Spearman: 0.923077.
- Median hardest-quarter overlap: 0.800000.
- Rendered input identical: True.
- Token IDs identical: True.
- Offset mappings identical: True.

## Boxed-answer sign breakdown

- Final step contains `\boxed{}` in 6363/6434 traces (98.90%).

| Step group | Count | Mean 1.5B NLL | Mean 14B NLL | Mean excess | Negative fraction |
|---|---:|---:|---:|---:|---:|
| all | 129218 | 0.215022 | 0.208433 | 0.006589 | 35.63% |
| boxed | 6371 | 1.015020 | 1.311977 | -0.296957 | 63.82% |
| nonboxed | 122847 | 0.173533 | 0.151202 | 0.022331 | 34.17% |
| final | 6434 | 1.010209 | 1.305602 | -0.295393 | 63.60% |
| nonfinal | 122784 | 0.173353 | 0.150940 | 0.022413 | 34.17% |
| final_boxed | 6363 | 1.015576 | 1.313213 | -0.297636 | 63.88% |
| final_nonboxed | 71 | 0.529223 | 0.623528 | -0.094305 | 38.03% |

## Comparison with the prior 3B/GSM8K diagnostic

- GSM8K overall/final/non-final mean excess: -0.2037, -1.8622, -0.0306.
- MATH overall/final/non-final mean excess: 0.006589, -0.295393, 0.022413.

## Complete same-trajectory inputs

Problem: `math_train_02766`.

### 1.5B input

```text
<|im_start|>system
You are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>
<|im_start|>user
Compute $\cos 90^\circ$.<|im_end|>
<|im_start|>assistant
To find the value of \(\cos 90^\circ\), we can use the unit circle, which is a circle with a radius of 1 centered at the origin of the coordinate plane.

1. On the unit circle, an angle of \(90^\circ\) corresponds to the point where the terminal side of the angle intersects the circle.
2. The coordinates of this point are \((0, 1)\).
3. The cosine of an angle in the unit circle is the x-coordinate of the corresponding point.
4. Therefore, \(\cos 90^\circ\) is the x-coordinate of the point \((0, 1)\).

Thus, \(\cos 90^\circ = 0\).

Final answer: \boxed{0}<|im_end|>

```

### 14B input

```text
<|im_start|>system
You are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>
<|im_start|>user
Compute $\cos 90^\circ$.<|im_end|>
<|im_start|>assistant
To find the value of \(\cos 90^\circ\), we can use the unit circle, which is a circle with a radius of 1 centered at the origin of the coordinate plane.

1. On the unit circle, an angle of \(90^\circ\) corresponds to the point where the terminal side of the angle intersects the circle.
2. The coordinates of this point are \((0, 1)\).
3. The cosine of an angle in the unit circle is the x-coordinate of the corresponding point.
4. Therefore, \(\cos 90^\circ\) is the x-coordinate of the point \((0, 1)\).

Thus, \(\cos 90^\circ = 0\).

Final answer: \boxed{0}<|im_end|>

```

### Unified diffs

```diff
(empty)
(empty)
```

## Five automatically selected manual-inspection traces

### `math_train_02766`

Compute $\cos 90^\circ$.

Within-trace Spearman: `0.24999999999999997`.

| Step | Text | 1.5B NLL | 14B NLL | Excess |
|---:|---|---:|---:|---:|
| 0 | To find the value of \(\cos 90^\circ\), we can use the unit circle, which is a circle with a radius of 1 centered at the origin of the coordinate plane. | 0.19743 | 0.49798 | -0.30056 |
| 1 | 1. On the unit circle, an angle of \(90^\circ\) corresponds to the point where the terminal side of the angle intersects the circle. | 0.40975 | 0.22302 | 0.18672 |
| 2 | 2. The coordinates of this point are \((0, 1)\). | 0.20392 | 0.17520 | 0.02873 |
| 3 | 3. The cosine of an angle in the unit circle is the x-coordinate of the corresponding point. | 0.19763 | 0.30323 | -0.10561 |
| 4 | 4. Therefore, \(\cos 90^\circ\) is the x-coordinate of the point \((0, 1)\). | 0.23101 | 0.08055 | 0.15046 |
| 5 | Thus, \(\cos 90^\circ = 0\). | 0.11974 | 0.12068 | -0.00094 |
| 6 | Final answer: \boxed{0} | 1.68718 | 1.82270 | -0.13552 |

### `math_train_06347`

Suppose we flip four coins simultaneously: a penny, a nickel, a dime, and a quarter.  What is the probability that the penny and nickel both come up heads?

Within-trace Spearman: `0.9230769230769231`.

| Step | Text | 1.5B NLL | 14B NLL | Excess |
|---:|---|---:|---:|---:|
| 0 | To solve the problem, we need to determine the probability that both the penny and the nickel come up heads when four coins are flipped simultaneously. | 0.33881 | 0.32285 | 0.01596 |
| 1 | 1. **Determine the total number of possible outcomes:** | 0.31075 | 0.42776 | -0.11701 |
| 2 | Each coin has 2 possible outcomes (heads or tails). Since there are four coins, the total number of possible outcomes is: | 0.18236 | 0.22958 | -0.04721 |
| 3 | \[ 2 \times 2 \times 2 \times 2 = 16 \] | 0.07356 | 0.10922 | -0.03566 |
| 4 | 2. **Determine the number of favorable outcomes:** | 0.01574 | 0.06974 | -0.05400 |
| 5 | We need the penny and the nickel to both come up heads. The outcomes of the dime and the quarter can be either heads or tails, so there are: | 0.57944 | 0.36173 | 0.21772 |
| 6 | \[ 2 \times 2 = 4 \] | 0.01433 | 0.01244 | 0.00189 |
| 7 | favorable outcomes for the dime and the quarter. Therefore, the number of favorable outcomes where the penny and nickel are both heads is: | 0.59249 | 0.34296 | 0.24953 |
| 8 | \[ 1 \times 1 \times 2 \times 2 = 4 \] | 0.14551 | 0.05951 | 0.08601 |
| 9 | 3. **Calculate the probability:** | 0.00021 | 0.00031 | -0.00009 |
| 10 | The probability is the number of favorable outcomes divided by the total number of possible outcomes: | 0.05547 | 0.08003 | -0.02456 |
| 11 | \[ \frac{4}{16} = \frac{1}{4} \] | 0.00358 | 0.05938 | -0.05580 |
| 12 | Final answer: \boxed{\frac{1}{4}} | 1.35870 | 1.54913 | -0.19042 |

### `math_train_07343`

Compute $\tan \left (\operatorname{arccot} \frac{4}{7} \right).$

Within-trace Spearman: `1.0`.

| Step | Text | 1.5B NLL | 14B NLL | Excess |
|---:|---|---:|---:|---:|
| 0 | Let \( \theta = \operatorname{arccot} \frac{4}{7} \). By definition, this means that \( \cot \theta = \frac{4}{7} \). | 0.31341 | 0.33554 | -0.02213 |
| 1 | Recall that \( \cot \theta = \frac{1}{\tan \theta} \). Therefore, we have: | 0.13618 | 0.18646 | -0.05027 |
| 2 | \[ \cot \theta = \frac{4}{7} \implies \tan \theta = \frac{1}{\cot \theta} = \frac{1}{\frac{4}{7}} = \frac{7}{4} \] | 0.10250 | 0.09232 | 0.01018 |
| 3 | Thus, we have: | 0.90162 | 0.87581 | 0.02581 |
| 4 | \[ \tan \left( \operatorname{arccot} \frac{4}{7} \right) = \tan \theta = \frac{7}{4} \] | 0.02387 | 0.01375 | 0.01012 |
| 5 | Final answer: \boxed{\frac{7}{4}} | 1.21661 | 1.24226 | -0.02565 |

### `math_train_00974`

Evaluate: $(2^2)^3$.

Within-trace Spearman: `0.9999999999999998`.

| Step | Text | 1.5B NLL | 14B NLL | Excess |
|---:|---|---:|---:|---:|
| 0 | First, evaluate the expression inside the parentheses: $2^2 = 4$. | 0.63075 | 0.93419 | -0.30344 |
| 1 | Next, raise the result to the power of 3: $4^3 = 4 \times 4 \times 4 = 64$. | 0.14845 | 0.34670 | -0.19825 |
| 2 | Final answer: \boxed{64}. | 1.54071 | 4.48691 | -2.94620 |

### `math_train_04809`

Emily ordered her playing cards by suit in the order $$A,2,3,4,5,6,7,8,9,10,J,Q,K,A,2,3,\cdots.$$What is the $42$nd card?

Within-trace Spearman: `0.9515151515151515`.

| Step | Text | 1.5B NLL | 14B NLL | Excess |
|---:|---|---:|---:|---:|
| 0 | To determine the 42nd card in Emily's ordered deck, we need to understand the repeating pattern of the cards. The cards are ordered by suit in the sequence \(A, 2, 3, 4, 5, 6, 7, 8, 9, 10, J, Q, K\). | 0.26135 | 0.23604 | 0.02531 |
| 1 | First, we note that this sequence has 13 cards. To find the position of the 42nd card within this repeating sequence, we can use modular arithmetic. Specifically, we need to find the remainder when 42 is divided by 13. | 0.49087 | 0.34586 | 0.14501 |
| 2 | Calculate the division: | 1.67239 | 0.91019 | 0.76220 |
| 3 | \[ 42 \div 13 = 3 \text{ remainder } 3 \] | 0.09804 | 0.09654 | 0.00151 |
| 4 | This means: | 1.63524 | 0.50366 | 1.13158 |
| 5 | \[ 42 = 13 \times 3 + 3 \] | 0.02696 | 0.01117 | 0.01579 |
| 6 | The remainder is 3, which tells us that the 42nd card corresponds to the 3rd card in the sequence \(A, 2, 3, 4, 5, 6, 7, 8, 9, 10, J, Q, K\). | 0.05663 | 0.02917 | 0.02746 |
| 7 | The 3rd card in this sequence is the 3. | 0.79605 | 0.65831 | 0.13773 |
| 8 | Therefore, the 42nd card is: | 0.16079 | 0.20887 | -0.04808 |
| 9 | \[ \boxed{3} \] | 0.32819 | 0.14211 | 0.18607 |

