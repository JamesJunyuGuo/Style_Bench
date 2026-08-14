# Gate 0-R Behavioral Substrate Repair

- Manifest SHA256: `0e8335e8e7676fb4ef639e8acd5bb57b76da21b585c720812e1c0cc94e4534f7`
- Status: `no_repaired_pretrained_substrate`
- Selected model: `None`

## Qwen/Qwen2.5-1.5B-Instruct

- Positive controls pass: `False`
- Eligible complex cells: `[]`

| Cell | Parse | Exact | Chance-margin 95% CI | Preference | Pass |
|---|---:|---:|---:|---:|:---:|
| format_copy | 0.000 | 0.000 | [-0.000, -0.000] | n/a | False |
| shift_explicit | 0.000 | 0.000 | [-0.000, -0.000] | 0.625 | False |
| shift_induced | 0.062 | 0.000 | [-0.000, -0.000] | 0.750 | False |
| program_explicit | 0.375 | 0.000 | [-0.000, -0.000] | 0.500 | False |
| program_induced | 0.250 | 0.000 | [-0.000, -0.000] | 0.562 | False |
| finite_state_explicit | 0.000 | 0.000 | [-0.000, -0.000] | 0.500 | False |
| finite_state_induced | 0.062 | 0.000 | [-0.000, -0.000] | 0.625 | False |

## Qwen/Qwen2.5-3B-Instruct

- Positive controls pass: `False`
- Eligible complex cells: `[]`

| Cell | Parse | Exact | Chance-margin 95% CI | Preference | Pass |
|---|---:|---:|---:|---:|:---:|
| format_copy | 0.375 | 0.375 | [0.125, 0.500] | n/a | False |
| shift_explicit | 0.750 | 0.125 | [-0.000, 0.375] | 0.625 | False |
| shift_induced | 0.875 | 0.000 | [-0.000, -0.000] | 0.688 | False |
| program_explicit | 0.125 | 0.000 | [-0.000, -0.000] | 0.500 | False |
| program_induced | 0.812 | 0.000 | [-0.000, -0.000] | 0.688 | False |
| finite_state_explicit | 0.250 | 0.000 | [-0.000, -0.000] | 0.500 | False |
| finite_state_induced | 0.688 | 0.000 | [-0.000, -0.000] | 0.438 | False |

## Qwen/Qwen2.5-7B-Instruct

- Positive controls pass: `False`
- Eligible complex cells: `[]`

| Cell | Parse | Exact | Chance-margin 95% CI | Preference | Pass |
|---|---:|---:|---:|---:|:---:|
| format_copy | 1.000 | 1.000 | [1.000, 1.000] | n/a | True |
| shift_explicit | 0.875 | 0.750 | [0.500, 1.000] | 1.000 | False |
| shift_induced | 0.500 | 0.125 | [-0.000, 0.250] | 0.812 | False |
| program_explicit | 0.625 | 0.000 | [-0.000, -0.000] | 0.500 | False |
| program_induced | 0.500 | 0.000 | [-0.000, -0.000] | 0.625 | False |
| finite_state_explicit | 0.625 | 0.000 | [-0.000, -0.000] | 0.375 | False |
| finite_state_induced | 1.000 | 0.000 | [-0.000, -0.000] | 0.812 | False |
