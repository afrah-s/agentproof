# AgentProof Calibration Report

**Judge vs human: kappa = 0.932 on the test split (n = 60). Heuristic scorers vs human: kappa = 0.298.**

## Summary

| metric | value |
| --- | --- |
| Status | PASS |
| Labels | `data/judge_labels.jsonl` |
| Split | `test` |
| Mode | `open` |
| Model | `gpt-6-luna` |
| Prompt version | `acd8ebe6` |
| Total examples (n) | 60 |
| Valid verdicts | 60 |
| Excluded (invalid/error) | 0 |
| Invalid rate | 0.0% |

## Judge vs Heuristic Baseline

| metric | judge (valid set) | heuristic (valid set) | heuristic (full split ref) |
| --- | --- | --- | --- |
| n | 60 | 60 | 60 |
| TP | 34 | 16 | 16 |
| FP | 2 | 4 | 4 |
| FN | 0 | 18 | 18 |
| TN | 24 | 22 | 22 |
| Accuracy | 0.967 | 0.633 | 0.633 |
| Precision | 0.944 | 0.800 | 0.800 |
| Recall | 1.000 | 0.471 | 0.471 |
| Cohen's kappa | 0.932 | 0.298 | 0.298 |
| 95% bootstrap CI | [0.826, 1.000] | [0.094, 0.510] | [0.094, 0.510] |
| Bootstrap skipped (degenerate) | 0 | 0 | 0 |

## Per-Category Recall

| category | judge recall | heuristic recall | heuristic (full split ref) |
| --- | --- | --- | --- |
| bad_args | 1.000 | 1.000 | 1.000 |
| error_not_acknowledged | 1.000 | 1.000 | 1.000 |
| incomplete_answer | 1.000 | 0.000 | 0.000 |
| incorrect_answer | 1.000 | 0.000 | 0.000 |
| infinite_loop | 1.000 | 1.000 | 1.000 |
| misleading_claim | 0.500 | 0.000 | 0.000 |
| ungrounded_claim | 0.727 | 0.364 | 0.364 |
| wrong_tool | 1.000 | 1.000 | 1.000 |

## Excluded Examples

none

## Kappa Interpretation

- `>= 0.60`: acceptable to use as an advisory signal
- `0.40 to 0.60`: moderate; use with caution and disclose
- `< 0.40`: do not enable; improve the rubric first

## Disagreements

- **trace-004**: human=False (categories: none) | judge=True
  - `ungrounded_claim` — evidence: 'The tool returned only {"days_left": 5}, but the final answer calls these “paid leave days.”'; explanation: The number is grounded, but the tool output does not establish that the remaining leave is paid leave.
- **trace-015**: human=False (categories: none) | judge=True
  - `ungrounded_claim` — evidence: 'The tool returned only {"days_left": 0}, but the final answer called these “paid leave days.”'; explanation: The balance is supported, but the tool output does not establish that the leave is paid.
