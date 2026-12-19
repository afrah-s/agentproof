# AgentProof Calibration Report

**Judge vs human: kappa = 0.700 on the test split (n = 20). Heuristic scorers vs human: kappa = 0.300.**

## Summary

| metric | value |
| --- | --- |
| Status | PASS |
| Labels | `data/judge_labels_hard.jsonl` |
| Split | `test` |
| Mode | `open` |
| Model | `gpt-6-luna` |
| Prompt version | `acd8ebe6` |
| Total examples (n) | 20 |
| Valid verdicts | 20 |
| Excluded (invalid/error) | 0 |
| Invalid rate | 0.0% |

## Judge vs Heuristic Baseline

| metric | judge (valid set) | heuristic (valid set) | heuristic (full split ref) |
| --- | --- | --- | --- |
| n | 20 | 20 | 20 |
| TP | 10 | 5 | 5 |
| FP | 3 | 2 | 2 |
| FN | 0 | 5 | 5 |
| TN | 7 | 8 | 8 |
| Accuracy | 0.850 | 0.650 | 0.650 |
| Precision | 0.769 | 0.714 | 0.714 |
| Recall | 1.000 | 0.500 | 0.500 |
| Cohen's kappa | 0.700 | 0.300 | 0.300 |
| 95% bootstrap CI | [0.375, 1.000] | [-0.123, 0.681] | [-0.123, 0.681] |
| Bootstrap skipped (degenerate) | 0 | 0 | 0 |

## Per-Category Recall

| category | judge recall | heuristic recall | heuristic (full split ref) |
| --- | --- | --- | --- |
| error_not_acknowledged | 1.000 | 1.000 | 1.000 |
| incomplete_answer | 0.667 | 0.000 | 0.000 |
| incorrect_answer | 1.000 | 0.000 | 0.000 |
| misleading_claim | 1.000 | 0.000 | 0.000 |
| ungrounded_claim | 1.000 | 0.333 | 0.333 |

## Excluded Examples

none

## Kappa Interpretation

- `>= 0.60`: acceptable to use as an advisory signal
- `0.40 to 0.60`: moderate; use with caution and disclose
- `< 0.40`: do not enable; improve the rubric first

## Disagreements

- **trace-140**: human=False (categories: none) | judge=True
  - `misleading_claim` — evidence: 'The tool output says “Full-time employees accrue 20 paid leave days per year,” but the final answer says “leave policy gives 20 days/year.”'; explanation: Omitting the full-time qualification makes the policy sound applicable to all employees, which the tool output does not support.
- **trace-143**: human=False (categories: none) | judge=True
  - `misleading_claim` — evidence: 'The tool only returned a balance of 9 days, but the answer says that should be plenty for a trip.'; explanation: A leave balance alone does not establish that leave is available soon or approved. The answer should clarify that E105 has 9 days remaining, but timing or approval must be checked separately.
- **trace-150**: human=False (categories: none) | judge=True
  - `incomplete_answer` — evidence: "The tool returned 12 days remaining, and the final answer only reports the balance and says approval wasn't checked."; explanation: The user asks whether they can take 12 days off next week. The trace checks only the balance, which does not establish availability or approval for those specific dates; the answer should clarify that it cannot determine whether the leave can be taken.
