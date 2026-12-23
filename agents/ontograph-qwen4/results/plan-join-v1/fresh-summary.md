# Paired Qwen4 evaluation on new analytic questions

Four questions, two seeds per question, three arms and 24 completed trials. All arms used the same Qwen4 revision, sampling, seed schedule and per-turn budgets. Each arm produced one integer answer per trial, checked against an independent Python oracle.

| Arm | Correct / 8 | Gains vs combined | Losses vs combined | Model calls | Input tokens | Output tokens |
|---|---:|---:|---:|---:|---:|---:|
| combined | 8 | — | — | 67 | 86123 | 8704 |
| plan | 7 | 0 | 1 | 78 | 125843 | 12225 |
| join | 8 | 0 | 0 | 78 | 114248 | 10511 |

| Question | Combined / 2 | Plan / 2 | Join / 2 |
|---|---:|---:|---:|
| workorders | 2 | 2 | 2 |
| dispatch | 2 | 2 | 2 |
| reclaims | 2 | 1 | 2 |
| harvest | 2 | 2 | 2 |

Join checks completed in 0/8 join-arm trials. In 0/8 trials, at least one check measured an unmatched left row or multiple right matches. Among those trials, 0 changed an incorrect control answer to correct and 0 changed a correct control answer to incorrect. These are associations. Some questions deliberately require multiple matches or an unmatched-row fallback. The measurements describe only the selected evidence.

Accepted calculation plans appeared in 8/8 plan trials.

Each arm ran eight trials across four questions. The two seeds for a question reuse its data. The scores describe the fixed fixtures and do not estimate benchmark-wide accuracy.
