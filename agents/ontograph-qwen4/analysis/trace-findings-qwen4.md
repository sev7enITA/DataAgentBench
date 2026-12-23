# Where the Qwen4 run loses points

The Qwen4 catalog arm passed 83 of 270 trials, for a dataset-macro Pass@1 of **27.12%**. The baseline passed 79 of 270, for **24.39%**. Of 270 pairs matched by dataset, question and repetition, 66 passed in both arms, 17 passed only with the catalog, 13 passed only with the baseline and 174 failed in both. The catalog advantage was 2.73 percentage points in this run.

The first experiment should correct the MongoDB action format. One field rename would make 60 rejected actions pass the adapter's structural checks. The larger research target is solving questions that repeatedly failed. The catalog arm never passed 29 of 54 questions, passed 16 intermittently and passed nine on every repetition. Even perfect performance on all 16 intermittent questions would yield only **40.32% macro Pass@1** if the 29 unsolved questions stayed at zero. Twenty-eight questions went unsolved in both arms.

## Loss by dataset

Each dataset carries one twelfth of the macro score. Within a dataset, every question has five trials. Headroom is the maximum increase in the overall macro score if that dataset alone reached 100% and the other datasets stayed fixed. It is an upper bound.

| Dataset | Baseline passes | Catalog passes | Catalog Pass@1 | Catalog questions at 0/5 | Headroom, pp |
|---|---:|---:|---:|---:|---:|
| DEPS_DEV_V1 | 0/10 | 0/10 | 0.00% | 2/2 | 8.33 |
| PANCANCER_ATLAS | 0/15 | 0/15 | 0.00% | 3/3 | 8.33 |
| PATENTS | 0/15 | 0/15 | 0.00% | 3/3 | 8.33 |
| agnews | 0/20 | 1/20 | 5.00% | 3/4 | 7.92 |
| yelp | 6/35 | 4/35 | 11.43% | 5/7 | 7.38 |
| stockmarket | 5/25 | 5/25 | 20.00% | 4/5 | 6.67 |
| GITHUB_REPOS | 5/20 | 6/20 | 30.00% | 2/4 | 5.83 |
| bookreview | 3/15 | 5/15 | 33.33% | 1/3 | 5.56 |
| googlelocal | 6/20 | 8/20 | 40.00% | 2/4 | 5.00 |
| music_brainz_20k | 6/15 | 7/15 | 46.67% | 1/3 | 4.44 |
| crmarenapro | 35/65 | 34/65 | 52.31% | 3/13 | 3.97 |
| stockindex | 13/15 | 13/15 | 86.67% | 0/3 | 1.11 |

CRM and Yelp each lost 31 catalog trials. The opportunity on Yelp is almost twice as large in macro points. Conversely, DEPS_DEV_V1 lost ten trials, but a single additional pass there is worth 0.83 macro points.

## Observable signals across all catalog traces

| Signal, counted once per episode | Failed (187) | Passed (83) |
|---|---:|---:|
| At least one tool observation with a nonempty error | 133 | 26 |
| Reached the reserved final turn after 12 tool turns | 78 | 5 |
| A query returned zero rows | 61 | 14 |
| Python compute returned a nonzero exit code | 45 | 11 |
| Mongo rejected the action shape and the payload included `aggregate` | 38 | 4 |
| A result was flagged at the 500-row retention limit | 33 | 2 |

These signals overlap. A trial can recover from an error and pass. The row-limit flag fires on exactly 500 retained rows, including results with exactly 500 rows in the source. It warrants a completeness check. None of the counts measures the score a fix would recover.

## Two exact answers rejected by the pinned grader

In `GITHUB_REPOS-query2-3-catalog` and `GITHUB_REPOS-query2-4-catalog`, the complete final answer matches the reference repository name exactly. Both recorded verdicts are failures. The pinned validator iterates over candidate windows three characters longer than its target. An exact-length answer yields zero windows and the function returns failure. These two trials represent 0.83 macro percentage points. The report retains the submitted score of 27.12%. This is a grader issue to raise upstream with an exact-length regression case. Any score revision belongs to the benchmark maintainers. [Pinned validator](https://github.com/ucbepic/DataAgentBench/blob/bf0751f801daf90ccf8bcc2b7910313a5e66e4f6/query_GITHUB_REPOS/query2/validate.py)

The maintainers also flagged two successful StockIndex trials for permissive grading. Their sensitivity check gives 26.01% for the catalog arm when both are excluded. This is separate from the exact-length issue. [Maintainer audit](https://github.com/ucbepic/DataAgentBench/blob/01567f48bfcefa108e0596b3de50bccfc6ad6d26/docs/data/leaderboards.json)

## Experiments in priority order

1. **Correct the MongoDB argument mismatch.** All 64 calls rejected with the Mongo action-shape error supplied `aggregate`. The adapter expects `pipeline`. Thirteen AG News episodes and 29 Yelp episodes encountered this mismatch. In 61 of the 64 rejected calls the payload contained exactly `collection` and `aggregate`. In 60, renaming the field would satisfy the runner's structural pipeline checks. Those 60 calls occurred in 40 catalog episodes, of which 36 failed and four passed. The baseline had 51 structurally compatible cases across 37 episodes, of which 33 failed. In `agnews-query2-0-catalog`, turns 8 and 11 repeated the error. In `yelp-query3-0-catalog`, the call failed on turn 3, then ran with `pipeline` on turn 4, and the final answer still failed. Test an unambiguous canonical example or a narrow alias subject to the same existing validation. In a separate experiment, show one explicit Python compute example using `results["result_N"]`. Bare result-variable names accounted for 34 of 40 Python `NameError` events. Measure rejected calls, recovered turns and paired pass changes.
2. **Track coverage before joining or aggregating across stores.** In `GITHUB_REPOS-query1-2-catalog`, turn 4 selected a 200-repository sample, turn 6 failed on a bare result variable, turn 7 hit the 500-row limit, and the final proportion described a sample. In `PATENTS-query1-0-catalog`, SQLite interrupted turns 4 and 6. Turns 5, 7 and 8 returned 500 rows each. Turn 10 computed from the last capped result. Test native aggregation, bounded transfer of distinct keys, and a final check that numerator, denominator and join coverage refer to the requested population. Count unsupported population-wide answers and capped intermediate results. Run the same change on StockIndex, where 13/15 already pass, to detect regressions.
3. **Choose a cross-store plan before spending the tool budget.** In `PANCANCER_ATLAS-query1-0-catalog`, turns 1–9 inspected clinical schema metadata, turn 10 queried the clinical table and turn 11 returned to schema inspection. The episode never read the molecular store needed for the requested calculation. In `DEPS_DEV_V1-query2-4-catalog`, turns 8–10 each hit the 25-second DuckDB timeout. Across the entire catalog arm, this explicit DuckDB timeout appeared five times in three episodes. Test a generic plan that names required sources, join keys and groupings, then asks for a cheaper or partitioned operation after an interruption. Keep timeout and turn limits fixed in this experiment. Measure successful use of the required sources, changes to the query plan after an error and newly solved questions in the three zero-score datasets.
4. **Test a larger execution budget separately.** The reserved final turn was used in 78 failures and five successes. A longer budget may help when an episode has already obtained partial evidence. It can also extend repeated metadata inspection or rejected calls. Compare the fixed-budget winner with a separately labeled higher-budget run and record model calls, wall time and incremental passes.

Use the historical IDs above for diagnosis. Keep previous answers, validators and this analysis outside every inference context. Freeze the candidate before full evaluation. Run both arms with matched seeds, score all 54 questions offline, and report paired gains and regressions, dataset-macro Pass@1, the count of previously unsolved questions now passed, and cost. A full rerun on this public benchmark tests reproducibility. Untouched tasks are needed to measure generalization after diagnosis.

## Evidence and counting conventions

The two frozen trace indexes contain 270 records each. Each recorded SHA-256 matched the local JSONL file and the corresponding member of the submitted trace archive. The recorded pass flags reproduce the two macro scores above using the pinned offline validators' verdicts. Episode IDs match archive directory names. Tool turns use the zero-based indices in each JSONL file. Percentages are rounded after aggregation. The counterfactual 40.32% gives full credit to each question with any catalog pass, then averages question fractions within each dataset and gives each of the 12 datasets equal weight.
