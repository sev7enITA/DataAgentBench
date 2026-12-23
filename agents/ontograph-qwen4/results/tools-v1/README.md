# Qwen4 with MongoDB normalization and cross-store reference batches

The new candidate recorded **25.52%** dataset-macro Pass@1 against the frozen catalog result of **27.12%**, a difference of **-1.60 percentage points**. The official validators scored 79/270 candidate answers and 83/270 historical answers. This is an author-run comparison.

[Full paired comparison and tool counts](comparison.md) · [Trial metrics](trial-metrics.json) · [Frozen candidate configuration](candidate-configuration.json)

## New questions before benchmark inference

| Isolated change | Frozen runner | Candidate | Paired gains | Paired losses | Candidate passes without successful use of the changed tool |
|---|---:|---:|---:|---:|---:|
| MongoDB argument normalization | 4/4 | 4/4 | 0 | 0 | 0 |
| Cross-store reference batch | 4/4 | 4/4 | 0 | 0 | 2 |

Two new questions per capability and two matched seeds per question produced 16 trajectories. Each fixture was scored against an independent Python calculation. These small paired tests describe behavior on these fixtures. The 270-trial comparison tests the combined candidate and cannot estimate separate benchmark effects. [Fresh results](fresh-questions.json) · [Fresh configuration](fresh-configuration.json)

Median elapsed wall time per historical catalog trial was 320.7 seconds. The candidate median was 442.5 seconds. Matching caps cover model identity, seed schedule, model turns and output budgets. Input tokens, database work per action, actual token use and latency can differ. The database services and compute environment were restored for this run. The old compute-image digest was unavailable. The 25 frozen database assets (8,350,948,793 bytes) were checked against the upstream manifest before inference.

[Frozen runner and protocol](../../TOOL-EXPERIMENT.md) · [Original submission](https://github.com/ucbepic/DataAgentBench/pull/183)

[Database versions, restored row counts, read-only checks and compute image](environment-verification.json)

[Candidate final answers](candidate-answers.json)

Two previously completed trajectories (yelp query 3 and agnews query 2, both repetition 1) encountered three Docker API connection failures. Their original traces and receipts were retained outside the scored cohort before grading. Both trials were rerun with the original seeds. Backend connection errors now interrupt an attempt immediately. The other 88 completed trajectories at that checkpoint were retained unchanged.
