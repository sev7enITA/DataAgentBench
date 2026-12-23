# What separates OnToGraPh Qwen4 from the DAB top ten?

On 23 December 2026, the official table listed the Qwen4-35B-A3B catalog arm at **27.12%** macro Pass@1, 70th of 75 overall and 41st of 46 among general-purpose entries. The baseline scored 24.39%. DAB gives equal weight to its 12 datasets. Each submission compared here covers five trials on each of 54 questions. [Pinned leaderboard data, updated 22 December](https://github.com/ucbepic/DataAgentBench/blob/01567f48bfcefa108e0596b3de50bccfc6ad6d26/docs/data/leaderboards.json) · [OnToGraPh submission and maintainer audit](https://github.com/ucbepic/DataAgentBench/pull/183)

| Target or comparison | Macro Pass@1 | Gap from catalog |
|---|---:|---:|
| Overall 10th, AiWork.DataAgent with Claude Opus 5.5 | 91.76% | 64.64 pp |
| General-purpose 10th, Alibaba QwenPaw-Data with Qwen3.8-Max | 82.01% | 54.89 pp |
| Same named backbone, Changan DDM-DAB with Qwen4-35B-A3B, 47th overall | 72.41% | 45.29 pp |

Neither cutoff was tied within its respective view. A tuned entry also scored 82.01% and is excluded from the general-purpose view. All ten overall leaders used official hints and DAB-specific tuning. The default website view hides highly tuned submissions. Ranks count submissions, so a team or model can appear several times. To enter a top ten unambiguously a new score would have to exceed its cutoff at ranking time. [Pinned all-entry table and hint flags](https://github.com/ucbepic/DataAgentBench/blob/01567f48bfcefa108e0596b3de50bccfc6ad6d26/README.md#-leaderboard) · [Website filter](https://github.com/ucbepic/DataAgentBench/blob/01567f48bfcefa108e0596b3de50bccfc6ad6d26/docs/app.js)

The current [submission policy](https://github.com/ucbepic/DataAgentBench/blob/01567f48bfcefa108e0596b3de50bccfc6ad6d26/README.md) closes the leaderboard to new benchmark-tuned submissions. Treat the overall top ten as historical comparisons. Target the general-purpose view first, develop the harness on independent tasks and disclose the diagnosis when submitting.

## What the public artifacts show

| Submission | Published evidence | Experiment it motivates |
|---|---|---|
| DataGallery, 1st overall | Its Qwen3.8-Max system scored 99.17% with a frozen evidence bundle containing 54 question-specific notes. The same team's earlier general-purpose entry with that model scored 79.32%. The maintainers document how earlier grading influenced some notes. [Tuned submission](https://github.com/ucbepic/DataAgentBench/pull/122) · [Earlier submission](https://github.com/ucbepic/DataAgentBench/pull/120) | Test a catalog generated from sanctioned schemas and in-trial observations on previously unseen questions. The 19.85-point difference spans two submitted configurations and does not isolate a generic catalog effect. |
| AiWork, 10th overall and 1st in the general-purpose view | The tuned Claude entry uses a frozen analytics skill with grouping, ranking and entity-linking helpers. The general-purpose GPT-6.3 Astra entry uses a source reviewer and a submission reviewer. Its official 91.01% falls to 82.74% if all 27 passes flagged for validator leniency are excluded. [Tuned entry](https://github.com/ucbepic/DataAgentBench/pull/155) · [General-purpose entry](https://github.com/ucbepic/DataAgentBench/pull/178) | Test one evidence check before submission. Record whether the single primary answer is supported, the number of corrections and regressions, and the extra model calls. |
| Changan, same named Qwen4 model | Four tools, a generic prompt, official hints, thinking enabled and cross-store Python computation yielded 72.41%. The upstream audit reports 69.11% after excluding all 12 lenient passes. OnToGraPh used local Q4_K_M weights, 160 reasoning tokens per call, 12 action turns, the initial metadata exchange and up to three recent action/observation pairs and no official hints. Exact serving equivalence has not been established. [Changan submission and audit](https://github.com/ucbepic/DataAgentBench/pull/175) · [OnToGraPh submission](https://github.com/ucbepic/DataAgentBench/pull/183) | Use this pair to investigate data access and compute budgets while holding the local weights fixed. Test official hints as a separate variable. |

## Five datasets account for 27.60 points of the 45.29-point Changan gap

The last column is the difference in dataset pass rates divided by 12. It measures each dataset's contribution to the observed macro gap. It is not a forecast of the gain from a fix. Rates use OnToGraPh's trial verdicts and the per-dataset rates published by Changan. [OnToGraPh artifacts](https://github.com/ucbepic/DataAgentBench/pull/183) · [Changan dataset results](https://github.com/ucbepic/DataAgentBench/pull/175)

| Dataset | OnToGraPh catalog | Changan | Macro gap contribution |
|---|---:|---:|---:|
| stockmarket | 20.00% | 96.00% | 6.33 pp |
| yelp | 11.43% | 80.00% | 5.71 pp |
| PANCANCER_ATLAS | 0.00% | 66.67% | 5.56 pp |
| DEPS_DEV_V1 | 0.00% | 60.00% | 5.00 pp |
| bookreview | 33.33% | 93.33% | 5.00 pp |

### A matched question from the released traces

On **stockmarket question 5**, the agent must rank five companies by how frequently their intraday range exceeded a threshold. All five OnToGraPh catalog attempts failed. All five Changan final answers passed when rechecked offline with the official question validator. The trial labels below identify records within each submission. They do not establish matched random seeds between teams.

- **OnToGraPh, run 0.** The agent identified 86 eligible symbols in SQLite. Its compute action built an 8,390-character SQL string for a multi-table count. Three later action messages failed JSON decoding. The agent reached its turn limit without a verified ranking.
- **Changan, run 0.** The agent inspected the listing metadata and price tables, then ran Python over SQLite and DuckDB to count qualifying days per eligible symbol. It checked the ranking and submitted the five names in five iterations spanning seven tool calls. Inspection of the code shows a strict comparison on the initial count and an inclusive one on a subsequent check. The validator checks company names, so this pass alone cannot establish that every threshold calculation is correct.

For this failure mode, the first experiment should let the agent pass a computed list of symbols or a stored query to a read-only batch operation by reference. Measure how often execution returns a complete table, how many actions fail decoding and whether the agent can finish with the same action and token limits. The trace pair motivates the test. Independent differences in hints, serving and reasoning budget prevent a causal attribution. [Changan trace archive, stockmarket/query5](https://github.com/tangxinvc/DataAgentBench/releases/download/traces-submit-changan-ddm-dab-v30-pure-qwen4-35b-a3b/Changan_DDM-DAB_v3_0_pure_qwen4-35b-a3b_traces.tar.gz) · [OnToGraPh traces](https://github.com/ucbepic/DataAgentBench/pull/183/files)

## Controlled comparison

1. Freeze the original model and quantization, sampling settings, seeds, benchmark revision and validators. Keep the two existing arms as controls. Start with a synthetic multi-store task that changes table names, data and thresholds, and score it without exposing its expected result to the solver.
2. Introduce a single change per paired run. First test cross-store batch execution, then retained evidence across turns, then a larger reasoning budget. For promising settings, cross the catalog on/off condition with official hints on/off. This reveals whether a gain attributed to the catalog depends on also supplying the official descriptions with hints.
3. Use competitor traces only in offline analysis. Keep other submissions' answers, execution histories, validators, and all prior runs outside the solver's environment. Publish any benchmark-informed development, including questions inspected. Disclose hints and tuning separately. Upstream explicitly permits official hints and in-trial profiling of sanctioned data. [Submission rubric](https://github.com/ucbepic/DataAgentBench/blob/01567f48bfcefa108e0596b3de50bccfc6ad6d26/SUBMISSION_RUBRIC.md)
4. Evaluate the selected configuration on all 54 questions with five fresh trials each. Report macro Pass@1, within-dataset paired gains and losses against the original configuration, median latency, tokens and tool calls per trial. Audit whether passing submissions give one evidence-supported primary answer. Confirm transfer on unseen questions and report that result separately from DAB.
