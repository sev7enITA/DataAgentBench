# Does an explicit calculation plan or a join check improve Qwen4?

The comparator is the Qwen4 catalog runner with MongoDB argument normalization and cross-database references. The earlier 27.12% submission predates both changes. The model is Qwen4-35B-A3B Q4_K_M throughout. The three arms use identical weights, local serving settings, temperature 0.1, turn-based seeds, 160 reasoning tokens per call, 12 tool turns and one reserved final response. The existing per-call caps are 512, 950 and 2,500 tokens for metadata, ordinary actions and the final response. Each new action consumes one of those turns. Actual input length, token use, latency and tool work can differ.

| Arm | Change to the combined runner |
|---|---|
| Combined | Reuses the frozen combined runner as published. |
| Plan | Adds an explicit calculation plan to specify the population, grain, measure and requested output. |
| Join | Adds a diagnostic action over retained results to measure missing keys, duplicate keys and join multiplication before committing to a calculation. |

## Evaluation

Four new questions use independently computed numeric answers. The three arms receive the same questions and two matched seeds, producing 24 episodes. Both new capabilities are tested independently; there is no arm that receives both. The new-question report records correct answers and use of the treatment. A correct answer in a treatment arm can also come from the existing tools.

For the benchmark, the frozen combined trajectory for each question and repetition is reused as the shared control. Each treatment runs on all 54 questions at five matched seeds. The official validators score a single primary answer per trial. Dataset-macro Pass@1 is the unweighted average across the 12 datasets. A paired gain changes a failed control trial to a pass and a loss changes a passing control trial to a failure. The comparison reports both counts, the actual model calls and tokens consumed. The scorer works offline after inference. Answers and earlier trials are unavailable to the solver.

The benchmark study was motivated by public submissions and earlier OnToGraPh trace analysis. Results are author-run estimates of these two interventions with this Qwen4 configuration. The user-facing leaderboard ranks submissions separately.

## Reproduction

Use the model, engine and database setup described in [the previous experiment](TOOL-EXPERIMENT.md). The following commands assume the environment variables identify the corresponding prepared directories. Start the model server with the original eight slots and keep inference jobs sequential.

```sh
python fresh_join_qwen.py --engine "$ENGINE" --output "$RUNS/fresh" --key-file "$KEY"
for arm in plan join; do
    python experiment_join_runner.py --variant "$arm" --engine "$ENGINE" --benchmark "$BENCHMARK" --resources "$RESOURCES" --output "$RUNS/$arm" --key-file "$KEY"
done
python score_plan_join.py --combined "$COMBINED" --plan "$RUNS/plan" --join "$RUNS/join" --benchmark "$BENCHMARK" --out "$REPORT"
```
