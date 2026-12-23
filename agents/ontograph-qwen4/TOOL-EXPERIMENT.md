# Qwen4 MongoDB and cross-database tool experiment

[Completed comparison](results/tools-v1/README.md)

The comparator is the published Qwen4-35B-A3B Q4_K_M **catalog** run at 27.1169108669% dataset-macro Pass@1 (83/270). Its 54 questions, 12 datasets, five repetitions, input hashes, model weights, seed schedule and decoding limits are frozen in [configuration.json](configuration.json). The earlier baseline without the catalog is a different condition. [Historical source and evidence](https://github.com/sev7enITA/DataAgentBench/tree/534311be9242605ccebabfbef0b3d358656e52e0/agents/ontograph-qwen4)

## Treatments

- **Mongo only.** A request containing exactly `collection` and `aggregate` is normalized to the historical `collection` and `pipeline` form. The original validator, database permissions and stage restrictions then apply. The model prompt and action enum stay identical to the control.
- **Reference batch only.** The solver gains one action and its documentation. A previously saved result supplies a set of keys. In one mode it selects matching rows from one destination table. In the other it computes a filtered metric over each named base table in the destination and stores the result for further computation. Both modes support read-only SQLite and DuckDB destinations. An ordinary result at the historical 500-row cap cannot be used as proof of a complete source. A truncated batch result cannot become a new batch source. A lookup can still be incomplete logically if the solver chose the wrong source population. The tool cannot infer that intent.
- **Combined.** Both changes operate in the catalog arm. The full benchmark comparison measures their joint effect. Only the fresh-task experiments vary the two changes separately.

Each candidate trial has at most 12 tool turns and one final-only request. The allowances are 512 output tokens for metadata, 950 for a normal turn, 2,500 for the final-only request, 160 reasoning tokens per request on the serving backend, temperature 0.1 and eight slots of 12,288 context tokens. The same seed formula and no-hints inputs apply to the historical comparison. The new action adds prompt tokens and can execute several database statements in one model turn. Its wall deadline is 15 seconds for SQLite or 25 seconds for DuckDB, and its result is limited to 500 rows and 1 MiB. Equal model allowances do not imply equal observed token use, database operations or elapsed time.

## Run order

Start the documented local Qwen4 backend and prepare the benchmark stores and catalog engine as described in the [reproduction guide](README.md). Run the functional tests against newly generated fixtures first. Then run the fresh-question comparison before the full cohort. The fresh fixtures use an isolated MongoDB 8.2.1 process and local SQL files. The full run compares a new candidate trajectory against each corresponding historical catalog trajectory. There is no selection of a winning seed or subset of questions.

```sh
python test_mongo_alias.py --mongod /path/to/mongod
python test_reference_batch.py
python fresh_qwen.py --mongod /path/to/mongod --engine candidate \
  --key-file v3-inference.key --output fresh-episodes
python run_candidate.py --variant combined --output candidate-episodes
python compare_candidate.py --episodes candidate-episodes --benchmark upstream \
  --artifacts ../../leaderboard_submissions --out candidate-report
```

A completed receipt is the checkpoint unit. Re-running the same command with the same configuration skips completed trials. Interrupted attempts stay in the local archive. Validators run after inference. The public report contains paired outcomes and aggregate tool-use measures. Candidate answers can be explicitly exported with `--export-answers` after screening. The benchmark comparison is author-run and uses the frozen validator revision.
