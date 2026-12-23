# OnToGraPh on DataAgentBench with Qwen4

This package contains the runner for the published Qwen4-35B-A3B Q4_K_M comparison. The catalog scored 27.12% macro Pass@1 and the matched baseline scored 24.39%. Each arm ran 54 questions across 12 datasets five times. Of 270 pairs, 17 passed only with the catalog, 13 only with the baseline, 66 in both arms and 174 in neither. The macro score gives each dataset equal weight.

The five source files listed under `source_sha256` in [configuration.json](configuration.json) are byte-identical to the files hashed by the original runner. Start with [the prompts](PROMPTS.md) and [the actual request builder](run_v3.py). The runner imports helpers from `run.py` and `run_v2.py`. Their standalone main functions belong to earlier experiments. Run `run_v3.py` for Qwen4.

[Published results and traces](https://openontograph.org/research/dataagentbench/) · [DataAgentBench revision](https://github.com/ucbepic/DataAgentBench/tree/bf0751f801daf90ccf8bcc2b7910313a5e66e4f6) · [OnToGraPh revision](https://github.com/sev7enITA/OntoGraph/tree/5f668c46f4aee0d19cc0cf2c2194097fcdba8aba)

The follow-up [MongoDB and cross-database tool experiment](TOOL-EXPERIMENT.md) uses this run as its frozen comparator.

## Study the results without running the model

Read the [trace findings and correction priorities](analysis/trace-findings-qwen4.md) and the [comparison with leaderboard leaders](analysis/leader-comparison-qwen4.md). The [offline replay output](analysis/replay.json) contains the underlying counts. To reproduce them from this directory, check out the official benchmark at the revision above in `upstream/` and run the following command against the submission files included on this branch. The replay scores the archived final answers and reads tool events without executing model-supplied code or downloading model weights.

```sh
python3 analysis/replay.py --artifacts ../../leaderboard_submissions --benchmark upstream
```

## Set up the recorded environment

Run the commands below from this package directory. The host used Python 3.12.16 and the LM Studio llama.cpp Apple Metal backend `llama.cpp-mac-arm64-apple-metal-advsimd-2.89.0`. Use a machine with sufficient memory for all three model shards (32.90 GB combined) plus the context cache and working data. The runner also needs Docker, PostgreSQL, MongoDB and an isolated Python compute image. PostgreSQL and MongoDB run in dedicated Docker containers created by the setup script.

```sh
umask 077
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install 'huggingface_hub>=0.23'
python verify.py
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/ucbepic/DataAgentBench.git upstream
GIT_LFS_SKIP_SMUDGE=1 git -C upstream checkout --detach bf0751f801daf90ccf8bcc2b7910313a5e66e4f6
git clone https://github.com/sev7enITA/OntoGraph.git candidate
git -C candidate checkout --detach 5f668c46f4aee0d19cc0cf2c2194097fcdba8aba
python fetch_official.py
python verify.py --questions
python prepare_model.py
docker build -t ontograph-dab-python:3.12 - < Dockerfile.compute
python setup_databases.py
```

The data fetcher verifies each required database asset against the upstream manifest and uses mirror revision `c078ee2e4d3f82c03d439b19cc027debbe97ed0b`. The model helper checks all shard sizes and SHA-256 digests. The saved manifest supplies 54 question checksums. The candidate checkout supplies the catalog engine and the release builder in `examples/sql_benchmark`.

The database helper starts `ontograph-dab-pg` (PostgreSQL 18.6, loopback port 15445) and `ontograph-dab-mongo` (MongoDB 8.2.1, loopback port 27045). It creates local read credentials and restores the official stores. Keep the two containers, setup stamps and generated secrets together when resuming. Use a fresh package directory and dedicated Docker environment for an independent replication. The compute image recipe rebuilds a Python 3.12 sandbox using pandas and PyArrow at the versions observed in the host environment. The original compute image digest and its exact environment could not be verified.

## Run and score

In terminal one, activate the environment and launch the model server from the package directory. Set `LLAMA_SERVER` to the path of a compatible binary when it is outside your PATH.

```sh
. .venv/bin/activate
sh start-model.sh
```

The launcher reproduces the recorded flags and creates a fresh loopback API key locally. It uses eight parallel slots with 12,288 context tokens per slot, reasoning effort low and a reasoning budget of 160 tokens per call. Wait for the model server to report ready. In terminal two, from the same directory, run the four-question wiring pilot.

```sh
. .venv/bin/activate
python run_v3.py --pilot
python audit_v3.py --pilot
python score.py --v3 --pilot
```

The full comparison writes results separately under `run-v3/`. Reinvoking the runner after an interruption resumes completed receipts. Run only one runner process against each output directory.

```sh
python run_v3.py
cmp configuration.json run-v3/configuration.json
python audit_v3.py
python score.py --v3
```

Inference reads the question, official dataset description and permitted stores. The model issues one metadata request in both arms. In the catalog arm this returns up to four entries from a versioned projection of that same description. Each arm uses the same seed schedule, temperature 0.1 and twelve tool turns, with a reserved answer turn at the limit. The `score.py` command loads the pinned validators after inference. Read `run-v3/comparison.json` for macro Pass@1 and paired gains/losses, `run-v3/lookup-audit.json` for delivery counts, and the per-arm trace indexes for checksums and trial verdicts. Model output can vary with hardware, backend and inference scheduling.

## Verification of the publication

The publication check replayed the audit and the official validators over all 540 archived episodes in a separate directory. Both answer files, both trace indexes, the lookup audit, the comparison and the recorded configuration matched the original JSON values. The check also compared the system message, rendered initial user message, turn instruction form and allowed action schema against all 5,469 archived requests (2,753 catalog and 2,716 baseline). Fresh inference was outside this verification.
