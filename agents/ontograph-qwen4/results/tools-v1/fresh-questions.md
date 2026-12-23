# Qwen4 on four new questions

Two new questions tested each change. Each question used the same two seeds in the control and candidate arms. The four physical datasets and independent numeric oracles are defined in the [fixture runner](../../fresh_qwen.py). All 16 completed trajectories passed.

| Change tested in isolation | Control correct | Candidate correct | Candidate trials using the changed behavior successfully |
|---|---:|---:|---:|
| MongoDB argument normalization | 4/4 | 4/4 | 4/4 |
| Cross-database reference batches | 4/4 | 4/4 | 2/4 |

The controls solved all four new questions at both seeds. Each change worked when Qwen4 used it. Neither improved answer accuracy on this small set. The other two correct cross-database candidate trials reached the answer before the turn limit using existing tools.

One MongoDB control trajectory lost its disposable database connection. The runner preserved the incomplete attempt, reconstructed the fixtures with the same configuration hash and reran only that trajectory with its original seed. The 15 completed trajectories were retained.

[Episode counts, tool use and costs](fresh-questions.json) · [Frozen fixture and model configuration](fresh-configuration.json) · [Full experiment protocol](../../TOOL-EXPERIMENT.md)
