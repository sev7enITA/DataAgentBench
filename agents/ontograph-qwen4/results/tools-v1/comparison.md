# Paired comparison with the historical Qwen4 catalog arm

Historical macro Pass@1 **27.12%**. Candidate **25.52%**. Difference **-1.60 percentage points**.

Of 270 matched trials, the candidate gained 19 and lost 23. It passed 79/270, compared with 83/270.

| Dataset | Historical | Candidate | Gains | Losses | Macro contribution (pp) |
|---|---:|---:|---:|---:|---:|
| DEPS_DEV_V1 | 0.00% | 0.00% | 0 | 0 | +0.00 |
| GITHUB_REPOS | 30.00% | 20.00% | 1 | 3 | -0.83 |
| PANCANCER_ATLAS | 0.00% | 0.00% | 0 | 0 | +0.00 |
| PATENTS | 0.00% | 0.00% | 0 | 0 | +0.00 |
| agnews | 5.00% | 0.00% | 0 | 1 | -0.42 |
| bookreview | 33.33% | 46.67% | 4 | 2 | +1.11 |
| crmarenapro | 52.31% | 50.77% | 7 | 8 | -0.13 |
| googlelocal | 40.00% | 40.00% | 2 | 2 | +0.00 |
| music_brainz_20k | 46.67% | 33.33% | 0 | 2 | -1.11 |
| stockindex | 86.67% | 80.00% | 2 | 3 | -0.56 |
| stockmarket | 20.00% | 24.00% | 1 | 0 | +0.33 |
| yelp | 11.43% | 11.43% | 2 | 2 | +0.00 |

| Completed-attempt resource | Historical total | Candidate total | Historical median | Candidate median |
|---|---:|---:|---:|---:|
| model calls | 2753 | 2772 | 12.0 | 12.0 |
| tool turns | 2483 | 2502 | 11.0 | 11.0 |
| prompt tokens | 6226596 | 7132867 | 24175.0 | 27898.0 |
| completion tokens | 589091 | 573769 | 2331.0 | 2247.5 |

| Arm and tool | Trials with calls | Calls | Completed | Error | Missing result | Trials with completions | Data queries | Catalog queries |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| historical / reference_batch | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| historical / mongo_aggregate_alias | 40 | 61 | 0 | 61 | 0 | 0 | – | – |
| candidate / reference_batch | 20 | 22 | 13 | 9 | 0 | 12 | 13 | 26 |
| candidate / mongo_aggregate_alias | 37 | 116 | 94 | 22 | 0 | 35 | – | – |

A completed tool call returned a result key and a nonnegative retained-row count with no error. Empty result sets count as completed. Mongo counts cover the exact collection/aggregate wrapper. Internal data and catalog query counts come from completed batch receipts. Tool completion and answer correctness are measured separately.

Both arms used the same recorded request budgets, model alias, temperature and seed schedule. Weight hashes and server-side reasoning limits are compared as declared in the manifests. Usage includes prompt tokens reported as cached by the server. The candidate had 1 incomplete attempts outside the usage totals.

This is a local score using the pinned official validators.
