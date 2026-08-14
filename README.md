# Small-Model Tool Routing on BFCL V4

A compact, reproducible CPU experiment for **schema-conditioned tool selection and abstention** on a pinned subset of the Berkeley Function Calling Leaderboard (BFCL) V4.

Given a user query and the tool schemas offered for that request, the system scores each tool together with an explicit `NO_TOOL` choice. It compares a lexical reference, a from-scratch conditional-logit router fitted by supervised maximum likelihood, and a validation-guarded DPO-style hard-negative update.

“Small model” means one randomly initialized vector of 4,096 learned weights. This is not a pretrained language model, and the project does not fine-tune a checkpoint, generate arguments, execute functions, or produce a final natural-language answer.

[Read the results](REPORT.md) · [Inspect the derivation](MATH.md)

## Reference result

The primary endpoint is exact tool-name/`NO_TOOL` accuracy on 192 development-test requests:

| Metric | Lexical reference | Supervised MLE | Guarded preference |
| --- | ---: | ---: | ---: |
| Exact routing accuracy | **82.3%** | 79.2% | 78.6% |
| Positive-tool accuracy | **84.4%** | 82.3% | 81.6% |
| No-tool accuracy | **76.5%** | 70.6% | 70.6% |
| Native multi-candidate accuracy | **83.7%** | 67.3% | 65.3% |

The supervised model changed exact accuracy by −3.1 percentage points relative to the lexical reference. Guarded preference refinement changed it by another −0.5 points. Both descriptive paired group-bootstrap intervals include zero. Preference loss still fell from 0.666 to 0.368, illustrating the main lesson: improving the training objective did not establish better routing.

This is an intentional no-promotion result. The checked report does not hide that the simpler reference remained stronger on the inspected development split.

## What the experiment does

```text
query + request-specific tool schemas
                 │
                 ▼
signed-hashed query/schema feature vectors
                 │
                 ▼
score each schema and the NO_TOOL sentinel
                 │
                 ▼
choose the highest-scoring decision
```

The experiment demonstrates:

- request-specific candidate menus rather than a fixed intent-classifier head;
- an explicit abstention decision inside the same conditional choice set;
- deterministic 4,096-dimensional lexical feature hashing without embeddings;
- supervised menu-level conditional maximum likelihood;
- benchmark-derived hard-negative preference refinement with a validation rollback guard;
- group-aware train, validation, preference, and development-test isolation;
- exact routing, ranking, calibration, risk–coverage, failure, ablation, and paired-bootstrap diagnostics.

The internal key `sft` is retained as shorthand for the supervised stage. It does not mean that a pretrained language model is fine-tuned.

## Data and split

The experiment separately acquires five files from the official [Gorilla/BFCL repository](https://github.com/ShishirPatil/gorilla) at immutable commit [`6ea57973c7a6097fd7c5915698c54c17c5b1b6c8`](https://github.com/ShishirPatil/gorilla/tree/6ea57973c7a6097fd7c5915698c54c17c5b1b6c8). The downloader accepts only the pinned HTTPS source, bounds every read, and verifies exact byte length and SHA-256 before installation.

| BFCL category | Role | Requests |
| --- | --- | ---: |
| `simple_python` | one relevant Python schema | 400 |
| `multiple` | one target among 2–4 native schemas | 200 |
| `irrelevance` | none of the offered schemas applies | 240 |
| **Total** |  | **840** |

Normalized-query and label-bearing-family components form 635 groups before a deterministic 65%/15%/20% split:

| Split | Requests | Groups | Purpose |
| --- | ---: | ---: | --- |
| Train | 533 | 409 | divided again into supervised and preference groups |
| Validation | 115 | 93 | calibration and preference interpolation |
| Development test | 192 | 133 | excluded from fitting and model selection in code |

Task IDs, normalized queries, and constructed label-bearing groups cannot cross partitions. Non-target candidate tools may recur, so this is not an unseen-tool evaluation. Because the development-test results have been inspected, they are descriptive development evidence rather than a pristine or preregistered confirmatory test.

## Reproduce

Python 3.10 or newer is required. No GPU, API key, or model checkpoint is needed.

```bash
# Run from the repository root.
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python run_demo.py --self-test
python run_demo.py --accept-license --bootstrap-reps 3000
```

`--accept-license` records that the user has reviewed and accepted the upstream Gorilla/BFCL Apache-2.0 terms before the pinned files are downloaded. Later runs can omit it:

```bash
python run_demo.py --bootstrap-reps 3000
```

Add `--open` to open the local HTML report after the run.

## Local outputs

The ignored `artifacts/` directory receives:

- `experiment.json` — configuration, provenance, aggregate metrics, and source/dependency fingerprints;
- `REPORT.md` and `report.html` — two renderings of the same aggregate result;
- `models.npz` — fitted lexical, supervised, and guarded-policy state;
- `predictions.csv` — row-level routing diagnostics;
- `split_manifest.jsonl` and `preferences.jsonl` — split and hard-negative audit records.

These files are intentionally local because some are row-level or contain learned model state. The checked [REPORT.md](REPORT.md) is the reviewed aggregate reference run.

## Repository structure

```text
small-model-tool-use-lab/
├── run_demo.py                   # one user-facing command and offline self-test
├── download_data.py              # pinned, checksum-verified BFCL acquisition
├── tooluse_lab/
│   ├── bfcl.py                   # strict parsing, grouping, and split contract
│   ├── schema_policy.py          # feature map, lexical policy, MLE, and DPO-style update
│   ├── routing_evaluation.py     # predictions, metrics, and paired uncertainty
│   ├── experiment.py             # end-to-end orchestration and local artifacts
│   └── report.py                 # local Markdown and HTML renderers
├── MATH.md                       # equations and a concrete feature-map example
├── REPORT.md                     # reviewed aggregate evidence
└── requirements.txt              # exact NumPy runtime
```

## Scope and limitations

- A relevant decision means selecting the BFCL reference tool name or correctly choosing `NO_TOOL`; argument correctness is not evaluated.
- The signed-hashing feature map has no semantic embedding. Unseen wording can collide with known features or supply weak signal, so paraphrases, multilingual prompts, and implicit intent are important limitations.
- Hard-negative preference pairs come from benchmark labels and the frozen supervised model, not human preference annotations.
- All records come from one public benchmark family. Split checks reduce direct leakage under the documented grouping rule but cannot prove semantic independence.
- Bootstrap intervals describe group-resampling variation conditional on this dataset, fitted run, representation, and seed. They do not measure deployment shift or causal value.
- The study does not establish official BFCL performance, tool-call syntax, argument generation, API execution, production safety, or online business impact.

## License and attribution

Original code and documentation in this repository are licensed under the [MIT License](LICENSE).

The separately downloaded BFCL data come from the Gorilla project at the pinned commit above and retain the upstream [Apache License 2.0](https://github.com/ShishirPatil/gorilla/blob/6ea57973c7a6097fd7c5915698c54c17c5b1b6c8/LICENSE). Raw BFCL rows are not included in this repository and are not relicensed under MIT. Python dependencies retain their own upstream licenses.

Benchmark citation:

> Patil, Shishir G., et al. “The Berkeley Function Calling Leaderboard (BFCL): From Tool Use to Agentic Evaluation of Large Language Models.” *Advances in Neural Information Processing Systems*, 2024.
