# Small-Model Tool Routing on BFCL V4

A reproducible CPU experiment for **schema-conditioned tool selection and abstention** on a pinned subset of the Berkeley Function Calling Leaderboard (BFCL) V4.

The system receives a user query and the tool schemas available for that request. It ranks the observed tools together with an explicit `NO_TOOL` choice using a compact conditional-logit policy. The experiment compares lexical overlap, supervised conditional maximum-likelihood fitting, and DPO-style hard-negative refinement under one group-aware evaluation contract.

Here, “small model” means a 4,096-weight linear router trained from random initialization. It is not a pretrained language model, and no language-model checkpoint is loaded, fine-tuned, or post-trained.

> **Reference verdict:** the learned routers did not beat the validation-tuned lexical reference on the code-isolated development-test partition. Because its results have since been inspected, this is descriptive development evidence, not a pristine or preregistered confirmatory test. This is an intentional no-promotion result: optimizing supervised and preference objectives was not sufficient evidence to replace the simpler policy.

[Read the aggregate report](REPORT.md) · [Open the self-contained HTML report](docs/index.html) · [Inspect the mathematics](MATH.md) · [Audit the data](DATA.md) · [Review claim boundaries](LIMITATIONS.md)

![BFCL-derived schema-routing architecture](assets/architecture.svg)

## Reference result

The primary endpoint is exact tool-name/`NO_TOOL` accuracy on the 192-request development-test partition:

| Metric | Lexical reference | Supervised MLE | Guarded preference |
| --- | --: | --: | --: |
| Exact decision accuracy | **82.3%** | 79.2% | 78.6% |
| Positive tool accuracy | **84.4%** | 82.3% | 81.6% |
| No-tool accuracy | **76.5%** | 70.6% | 70.6% |
| Native multi-candidate accuracy | **83.7%** | 67.3% | 65.3% |

Supervised MLE changed exact accuracy by −3.1 percentage points relative to lexical; guarded preference refinement changed it by a further −0.5 points. Both descriptive paired group-bootstrap intervals include zero. The preference loss nevertheless fell from 0.666 to 0.368, demonstrating the central result: objective improvement did not translate into routing lift.

The category breakdown is informative. Supervised MLE improved `simple_python` accuracy but lost substantially on genuine multi-tool menus and abstention cases. It also reduced missed calls while creating more wrong-tool decisions. The aggregate failure audit and uncertainty intervals are in [REPORT.md](REPORT.md).

## Why this project exists

Tool use is not only an argument-generation problem. A system first has to answer two routing questions reliably:

1. does any available schema apply to this request?
2. if several schemas are available, which tool should be selected?

A fixed-label intent classifier is an awkward fit because real callers supply different tool menus. This project instead uses one shared query–schema scorer. Tool names, descriptions, and parameter definitions are model inputs, so the choice set can change without replacing the classifier head.

The engineering objective is equally important: added model complexity has to earn promotion against a strong, inexpensive baseline. The reference run does not hide the negative result. It shows where the learned representation changed the error mix without improving the primary endpoint.

## What the repository demonstrates

- **Real public benchmark inputs.** The experiment uses 840 published BFCL V4 records rather than templates generated inside the project.
- **Reproducible provenance.** Five upstream files are pinned to one Gorilla commit and verified by exact byte length, record count, and SHA-256.
- **Dynamic candidate menus.** The 200 BFCL `multiple` cases retain their genuine two-to-four-tool menus; no synthetic distractors are added.
- **Explicit abstention.** One `NO_TOOL` sentinel competes in the same conditional choice set instead of relying on an undocumented fallback.
- **Transparent objective study.** A from-scratch, randomly initialized, 4,096-weight signed-hashing policy makes the supervised MLE and Bradley–Terry/DPO-style objectives directly inspectable. It is a linear conditional-logit router, not a fine-tuned language model.
- **Leakage-aware splits.** Task IDs, normalized queries, and constructed label-bearing groups cannot cross train, validation, preference, or development-test boundaries. Non-target candidate tools can recur, so this is not an unseen-tool evaluation; 69 candidate tool names recur between outer train and development test, with each recurrence involving a positive-menu non-target in at least one partition.
- **Promotion discipline.** Validation selects a conservative supervised-MLE → preference-update interpolation from a declared grid, including an exact rollback to the supervised model.
- **Statistical diagnostics.** The report includes Wilson intervals, paired group bootstrap intervals, McNemar diagnostics, ranking metrics, calibration, risk–coverage, aggregate failures, and post-hoc feature ablations.
- **Public-release hygiene.** Raw BFCL rows, row-level outputs, and serialized model state remain local; GitHub Pages receives only the aggregate HTML report.

## Task boundary

This is a routing study, not an official BFCL submission.

```text
user query + observed tool schemas
        ↓
query–schema feature map
        ↓
score each observed tool + NO_TOOL
        ↓
argmax routing decision
```

The project does **not** generate argument values, emit full JSON calls, execute functions, consume tool observations, or generate a grounded final answer. Those capabilities require separate models and evaluation.

## Data contract

The corpus is acquired from the official Gorilla repository at commit `6ea57973c7a6097fd7c5915698c54c17c5b1b6c8`:

| BFCL category   | Role                                   | Requests |
| --------------- | -------------------------------------- | -------: |
| `simple_python` | one relevant Python schema             |      400 |
| `multiple`      | one target among 2–4 observed schemas  |      200 |
| `irrelevance`   | offered schema(s) should not be called |      240 |
| **Total**       |                                        |  **840** |

Connected normalized-query and label-bearing-family components form 635 groups before a deterministic 65%/15%/20% outer split. The label-bearing family is the target family for positive cases and the offered family or families for irrelevance cases; non-target candidates are not grouping keys.

| Split | Requests | Groups | Purpose |
| --- | --: | --: | --- |
| Train | 533 | 409 | partitioned again into supervised-MLE and preference groups |
| Validation | 115 | 93 | calibration and preference interpolation only |
| Development test | 192 | 133 | held out from fitting and model selection in code |

The 533 outer-training requests become 438 supervised-MLE records and 95 preference records, separated by the same constructed groups. The development-test results have been inspected during development, so they are descriptive development evidence—not a preregistered confirmatory study. See [DATA.md](DATA.md) for checksums, transformation details, and citation.

## Model stages

### 1. Lexical reference

The reference score combines query/tool-name overlap and query/full-schema overlap. Its scoring weights are fixed; only the `NO_TOOL` bias and temperature are fitted on validation negative log-likelihood. Calling it “validation-tuned” avoids giving the baseline an unfairly passive description.

### 2. Supervised conditional MLE

The learned policy uses signed-hashed query/schema tokens, bigrams, overlap terms, bounded lexical cross-features, and schema-structure scalars. One shared weight vector scores every choice in the request-specific menu. Supervised fitting minimizes regularized menu-level negative log-likelihood. The weights are randomly initialized and fitted from these benchmark records; there is no pretrained checkpoint. The internal stage key `sft` is retained as historical shorthand, not as a claim of model fine-tuning or language-model post-training.

### 3. DPO-style hard-negative refinement

For each preference record, the labeled decision is paired with the frozen supervised policy's highest-scoring observed rejection. These are deterministic benchmark-derived hard negatives, **not human preference annotations**.

The raw preference update is blended with the supervised-MLE weights over `[0.00, 0.25, 0.50, 0.75, 1.00]`. Validation exact routing accuracy is primary; validation NLL and then the smaller update break ties. Alpha zero is a complete rollback.

## What the negative result teaches

The generated report keeps four distinctions visible:

- lower training or preference loss does not imply better final routing;
- better calibration does not necessarily imply better exact decisions;
- reducing missed calls can coincide with more wrong-tool and unnecessary-call errors;
- a post-hoc ablation can generate a hypothesis, but it cannot be promoted after its development-test result has been inspected.

In the reference run, removing parameter and description channels after training improved the post-hoc ablation score. That is useful evidence of possible lexical noise, but it is not a valid basis for selecting a new policy. A fresh development cycle would need to test regularized schema channels, semantic representations, and cost-sensitive abstention before using a new development-test partition.

## Reproduce the experiment

Python 3.10+ is required. No GPU, API key, or model-weight download is needed.

```bash
# Run after cloning or downloading the repository.
cd small-model-tool-use-lab

python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt

python download_data.py --accept-license
python run_demo.py --bootstrap-reps 3000
```

`requirements-lock.txt` is the exact reference runtime and is used by the wrapper; `requirements.txt` is a convenience include for that lock, while `pyproject.toml` declares the supported NumPy compatibility range. On macOS/Linux, the wrapper creates the environment, installs the lock, runs the reference experiment, and opens its local HTML report:

```bash
./run_demo.sh
```

Downloading requires explicit acceptance of the upstream Apache-2.0 terms. The acquisition path uses pinned HTTPS URLs, bounded reads, temporary files, and exact integrity checks. Re-running it verifies local files and fails closed on mismatch.

## Outputs

Reviewed aggregate outputs are suitable for GitHub:

- `RESULTS.json` — canonical aggregate result, including configuration, data, executable-source, and dependency-lock fingerprints;
- `REPORT.md` — GitHub-native interviewer report;
- `docs/index.html` — self-contained GitHub Pages report;
- `assets/architecture.svg` — text-only system diagram.

The following audit artifacts are generated locally under `artifacts/` and are intentionally ignored:

- `experiment.json` — full configuration, provenance, aggregate metrics, and hashes;
- `split_manifest.jsonl` — IDs and split shapes without query text;
- `preferences.jsonl` — chosen/rejected metadata without query text;
- `predictions.csv` — local-only row-level routing diagnostics. It omits raw queries, but request identifiers and per-request outputs still make it unsuitable for the public repository;
- `models.npz` — compact fitted policies;
- `report.html` — local copy of the aggregate report.

Running the experiment regenerates `RESULTS.json`, `REPORT.md`, and `docs/index.html` from the same result object used for local artifacts. The configuration and parsed-dataset fingerprints are distinct from the executable-source and runtime-lock fingerprints; together they make stale checked-in reports detectable.

## Tests and release checks

The unit suite uses temporary BFCL-compatible fixtures, so CI does not download or redistribute the benchmark:

```bash
python -m pip install -r requirements-dev-lock.txt
python -m ruff check .
python -m pytest
python -m unittest discover -s tests -v
python public_release.py --check
# After staging the intended commit:
python public_release.py --check --staged --history
python public_release.py --source-digest --staged --history
```

Tests cover pinned-data verification, strict parsing, constructed-group isolation, conditional-logit gradients, supervised-loss reduction, hard-negative construction, DPO-style margin changes, validation rollback, metrics, paired inference, report privacy, artifact integrity/round trips, checked-report freshness, and the fail-closed working-tree, Git-index, and reachable-history checks. The staged check audits the exact blobs that the next commit would contain, even if a staged file differs from its working-tree copy.

## Repository map

```text
small-model-tool-use-lab/
├── download_data.py              # pinned and verified BFCL acquisition
├── run_demo.py                   # full experiment and reports
├── public_release.py             # source/history audit + candidate digest
├── RESULTS.json                  # canonical aggregate result + provenance
├── tooluse_lab/
│   ├── bfcl.py                    # strict parser, grouping, split contract
│   ├── schema_policy.py           # lexical, supervised MLE, preference, calibration
│   ├── routing_evaluation.py      # metrics and paired uncertainty
│   ├── experiment.py              # orchestration and local artifacts
│   └── report.py                  # aggregate Markdown/HTML renderer
├── tests/                       # offline fixtures and regression tests
├── REPORT.md                    # generated aggregate evidence
├── DATA.md                      # provenance, checksums, license, citation
├── MATH.md                      # objective and inference derivations
└── LIMITATIONS.md               # external-validity and claim boundaries
```

## Interpretation and limitations

The strongest supported conclusion is relative performance on this pinned, BFCL-derived development split. It is not evidence of official BFCL accuracy, argument correctness, executable tool use, customer-traffic performance, production security, or general language-model improvement.

The upstream benchmark is Apache-2.0; original project code and documentation are MIT-licensed by Jihuan Aaron Zhang. Raw benchmark data are acquired separately and retain upstream terms. See [NOTICE.md](NOTICE.md), [THIRD_PARTY.md](THIRD_PARTY.md), and [LIMITATIONS.md](LIMITATIONS.md).
