# Experiment report: schema-conditioned tool routing on BFCL V4

> **Scope:** This is a BFCL-derived routing study. It predicts a tool name or `NO_TOOL`; it does not generate arguments, execute tools, or report an official BFCL leaderboard score.

![Experiment architecture](assets/architecture.svg)

## Executive result

The experiment compares a lexical-overlap reference with validation-tuned abstention/calibration, a from-scratch linear conditional-logit router, and a validation-guarded DPO-style update on the same 192-request development-test partition. The primary endpoint is exact tool-name/`NO_TOOL` accuracy. The router's 4,096 weights start from random initialization. No pretrained language-model checkpoint is loaded, fine-tuned, or post-trained; the internal `sft` key is historical shorthand for the supervised-MLE stage.

**No-promotion result: the validation-tuned lexical reference leads the best learned policy by 3.1 pp on the development-test partition. This run does not support replacing the simpler router.**

| Development-test metric | Lexical reference | Supervised MLE | Guarded preference |
| --- | --: | --: | --: |
| Exact decision accuracy | 82.3% | 79.2% | 78.6% |
| Positive tool accuracy | 84.4% | 82.3% | 81.6% |
| No-tool accuracy | 76.5% | 70.6% | 70.6% |
| Native multi-candidate accuracy | 83.7% | 67.3% | 65.3% |
| Positive MRR | 0.921 | 0.902 | 0.900 |
| Positive recall@2 | 99.3% | 95.7% | 95.7% |
| Negative log-likelihood ↓ | 0.376 | 0.480 | 0.478 |
| Brier score ↓ | 0.234 | 0.286 | 0.286 |
| ECE ↓ | 7.3% | 4.4% | 4.9% |

Descriptive item-level exact-accuracy 95% Wilson intervals: lexical [76.3%, 87.0%]; supervised MLE [72.9%, 84.3%]; guarded preference [72.3%, 83.9%]. They do not adjust for within-group dependence; the paired group bootstrap is primary for stage comparisons.

- Supervised MLE minus Lexical: -3.1 pp with a 95% group-bootstrap interval [-11.0 pp, +4.8 pp]. The interval includes zero, so the run does not establish a reliable lift.
- Guarded preference minus Supervised MLE: -0.5 pp with a 95% group-bootstrap interval [-1.7 pp, +0.0 pp]. The interval includes zero, so the run does not establish a reliable lift.
- Validation selected alpha = 0.25; the reported guarded stage uses a conservative interpolation between supervised-MLE weights and the raw preference update.
- The preference loss fell from 0.666 to 0.368, while guarded preference changed development-test exact accuracy by -0.5 pp versus supervised MLE. Optimizing the pairwise objective did not guarantee routing lift.

These statements are deliberately benchmark-specific. Statistical uncertainty does not convert a public development benchmark into production validation.

## Why this is an engineering result

The central design question is not whether a large model can memorize a fixed list of tool labels. It is whether one compact scorer can evaluate the **query together with the schemas supplied at inference time**, including an explicit abstention choice. The resulting system has four inspectable stages:

1. verify five files from a pinned Gorilla commit by byte length and SHA-256;
2. preserve BFCL's genuine one-tool and two-to-four-tool menus and append `NO_TOOL`;
3. fit one shared, randomly initialized 4,096-weight conditional-choice policy, then refine against frozen-policy hard negatives with a validation-only guard;
4. evaluate on requests isolated from fitting and calibration under the constructed grouping rule, using ranking, calibration, failure, ablation, and paired-uncertainty diagnostics.

## Data and split contract

- Source: BFCL V4 at Gorilla commit `6ea57973c7a6097fd7c5915698c54c17c5b1b6c8`.
- Parsed corpus: **840 requests** across **635 constructed query/label-family groups**.
- Corpus fingerprint: `9de5617fe7b139a132e9bfafdf56b48dcf74a4a13359cb5d1db20ae512d865d6`.
- Outer train: 533 requests / 409 groups.
- Validation: 115 requests / 93 groups.
- Development test: 192 requests / 133 groups.
- Split integrity: **PASS** — no task ID, normalized query, constructed group, or label-bearing split-family key crosses partitions.
- Non-target candidate schemas may recur across partitions; this is **not an unseen-tool evaluation**.

### Category counts

| Split            | Simple Python | Multiple | Irrelevance | Total |
| ---------------- | ------------: | -------: | ----------: | ----: |
| Train            |           252 |      126 |         155 |   533 |
| Validation       |            56 |       25 |          34 |   115 |
| Development test |            92 |       49 |          51 |   192 |

### Candidate-schema recurrence audit

The following intersections count candidate tool names shared by each pair of partitions. Nonzero values are allowed because a name can occur as a non-target candidate in a positive menu and therefore not be a split key in that partition.

| Partition pair     | Shared candidate tool names | Split-family overlap |
| ------------------ | --------------------------: | -------------------: |
| train / validation |                          37 |                    0 |
| train / test       |                          69 |                    0 |
| validation / test  |                          19 |                    0 |

The outer training partition is split again by complete constructed groups: 438 supervised-MLE requests and 95 preference requests. This prevents the preference stage from reusing supervised-fit groups while keeping validation and development-test partitions unchanged.

## Model-fitting workflow

### Lexical reference

The fixed overlap formula combines normalized query/name overlap and query/full-schema overlap. Validation selects its `NO_TOOL` bias and temperature.

### Supervised conditional MLE

The 4,096-dimensional signed-hashing representation includes query/schema tokens, bigrams, overlaps, bounded cross-features, and schema-structure scalars. One shared weight vector scores every observed schema plus the sentinel; menu-level cross-entropy supplies the supervised objective. Weights start from random initialization; no pretrained language-model checkpoint is loaded, fine-tuned, or post-trained.

### Guarded DPO-style preference refinement

The preference partition contributes 95 pairs. For each request, the gold decision is paired against the frozen supervised policy's highest-scoring observed rejection. These are constructed hard-negative pairs, not human feedback.

The raw preference update is interpolated with the supervised-MLE weights over a declared alpha grid. Selection uses validation exact accuracy, then validation NLL, then the smaller alpha:

|               Alpha | Validation exact accuracy | Validation NLL |
| ------------------: | ------------------------: | -------------: |
|                0.00 |                     80.0% |          0.475 |
| 0.25 **← selected** |                     82.6% |          0.468 |
|                0.50 |                     81.7% |          0.463 |
|                0.75 |                     80.0% |          0.460 |
|                1.00 |                     80.0% |          0.460 |

## Feature ablation

These are post-hoc development-test diagnostics; they do not feed model selection.

| Guarded-preference input at evaluation | Exact accuracy |
| -------------------------------------- | -------------: |
| Full schema                            |          78.6% |
| Without parameter text                 |          82.8% |
| Function name only                     |          83.3% |

Removing schema text improved this post-hoc score, which suggests a concrete hypothesis: verbose descriptions or parameters may add lexical noise for this representation. Because this diagnostic was inspected on development-test labels and does not refit the model, it must not be used to choose or advertise an alternative policy without a new development/evaluation cycle.

## Aggregate failure audit

| Stage              | Errors | Unnecessary calls | Missed calls | Wrong tools |
| ------------------ | -----: | ----------------: | -----------: | ----------: |
| Lexical reference  |     34 |                12 |           21 |           1 |
| Supervised MLE     |     40 |                15 |           11 |          14 |
| Guarded preference |     41 |                15 |           11 |          15 |

The learned stages shifted the error mix rather than uniformly improving it: missed calls fell from 21 to 11, while wrong-tool errors rose from 1 to 15. A deployment decision would need explicit costs for these different failures.

## Confidence triage diagnostic

Selective accuracy is computed by retaining the most confident decisions at each coverage level. It is descriptive and does not define a deployment threshold.

| Coverage | Lexical reference | Supervised MLE | Guarded preference |
| -------: | ----------------: | -------------: | -----------------: |
|    25.0% |            100.0% |          97.9% |              97.9% |
|    50.0% |             96.9% |          94.8% |              94.8% |
|    75.0% |             93.1% |          87.5% |              87.5% |
|    90.1% |             86.1% |          82.7% |              81.5% |
|   100.0% |             82.3% |          79.2% |              78.6% |

## Paired uncertainty

The bootstrap resamples the documented constructed groups and keeps each request's stage predictions paired. It quantifies test-group resampling uncertainty conditional on this fitted run and benchmark design. The development-test partition is excluded from fitting and calibration in code, but results have been inspected during development; this is not preregistered confirmatory evidence.

| Comparison | Difference | 95% group-bootstrap interval | Bootstrap fraction Δ > 0 | Groups |
| --- | --: | --: | --: | --: |
| Supervised MLE − lexical | -3.1 pp | [-11.0 pp, +4.8 pp] | 20.5% | 133 |
| Guarded preference − supervised MLE | -0.5 pp | [-1.7 pp, +0.0 pp] | 0.0% | 133 |

The bootstrap fraction is the empirical share of resampled group replicates with a positive paired difference. It is neither a posterior probability nor a frequentist p-value.

Secondary exact McNemar diagnostic for supervised MLE vs. guarded preference: supervised-only correct = 1, preference-only correct = 0, two-sided p = 1.0000.

## Reproduce and inspect

```bash
python download_data.py --accept-license
python run_demo.py
python -m unittest discover -s tests -v
python public_release.py --check
```

The local `artifacts/` directory contains the full experiment manifest, split manifest, local-only row-level predictions, preference metadata, and compact model state. The prediction file omits raw queries but remains row-level data. Raw benchmark rows and all row-level artifacts are excluded from the public repository.

### Result provenance

- Result schema: `1`.
- Upstream Gorilla commit: `6ea57973c7a6097fd7c5915698c54c17c5b1b6c8`.
- Parsed-corpus SHA-256: `9de5617fe7b139a132e9bfafdf56b48dcf74a4a13359cb5d1db20ae512d865d6`.
- Configuration SHA-256: `242ecf6d750ee6242bf45c9c5db0a358d0bbd7d3c2e0ac87f54ff873d62c815b`.
- Executable-source-tree SHA-256: `aaa1df7188a4e37482bd3a56700d96d1cccde36fdb6e34688873ada3822cf6dd`.
- Runtime-lock SHA-256: `33bf835e35f91b7bce3401f5660356d6658ea15b4d1f4e5a57b3ae95d688ebc4`.
- Runtime: Python `3.12.5`; NumPy `2.2.6`.

The source-tree digest covers the executable source files listed in `RESULTS.json`; it is not a Git commit ID and excludes generated reports, raw data, and local artifacts. `RESULTS.json`, this Markdown report, and the HTML report are generated from the same aggregate result object.

## Claim boundary

This report supports statements about relative routing performance on the pinned BFCL-derived split. It does not support claims about argument generation, API execution, official BFCL performance, production safety, or real customer traffic. See [MATH.md](MATH.md), [DATA.md](DATA.md), and [LIMITATIONS.md](LIMITATIONS.md) for the full audit trail.

## Next experiments

Without reusing development-test labels for selection, the next development cycle should compare regularized schema channels, semantic representations, and cost-sensitive abstention on a fresh validation design; then evaluate argument generation and execution on an external BFCL-compatible partition.

_Configuration `242ecf6d750e` · dataset `9de5617fe7b1` · source `aaa1df7188a4` · lock `33bf835e35f9` · 3,000 bootstrap repetitions._
