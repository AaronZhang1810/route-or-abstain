# Data provenance and benchmark construction

## Source

The experiment uses a pinned subset of the **Berkeley Function Calling Leaderboard (BFCL) V4** data from the official [`ShishirPatil/gorilla`](https://github.com/ShishirPatil/gorilla) repository:

- `berkeley-function-call-leaderboard/bfcl_eval/data/BFCL_v4_simple_python.json`
- `berkeley-function-call-leaderboard/bfcl_eval/data/possible_answer/BFCL_v4_simple_python.json`
- `berkeley-function-call-leaderboard/bfcl_eval/data/BFCL_v4_multiple.json`
- `berkeley-function-call-leaderboard/bfcl_eval/data/possible_answer/BFCL_v4_multiple.json`
- `berkeley-function-call-leaderboard/bfcl_eval/data/BFCL_v4_irrelevance.json`

Every URL is pinned to Gorilla commit [`6ea57973c7a6097fd7c5915698c54c17c5b1b6c8`](https://github.com/ShishirPatil/gorilla/tree/6ea57973c7a6097fd7c5915698c54c17c5b1b6c8), not a moving branch. The acquisition script also checks the expected byte length and SHA-256 digest before accepting each file.

| File relative to `berkeley-function-call-leaderboard/bfcl_eval/data/` | Bytes | Records | SHA-256 |
| --- | --: | --: | --- |
| `BFCL_v4_simple_python.json` | 283,274 | 400 | `82dd63ba502eb2520c6b5d1d9a5c4b590e03ff261565175561f6228a367d1991` |
| `possible_answer/BFCL_v4_simple_python.json` | 63,627 | 400 | `90cd5bc653690ee8e459b5b3f3fc9458606f7f3fcbf795bb51b7dc581f8c86dc` |
| `BFCL_v4_multiple.json` | 316,583 | 200 | `aef168155ebd74b7ac2401198b201343bc7d16d7a3d7e0d4e6d8ee82c6969b2a` |
| `possible_answer/BFCL_v4_multiple.json` | 32,254 | 200 | `244e00ce9395df948bcafc7bee64e8f9c87ef70887587d83cae45b13699f3047` |
| `BFCL_v4_irrelevance.json` | 159,940 | 240 | `2b6ed4c2e992cdcf5f1678a701851f944bef7550ee026ed1ddb89efed5be01a6` |

BFCL describes `simple_python` as single-turn Python function-calling examples, `multiple` as selection among two to four supplied function schemas, and `irrelevance` as cases in which the supplied function is not relevant and should not be called. This project uses those records for a narrower schema-conditioned routing problem; it does **not** reproduce BFCL's official model evaluation.

## Acquire the files

Raw benchmark rows are intentionally excluded from Git and GitHub Pages. Download and verify them locally:

```bash
python download_data.py --accept-license
```

`--accept-license` makes acceptance of the upstream terms explicit. A completed download writes a local manifest recording source URLs, the pinned revision, checksums, and sizes. Re-running the command verifies the existing files rather than silently trusting or replacing them.

The downloader accepts only HTTPS responses from the configured official source, uses bounded reads, writes through a temporary file, and replaces the destination only after verification. If a pinned upstream file changes, acquisition fails closed.

## What “real dataset” means here

The examples are published third-party benchmark records; they are no longer templates invented inside this repository. They should still not be described as private customer logs, a random sample of tool traffic, or production validation. The distinction matters because benchmark composition and deployment traffic can have very different schema, language, prevalence, and error-cost distributions.

## Derived task

The parser converts the selected BFCL records into schema-conditioned choice examples:

- a `simple_python` query is paired with the tool schema identified by its reference answer as a positive routing decision;
- a `multiple` query retains its genuine two-to-four-tool candidate menu and the reference answer identifies the relevant tool;
- non-target schemas in `multiple` are observed negative candidates;
- an `irrelevance` query supplies a labeled `NO_TOOL` decision because its offered schema is intentionally unrelated;
- every menu receives the same explicit `NO_TOOL` sentinel, which competes with the observed tool schemas under one conditional-choice policy;
- tool name, description, and parameter-schema text are treated as model inputs, so the action space is dynamic rather than a fixed list of intent labels.

For preference refinement, each labeled target is paired with the highest-scoring rejected choice in its observed menu, including the sentinel. These are algorithmic hard-negative pairs, **not human preference annotations**.

The learned policy is a linear conditional-logit model fitted from random initialization on these derived records. It is not a pretrained language model: no checkpoint is loaded, fine-tuned, or post-trained. The code's internal `sft` key is historical shorthand for supervised conditional-MLE fitting.

Records sharing a normalized query or connected **label-bearing** function-name family are assigned to one constructed group before splitting. For positive cases, the target family defines this connection; for irrelevance cases, all offered schema families do. A seeded hash assigns whole groups 65%/15%/20% to train, validation, and development test. The run aborts if any task ID, normalized query, or constructed group crosses a split.

Non-target candidates in positive `multiple` menus are not grouping keys and can recur across partitions. The reference-corpus audit found **69 candidate tool names shared by outer train and development test**; each recurrence involves a positive-menu non-target in at least one partition. Consequently, this is not an unseen-tool evaluation. The split is still stricter than a random row split, but it cannot prove semantic independence or prevent every form of schema-family recurrence.

For the pinned reference configuration, the parser retains **840 BFCL requests**: 400 `simple_python`, 200 `multiple`, and 240 `irrelevance`, grouped into 635 constructed query/label-family groups. The deterministic seed split is:

| Split            | Simple Python | Multiple | Irrelevance |   Total |
| ---------------- | ------------: | -------: | ----------: | ------: |
| Training         |           252 |      126 |         155 |     533 |
| Validation       |            56 |       25 |          34 |     115 |
| Development test |            92 |       49 |          51 |     192 |
| **All**          |       **400** |  **200** |     **240** | **840** |

Within outer training, the same constructed-group rule yields 438 supervised-MLE requests and 95 preference requests. The generated manifest records the outer counts and the full source fingerprint, whose prefix for the reference corpus is `9de5617f`. The downloader separately checks each source file; this aggregate fingerprint covers the parsed corpus used by the experiment.

## Label and task boundaries

The reference-answer file is used to identify the target function name for positive records. This project does not score reference arguments. It measures whether the router selects the correct tool—or abstains—not whether a language model can emit a complete executable call.

No BFCL function is executed. The study therefore contains no claims about runtime API correctness, side effects, answer grounding, or official BFCL AST/execution accuracy.

## Licensing and redistribution

The pinned Gorilla repository and BFCL data identify Apache License 2.0. The project's own code is distributed under the repository's [MIT License](LICENSE); that does not replace upstream terms. See [THIRD_PARTY.md](THIRD_PARTY.md) for the separation between project code, benchmark data, and Python dependencies.

The repository does not redistribute raw BFCL rows. This keeps the public history small, preserves a verifiable acquisition boundary, and avoids accidentally publishing row-level experiment artifacts.

## Citation

Please cite the benchmark authors when using the derived experiment. The following entry follows the citation supplied by the official BFCL page:

```bibtex
@inproceedings{patil2025bfcl,
  title     = {The Berkeley Function Calling Leaderboard (BFCL): From Tool Use
               to Agentic Evaluation of Large Language Models},
  author    = {Patil, Shishir G. and Mao, Huanzhi and Cheng-Jie Ji, Charlie and
               Yan, Fanjia and Suresh, Vishnu and Stoica, Ion and
               E. Gonzalez, Joseph},
  year      = {2024},
  booktitle = {Advances in Neural Information Processing Systems}
}
```

Official citation page: <https://gorilla.cs.berkeley.edu/blogs/8_berkeley_function_calling_leaderboard.html#citation>.

The repository itself supplies additional software citation metadata in [`CITATION.cff`](CITATION.cff).
