# Third-party data and dependencies

This repository's original source code and documentation are copyright Jihuan
Aaron Zhang and released under the [MIT License](LICENSE). That license does not
replace the terms attached to separately downloaded benchmark data or Python
dependencies. See [NOTICE.md](NOTICE.md) for the concise ownership and license
boundary.

## Berkeley Function Calling Leaderboard V4

The reproducible data-acquisition path fetches five files from the official
[`ShishirPatil/gorilla`](https://github.com/ShishirPatil/gorilla) repository:

- `berkeley-function-call-leaderboard/bfcl_eval/data/BFCL_v4_simple_python.json`
  (questions and tool schemas)
- `berkeley-function-call-leaderboard/bfcl_eval/data/possible_answer/BFCL_v4_simple_python.json`
  (reference calls)
- `berkeley-function-call-leaderboard/bfcl_eval/data/BFCL_v4_multiple.json`
  (multi-candidate questions and schemas)
- `berkeley-function-call-leaderboard/bfcl_eval/data/possible_answer/BFCL_v4_multiple.json`
  (reference calls)
- `berkeley-function-call-leaderboard/bfcl_eval/data/BFCL_v4_irrelevance.json`
  (no-tool examples)

The source is pinned to commit
[`6ea57973c7a6097fd7c5915698c54c17c5b1b6c8`](https://github.com/ShishirPatil/gorilla/tree/6ea57973c7a6097fd7c5915698c54c17c5b1b6c8).
The Gorilla repository and BFCL data are published under the
[Apache License 2.0](https://github.com/ShishirPatil/gorilla/blob/6ea57973c7a6097fd7c5915698c54c17c5b1b6c8/LICENSE).
See [DATA.md](DATA.md) for exact source paths, checksums, transformations, and
the benchmark citation.

Raw BFCL rows are downloaded on demand and are not included in this Git
repository or its GitHub Pages artifact. Aggregate derived metrics may be
published in `REPORT.md` and `docs/index.html` with source attribution.

## Python dependencies

Dependencies are installed from their upstream distributions and are not
vendored. Their licenses remain with their respective authors. The exact core
and CI environments are recorded in `requirements-lock.txt` and
`requirements-dev-lock.txt`.
