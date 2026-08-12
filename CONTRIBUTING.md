# Contributing

This is a compact portfolio reference implementation. Focused bug reports, reproducibility fixes, and tests are welcome.

## Local checks

Create an isolated Python 3.10+ environment and install the locked development dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev-lock.txt
python -m ruff check .
python -m pytest
python -m unittest discover -s tests -v
python public_release.py --check
git add <reviewed-files>
python public_release.py --check --staged --history
python public_release.py --source-digest --staged --history
git diff --cached --check
```

Tests and linting must run without downloading BFCL data or model weights. Integration and reference-benchmark commands acquire their inputs separately as documented in `DATA.md`.

## Data and generated files

Do not add raw benchmark rows, serialized policies, row-level predictions, or generated experiment state to a pull request. Only reviewed aggregate reports belong in `RESULTS.json`, `REPORT.md`, and `docs/index.html`. The fail-closed release scanner enforces this boundary against both the live tree and the exact Git index proposed for commit.

Keep benchmark attribution and license information intact. If data provenance, the pinned upstream revision, a source checksum, or a transformation changes, update `DATA.md`, `THIRD_PARTY.md`, tests, and the aggregate report together.

## Changes

Keep changes narrow, include a regression test, and document any user-visible behavior. Report security issues privately according to `SECURITY.md` rather than opening a public issue.
