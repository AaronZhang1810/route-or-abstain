#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ ! -f data/bfcl/BFCL_v4_simple_python.json ]]; then
  echo "BFCL data is not present. Review the upstream license, then run:"
  echo "  python3 download_data.py --accept-license"
  exit 2
fi
if [[ ! -x .venv/bin/python ]]; then
  python3 -m venv .venv
fi
.venv/bin/python -m pip install -q -r requirements-lock.txt
.venv/bin/python run_demo.py --open
