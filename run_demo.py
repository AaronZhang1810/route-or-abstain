#!/usr/bin/env python3
"""Run the complete fast experiment and generate auditable artifacts."""

from __future__ import annotations

import argparse
from pathlib import Path
import webbrowser

from tooluse_lab.experiment import run_experiment


ROOT = Path(__file__).resolve().parent


def pct(value: float) -> str:
    return f"{100 * value:5.1f}%"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20260808)
    parser.add_argument("--bootstrap-reps", type=int, default=3000)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "bfcl")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "artifacts",
        help="local-only artifact directory (default: ./artifacts)",
    )
    parser.add_argument("--open", action="store_true", help="open the generated report")
    args = parser.parse_args()
    result = run_experiment(
        args.output_dir,
        args.seed,
        args.bootstrap_reps,
        data_dir=args.data_dir,
    )

    print("\nSmall-Model Tool-Routing Objective Lab")
    print("=" * 47)
    test = result["data"]["outer_split"]["test"]
    print(f"Development-test set: {test['n']} cases / {test['groups']} split groups")
    print(f"Leakage assertions: {'PASS' if result['data']['leakage']['passed'] else 'FAIL'}")
    print("\nStage               exact routing   tool tasks   NO_TOOL   ECE")
    labels = {"lexical": "LEXICAL", "sft": "SUPERVISED MLE", "dpo": "GUARDED DPO"}
    for name in ("lexical", "sft", "dpo"):
        m = result["metrics"][name]
        print(f"{labels[name]:<19} {pct(m['exact_decision_accuracy']):>8}       "
              f"{pct(m['positive_tool_accuracy']):>8}   {pct(m['no_tool_accuracy']):>8}   "
              f"{pct(m['ece']):>7}")
    effect = result["comparison"]["sft_to_dpo"]
    lo, hi = effect["cluster_bootstrap_95"]
    print(f"\nDPO - supervised MLE exact-routing effect: {effect['difference'] * 100:+.1f} pp "
          f"(95% split-group bootstrap [{lo * 100:+.1f}, {hi * 100:+.1f}] pp)")
    print(f"\nLocal report: {args.output_dir / 'report.html'}")
    print(f"GitHub report: {ROOT / 'REPORT.md'}")
    print(f"Pages report: {ROOT / 'docs' / 'index.html'}")
    if args.open:
        webbrowser.open((args.output_dir / "report.html").resolve().as_uri())


if __name__ == "__main__":
    main()
