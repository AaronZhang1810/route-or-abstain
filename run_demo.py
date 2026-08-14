#!/usr/bin/env python3
"""Run or self-test the compact BFCL schema-routing experiment."""

from __future__ import annotations

import argparse
from pathlib import Path
import webbrowser

import numpy as np

from download_data import acquire
from tooluse_lab.bfcl import NO_TOOL_NAME, RoutingExample, ToolSchema
from tooluse_lab.experiment import run_experiment
from tooluse_lab.schema_policy import (
    SchemaPairVectorizer,
    SchemaPolicy,
    conditional_cross_entropy,
    conditional_gradient,
    dpo_loss,
    encode_examples,
    mine_hard_preferences,
    train_dpo,
    train_sft,
)


ROOT = Path(__file__).resolve().parent


def pct(value: float) -> str:
    return f"{100 * value:5.1f}%"


def self_test() -> None:
    """Exercise feature construction and both training objectives without downloads."""

    weather = ToolSchema(
        "get_weather",
        "Return the weather forecast for a city.",
        {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    )
    calendar = ToolSchema(
        "create_calendar_event",
        "Create a calendar event at a requested time.",
        {
            "type": "object",
            "properties": {"title": {"type": "string"}},
            "required": ["title"],
        },
    )
    examples = (
        RoutingExample(
            "self-test-weather",
            "What is the weather forecast for Boston?",
            (weather, calendar),
            weather.name,
            "multiple",
            "self-test-weather-group",
        ),
        RoutingExample(
            "self-test-calendar",
            "Schedule a project review tomorrow.",
            (weather, calendar),
            calendar.name,
            "multiple",
            "self-test-calendar-group",
        ),
        RoutingExample(
            "self-test-abstain",
            "Tell me a short joke.",
            (weather, calendar),
            NO_TOOL_NAME,
            "irrelevance",
            "self-test-abstain-group",
        ),
    )
    vectorizer = SchemaPairVectorizer(512)
    encoded = encode_examples(examples, vectorizer)
    if any(item.features.shape != (3, 512) for item in encoded):
        raise RuntimeError("Self-test failed: unexpected query-schema feature shape")
    if any(not np.all(np.isfinite(item.features)) for item in encoded):
        raise RuntimeError("Self-test failed: non-finite query-schema features")

    model = SchemaPolicy(vectorizer.dimension, seed=7)
    analytic = conditional_gradient(model, encoded)
    coordinate = int(np.argmax(np.abs(analytic)))
    epsilon = 1e-6
    original = float(model.weights[coordinate])
    model.weights[coordinate] = original + epsilon
    loss_plus = conditional_cross_entropy(model, encoded)
    model.weights[coordinate] = original - epsilon
    loss_minus = conditional_cross_entropy(model, encoded)
    model.weights[coordinate] = original
    finite_difference = (loss_plus - loss_minus) / (2 * epsilon)
    if not np.isclose(analytic[coordinate], finite_difference, rtol=1e-5, atol=1e-7):
        raise RuntimeError("Self-test failed: conditional-MLE gradient mismatch")

    supervised_start = conditional_cross_entropy(model, encoded)
    train_sft(
        model,
        encoded,
        epochs=12,
        batch_size=3,
        learning_rate=0.05,
        l2=0.0,
        seed=11,
    )
    supervised_end = conditional_cross_entropy(model, encoded)
    if not supervised_end < supervised_start:
        raise RuntimeError("Self-test failed: supervised objective did not decrease")

    reference = model.clone()
    preferences = mine_hard_preferences(reference, encoded)
    preference_model = reference.clone()
    preference_start = dpo_loss(preference_model, preferences)
    train_dpo(
        preference_model,
        reference,
        preferences,
        epochs=8,
        batch_size=3,
        learning_rate=0.02,
        beta=0.7,
        l2_to_reference=0.0,
        seed=13,
    )
    preference_end = dpo_loss(preference_model, preferences)
    if not preference_end < preference_start:
        raise RuntimeError("Self-test failed: preference objective did not decrease")

    print("Self-test passed: feature map, conditional-MLE gradient, and preference update.")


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
    parser.add_argument(
        "--accept-license",
        action="store_true",
        help="accept the pinned upstream BFCL/Gorilla Apache-2.0 terms and acquire data",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="run an offline synthetic contract test and exit",
    )
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.accept_license:
        acquire(args.data_dir)
    elif not args.data_dir.is_dir():
        parser.error("BFCL data is missing; review the upstream terms, then add --accept-license")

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
    print(f"Local Markdown: {args.output_dir / 'REPORT.md'}")
    if args.open:
        webbrowser.open((args.output_dir / "report.html").resolve().as_uri())


if __name__ == "__main__":
    main()
