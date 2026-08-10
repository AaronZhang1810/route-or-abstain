"""Evaluation and paired uncertainty for schema-conditioned BFCL routing."""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .bfcl import NO_TOOL_NAME, RoutingExample
from .schema_policy import (
    EncodedExample,
    LexicalPolicy,
    SchemaPolicy,
)


def _rank(probabilities: np.ndarray, names: Sequence[str]) -> list[int]:
    # Probability descending, then name ascending makes ties reproducible.
    return sorted(range(len(names)), key=lambda index: (-float(probabilities[index]), names[index]))


def predict_lexical(model: LexicalPolicy,
                    examples: Sequence[RoutingExample]) -> list[dict[str, Any]]:
    rows = []
    for example in examples:
        probabilities = model.probabilities_for(example)
        rows.append(_prediction_row(example, probabilities))
    return rows


def predict_schema(model: SchemaPolicy,
                   encoded: Sequence[EncodedExample]) -> list[dict[str, Any]]:
    return [
        _prediction_row(item.example, model.probabilities(item.features))
        for item in encoded
    ]


def _prediction_row(example: RoutingExample,
                    probabilities: np.ndarray) -> dict[str, Any]:
    schemas = example.candidates_with_sentinel()
    names = [schema.name for schema in schemas]
    if probabilities.shape != (len(names),):
        raise ValueError(f"{example.task_id}: probability vector has the wrong shape")
    order = _rank(probabilities, names)
    target = names.index(example.target_name)
    predicted = order[0]
    target_rank = order.index(target) + 1
    positive = example.target_name != NO_TOOL_NAME
    correct = predicted == target
    return {
        "task_id": example.task_id,
        "source_category": example.source_category,
        "group_id": example.group_id,
        "split": example.split,
        "native_candidate_count": len(example.candidates),
        "decision_count": len(names),
        "true_action": example.target_name,
        "predicted_action": names[predicted],
        "confidence": float(probabilities[predicted]),
        "target_probability": float(probabilities[target]),
        "probabilities": [float(value) for value in probabilities],
        "ranked_actions": [names[index] for index in order],
        "target_rank": int(target_rank),
        "action_correct": bool(correct),
        "tool_task": bool(positive),
        "tool_name_correct": bool(positive and correct),
        "no_tool_correct": bool(not positive and correct),
        "unnecessary_tool": bool(not positive and names[predicted] != NO_TOOL_NAME),
        "missed_tool": bool(positive and names[predicted] == NO_TOOL_NAME),
    }


def wilson_interval(successes: int, total: int,
                    z: float = 1.959963984540054) -> tuple[float, float]:
    if total <= 0:
        return 0.0, 0.0
    rate = successes / total
    denominator = 1 + z * z / total
    center = (rate + z * z / (2 * total)) / denominator
    half = z * math.sqrt(
        rate * (1 - rate) / total + z * z / (4 * total * total)
    ) / denominator
    return max(0.0, center - half), min(1.0, center + half)


def calibration_bins(rows: Sequence[dict[str, Any]],
                     n_bins: int = 10) -> list[dict[str, float]]:
    if not rows:
        return []
    order = np.argsort([row["confidence"] for row in rows])
    bins = []
    for indices in np.array_split(order, min(n_bins, len(rows))):
        if not len(indices):
            continue
        chosen = [rows[int(index)] for index in indices]
        bins.append(
            {
                "n": len(chosen),
                "confidence": float(np.mean([row["confidence"] for row in chosen])),
                "accuracy": float(np.mean([row["action_correct"] for row in chosen])),
            }
        )
    return bins


def summarize(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise ValueError("Cannot summarize empty prediction rows")
    n = len(rows)
    success = np.asarray([row["action_correct"] for row in rows], dtype=float)
    positive = [row for row in rows if row["tool_task"]]
    negative = [row for row in rows if not row["tool_task"]]
    multiple = [row for row in rows if row["source_category"] == "multiple"]
    target_probabilities = np.asarray([row["target_probability"] for row in rows])
    nll = -float(np.mean(np.log(np.maximum(target_probabilities, 1e-12))))
    brier_values = []
    for row in rows:
        probabilities = np.asarray(row["probabilities"], dtype=float)
        # For a one-hot target, multiclass Brier = sum(p^2)-2p_y+1.
        brier_values.append(float(np.sum(probabilities * probabilities)
                                  - 2 * row["target_probability"] + 1))
    bins = calibration_bins(rows)
    ece = sum(
        value["n"] / n * abs(value["accuracy"] - value["confidence"])
        for value in bins
    )
    successes = int(success.sum())
    categories = {}
    for category in sorted({row["source_category"] for row in rows}):
        subset = [row for row in rows if row["source_category"] == category]
        count = sum(row["action_correct"] for row in subset)
        categories[category] = {
            "n": len(subset),
            "exact_decision_accuracy": count / len(subset),
            "wilson_95": list(wilson_interval(count, len(subset))),
        }
    return {
        "n": n,
        "exact_decision_accuracy": float(success.mean()),
        # Compatibility alias retained for downstream report code.
        "action_accuracy": float(success.mean()),
        "exact_decision_wilson_95": list(wilson_interval(successes, n)),
        "positive_tool_accuracy": (
            float(np.mean([row["action_correct"] for row in positive])) if positive else 0.0
        ),
        "no_tool_accuracy": (
            float(np.mean([row["action_correct"] for row in negative])) if negative else 0.0
        ),
        "native_multi_candidate_accuracy": (
            float(np.mean([row["action_correct"] for row in multiple])) if multiple else 0.0
        ),
        "positive_mrr": (
            float(np.mean([1 / row["target_rank"] for row in positive])) if positive else 0.0
        ),
        "positive_recall_at_2": (
            float(np.mean([row["target_rank"] <= 2 for row in positive])) if positive else 0.0
        ),
        "positive_recall_at_3": (
            float(np.mean([row["target_rank"] <= 3 for row in positive])) if positive else 0.0
        ),
        "unnecessary_tool_rate": (
            float(np.mean([row["unnecessary_tool"] for row in negative])) if negative else 0.0
        ),
        "missed_tool_rate": (
            float(np.mean([row["missed_tool"] for row in positive])) if positive else 0.0
        ),
        "negative_log_likelihood": nll,
        "brier_score": float(np.mean(brier_values)),
        "ece": float(ece),
        "mean_confidence": float(np.mean([row["confidence"] for row in rows])),
        "calibration_bins": bins,
        "by_category": categories,
    }


def _assert_paired(rows_a: Sequence[dict[str, Any]],
                   rows_b: Sequence[dict[str, Any]]) -> None:
    if len(rows_a) != len(rows_b):
        raise ValueError("Paired rows must have equal length")
    for left, right in zip(rows_a, rows_b):
        if left["task_id"] != right["task_id"]:
            raise ValueError("Paired rows are not task-id aligned")


def paired_cluster_bootstrap(rows_a: Sequence[dict[str, Any]],
                             rows_b: Sequence[dict[str, Any]], *,
                             repetitions: int = 2000,
                             seed: int = 0) -> dict[str, Any]:
    """Paired bootstrap over constructed normalized-query/label-family groups."""

    _assert_paired(rows_a, rows_b)
    if repetitions < 100:
        raise ValueError("Use at least 100 bootstrap repetitions")
    clusters: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows_a):
        clusters[str(row["group_id"])].append(index)
    cluster_ids = sorted(clusters)
    rng = np.random.default_rng(seed)
    differences = np.empty(repetitions, dtype=np.float64)
    for repetition in range(repetitions):
        sampled_ids = rng.choice(cluster_ids, size=len(cluster_ids), replace=True)
        indices = [index for group_id in sampled_ids for index in clusters[str(group_id)]]
        left = np.mean([rows_a[index]["action_correct"] for index in indices])
        right = np.mean([rows_b[index]["action_correct"] for index in indices])
        differences[repetition] = right - left
    observed = (
        np.mean([row["action_correct"] for row in rows_b])
        - np.mean([row["action_correct"] for row in rows_a])
    )
    return {
        "difference": float(observed),
        "cluster_bootstrap_95": [
            float(np.quantile(differences, 0.025)),
            float(np.quantile(differences, 0.975)),
        ],
        "bootstrap_fraction_positive": float(np.mean(differences > 0)),
        "repetitions": repetitions,
        "clusters": len(cluster_ids),
        "resampling_unit": "constructed normalized-query/label-family split group",
    }


def exact_mcnemar(rows_a: Sequence[dict[str, Any]],
                  rows_b: Sequence[dict[str, Any]]) -> dict[str, Any]:
    _assert_paired(rows_a, rows_b)
    a_only = sum(
        left["action_correct"] and not right["action_correct"]
        for left, right in zip(rows_a, rows_b)
    )
    b_only = sum(
        right["action_correct"] and not left["action_correct"]
        for left, right in zip(rows_a, rows_b)
    )
    discordant = a_only + b_only
    if discordant:
        tail = sum(math.comb(discordant, index) for index in range(min(a_only, b_only) + 1))
        p_value = min(1.0, 2.0 * tail / 2**discordant)
    else:
        p_value = 1.0
    return {
        "a_only": int(a_only),
        "b_only": int(b_only),
        "discordant": int(discordant),
        "exact_two_sided_p": float(p_value),
        "note": "Item-level diagnostic; the group-cluster bootstrap is primary.",
    }


def risk_coverage(rows: Sequence[dict[str, Any]]) -> list[dict[str, float]]:
    ordered = sorted(rows, key=lambda row: (-row["confidence"], row["task_id"]))
    result = []
    for requested in (0.25, 0.5, 0.75, 0.9, 1.0):
        count = max(1, int(round(len(ordered) * requested)))
        accepted = ordered[:count]
        result.append(
            {
                "coverage": count / len(ordered),
                "selective_accuracy": float(
                    np.mean([row["action_correct"] for row in accepted])
                ),
                "minimum_confidence": float(accepted[-1]["confidence"]),
            }
        )
    return result


def write_predictions_csv(path: str | Path,
                          stage_rows: dict[str, Sequence[dict[str, Any]]]) -> None:
    """Write row-level local diagnostics without copying BFCL query text."""

    fields = [
        "stage",
        "task_id",
        "source_category",
        "group_id",
        "native_candidate_count",
        "true_action",
        "predicted_action",
        "confidence",
        "target_rank",
        "action_correct",
        "unnecessary_tool",
        "missed_tool",
    ]
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for stage, rows in stage_rows.items():
            for row in rows:
                writer.writerow({"stage": stage, **{field: row.get(field) for field in fields[1:]}})
