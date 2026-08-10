"""Transparent schema-conditioned policies for BFCL tool routing.

These policies score the query together with each function schema supplied at
inference time. New tool
names therefore require no classifier-head surgery. A ``NO_TOOL`` sentinel is
ranked in the same choice set, making relevance detection part of inference
rather than a separate post-hoc threshold.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import re
from typing import Sequence

import numpy as np

from .bfcl import NO_TOOL_NAME, RoutingExample, ToolSchema


_CAMEL_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_TOKEN_RE = re.compile(r"[a-z]+(?:[0-9]+)?|<num>", re.I)
_NUMBER_RE = re.compile(r"(?<![A-Za-z])[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?", re.I)


def tokenize(text: str) -> list[str]:
    text = _CAMEL_RE.sub(" ", text).replace("_", " ").replace(".", " ")
    text = _NUMBER_RE.sub(" <num> ", text.lower())
    return _TOKEN_RE.findall(text)


def schema_text(schema: ToolSchema, *, include_description: bool = True,
                include_parameters: bool = True) -> str:
    parts = [schema.name]
    if include_description:
        parts.append(schema.description)
    if include_parameters and schema.parameters:
        properties = schema.parameters.get("properties", {})
        if isinstance(properties, dict):
            for name, value in sorted(properties.items()):
                parts.append(str(name))
                if isinstance(value, dict):
                    parts.append(str(value.get("type", "")))
                    parts.append(str(value.get("description", "")))
        required = schema.parameters.get("required", [])
        if isinstance(required, list):
            parts.extend(str(name) for name in required)
    return " ".join(parts)


class SchemaPairVectorizer:
    """Deterministic signed hashing features over ``(query, tool schema)``."""

    def __init__(self, dimension: int = 4096):
        if dimension < 512:
            raise ValueError("dimension must be at least 512")
        self.dimension = int(dimension)

    @staticmethod
    def _slot(feature: str, dimension: int) -> tuple[int, float]:
        raw = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        number = int.from_bytes(raw, "little")
        return number % dimension, (1.0 if number >> 63 == 0 else -1.0)

    def transform_pair(self, query: str, schema: ToolSchema, *,
                       include_description: bool = True,
                       include_parameters: bool = True) -> np.ndarray:
        query_tokens = tokenize(query)
        name_tokens = tokenize(schema.name)
        document_tokens = tokenize(
            schema_text(
                schema,
                include_description=include_description,
                include_parameters=include_parameters,
            )
        )
        query_set, name_set, document_set = set(query_tokens), set(name_tokens), set(document_tokens)
        overlap = sorted(query_set & document_set)
        name_overlap = sorted(query_set & name_set)
        is_no_tool = schema.name == NO_TOOL_NAME

        features: list[tuple[str, float]] = [("bias", 1.0)]
        mode = "none" if is_no_tool else "tool"
        features.extend((f"{mode}:q:{token}", 1.0) for token in query_tokens)
        features.extend((f"s:{token}", 1.0) for token in document_tokens)
        features.extend((f"overlap:{token}", 1.5) for token in overlap)
        features.extend((f"name_overlap:{token}", 2.0) for token in name_overlap)
        features.extend(
            (f"qb:{left}|{right}", 0.6)
            for left, right in zip(query_tokens, query_tokens[1:])
        )
        features.extend(
            (f"sb:{left}|{right}", 0.4)
            for left, right in zip(document_tokens, document_tokens[1:])
        )
        # Crossed lexical features learn associations such as query "forecast"
        # with schema "weather" while remaining schema-conditioned. Caps bound
        # runtime for unusually verbose BFCL schemas.
        for q_token in sorted(query_set)[:40]:
            for s_token in sorted(document_set)[:60]:
                features.append((f"cross:{q_token}|{s_token}", 0.18))
        denom = max(len(query_set | document_set), 1)
        features.extend(
            [
                ("scalar:overlap_count", min(len(overlap), 8) / 8),
                ("scalar:jaccard", len(overlap) / denom),
                ("scalar:name_overlap", len(name_overlap) / max(len(name_set), 1)),
                ("scalar:no_tool", float(is_no_tool)),
                ("scalar:has_required", float("required" in schema.parameters)),
            ]
        )

        vector = np.zeros(self.dimension, dtype=np.float64)
        for feature, value in features:
            index, sign = self._slot(feature, self.dimension)
            vector[index] += sign * value
        norm = float(np.linalg.norm(vector))
        if norm:
            vector /= norm
        return vector

    def transform_example(self, example: RoutingExample, **kwargs) -> np.ndarray:
        return np.stack(
            [
                self.transform_pair(example.query, schema, **kwargs)
                for schema in example.candidates_with_sentinel()
            ],
            axis=0,
        )


@dataclass(frozen=True)
class EncodedExample:
    example: RoutingExample
    features: np.ndarray
    target_index: int


def encode_examples(examples: Sequence[RoutingExample],
                    vectorizer: SchemaPairVectorizer, **kwargs) -> list[EncodedExample]:
    return [
        EncodedExample(example, vectorizer.transform_example(example, **kwargs), example.target_index())
        for example in examples
    ]


def _softmax(values: np.ndarray) -> np.ndarray:
    shifted = values - np.max(values)
    exp = np.exp(shifted)
    return exp / exp.sum()


class SchemaPolicy:
    """One-vector conditional-logit policy over an observed function menu."""

    def __init__(self, dimension: int = 4096, seed: int = 0):
        self.dimension = int(dimension)
        rng = np.random.default_rng(seed)
        self.weights = rng.normal(0.0, 0.002, size=self.dimension)
        self.temperature = 1.0

    def clone(self) -> "SchemaPolicy":
        value = SchemaPolicy(self.dimension)
        value.weights = self.weights.copy()
        value.temperature = float(self.temperature)
        return value

    @property
    def n_parameters(self) -> int:
        return int(self.weights.size + 1)

    def scores(self, features: np.ndarray) -> np.ndarray:
        return features @ self.weights

    def probabilities(self, features: np.ndarray, *, calibrated: bool = True) -> np.ndarray:
        temperature = self.temperature if calibrated else 1.0
        return _softmax(self.scores(features) / max(float(temperature), 1e-6))


class LexicalPolicy:
    """No-training overlap baseline with validation-tuned NO_TOOL bias."""

    def __init__(self, no_tool_bias: float = 0.35):
        self.no_tool_bias = float(no_tool_bias)
        self.temperature = 1.0

    @property
    def n_parameters(self) -> int:
        return 2

    def scores_for(self, example: RoutingExample) -> np.ndarray:
        q = set(tokenize(example.query))
        scores: list[float] = []
        for schema in example.candidates_with_sentinel():
            if schema.name == NO_TOOL_NAME:
                scores.append(self.no_tool_bias)
                continue
            name = set(tokenize(schema.name))
            document = set(tokenize(schema_text(schema)))
            overlap = len(q & document) / max(math.sqrt(len(q) * len(document)), 1.0)
            name_overlap = len(q & name) / max(len(name), 1)
            scores.append(1.6 * name_overlap + overlap)
        return np.asarray(scores, dtype=np.float64)

    def probabilities_for(self, example: RoutingExample, *, calibrated: bool = True) -> np.ndarray:
        temperature = self.temperature if calibrated else 1.0
        return _softmax(self.scores_for(example) / max(float(temperature), 1e-6))


@dataclass(frozen=True)
class TrainingHistory:
    losses: list[float]
    epochs: int
    objective: str


class _Adam:
    def __init__(self, shape: tuple[int, ...], learning_rate: float):
        self.m = np.zeros(shape, dtype=np.float64)
        self.v = np.zeros(shape, dtype=np.float64)
        self.t = 0
        self.learning_rate = float(learning_rate)

    def step(self, value: np.ndarray, gradient: np.ndarray) -> None:
        self.t += 1
        self.m = 0.9 * self.m + 0.1 * gradient
        self.v = 0.999 * self.v + 0.001 * gradient * gradient
        mhat = self.m / (1 - 0.9**self.t)
        vhat = self.v / (1 - 0.999**self.t)
        value -= self.learning_rate * mhat / (np.sqrt(vhat) + 1e-8)


def conditional_cross_entropy(model: SchemaPolicy,
                              encoded: Sequence[EncodedExample]) -> float:
    if not encoded:
        raise ValueError("Cross-entropy requires at least one example")
    losses = []
    for item in encoded:
        scores = model.scores(item.features)
        maximum = float(np.max(scores))
        losses.append(
            maximum + math.log(float(np.exp(scores - maximum).sum()))
            - float(scores[item.target_index])
        )
    return float(np.mean(losses))


def conditional_gradient(model: SchemaPolicy,
                         encoded: Sequence[EncodedExample]) -> np.ndarray:
    """Exact gradient of the unregularized menu-level cross-entropy."""

    if not encoded:
        raise ValueError("Cross-entropy requires at least one example")
    gradient = np.zeros_like(model.weights)
    for item in encoded:
        probabilities = model.probabilities(item.features, calibrated=False)
        gradient += probabilities @ item.features - item.features[item.target_index]
    return gradient / len(encoded)


def train_sft(model: SchemaPolicy, encoded: Sequence[EncodedExample], *, epochs: int = 36,
              batch_size: int = 32, learning_rate: float = 0.025,
              l2: float = 2e-4, seed: int = 0) -> TrainingHistory:
    """Fit the random-init policy by conditional maximum likelihood.

    ``sft`` is retained as a compact artifact/API stage key because this is the
    supervised cross-entropy objective used in SFT workflows. No pretrained
    checkpoint is fine-tuned in this statistical reference implementation.
    """

    if not encoded:
        raise ValueError("Supervised conditional-MLE fitting requires at least one example")
    rng = np.random.default_rng(seed)
    optimizer = _Adam(model.weights.shape, learning_rate)
    losses: list[float] = []
    for _ in range(epochs):
        order = rng.permutation(len(encoded))
        for start in range(0, len(order), batch_size):
            indices = order[start : start + batch_size]
            gradient = np.zeros_like(model.weights)
            for index in indices:
                item = encoded[int(index)]
                probabilities = model.probabilities(item.features, calibrated=False)
                gradient += probabilities @ item.features - item.features[item.target_index]
            gradient /= len(indices)
            gradient += l2 * model.weights
            optimizer.step(model.weights, gradient)
        losses.append(conditional_cross_entropy(model, encoded))
    return TrainingHistory(losses, epochs, "supervised conditional-MLE cross-entropy")


@dataclass(frozen=True)
class PreferencePair:
    task_id: str
    group_id: str
    source_category: str
    chosen_name: str
    rejected_name: str
    difference_features: np.ndarray
    reference_margin: float


def mine_hard_preferences(reference: SchemaPolicy,
                          encoded: Sequence[EncodedExample]) -> list[PreferencePair]:
    """Pair each target with the highest-scoring observed rejected decision."""

    pairs: list[PreferencePair] = []
    for item in encoded:
        scores = reference.scores(item.features)
        rejected_indices = [index for index in range(len(scores)) if index != item.target_index]
        rejected = max(rejected_indices, key=lambda index: (float(scores[index]), -index))
        schemas = item.example.candidates_with_sentinel()
        difference = item.features[item.target_index] - item.features[rejected]
        pairs.append(
            PreferencePair(
                task_id=item.example.task_id,
                group_id=item.example.group_id,
                source_category=item.example.source_category,
                chosen_name=schemas[item.target_index].name,
                rejected_name=schemas[rejected].name,
                difference_features=difference,
                reference_margin=float(difference @ reference.weights),
            )
        )
    return pairs


def dpo_loss(model: SchemaPolicy, pairs: Sequence[PreferencePair], beta: float = 0.7) -> float:
    if not pairs:
        raise ValueError("DPO requires at least one preference pair")
    delta = np.asarray(
        [
            beta * (float(pair.difference_features @ model.weights) - pair.reference_margin)
            for pair in pairs
        ]
    )
    return float(np.mean(np.logaddexp(0.0, -delta)))


def dpo_gradient(model: SchemaPolicy, pairs: Sequence[PreferencePair],
                 beta: float = 0.7) -> np.ndarray:
    """Exact gradient of the unregularized DPO pairwise-logistic objective."""

    if not pairs:
        raise ValueError("DPO requires at least one preference pair")
    gradient = np.zeros_like(model.weights)
    for pair in pairs:
        margin = float(pair.difference_features @ model.weights)
        delta = beta * (margin - pair.reference_margin)
        coefficient = -beta / (1.0 + math.exp(float(np.clip(delta, -40, 40))))
        gradient += coefficient * pair.difference_features
    return gradient / len(pairs)


def train_dpo(model: SchemaPolicy, reference: SchemaPolicy,
              pairs: Sequence[PreferencePair], *, epochs: int = 20,
              batch_size: int = 32, learning_rate: float = 0.008,
              beta: float = 0.7, l2_to_reference: float = 4e-4,
              seed: int = 0) -> TrainingHistory:
    """DPO-style fitting on mined pairs, anchored to the frozen supervised model."""

    if not pairs:
        raise ValueError("DPO requires at least one preference pair")
    rng = np.random.default_rng(seed)
    optimizer = _Adam(model.weights.shape, learning_rate)
    losses: list[float] = []
    for _ in range(epochs):
        order = rng.permutation(len(pairs))
        for start in range(0, len(order), batch_size):
            indices = order[start : start + batch_size]
            gradient = np.zeros_like(model.weights)
            for index in indices:
                pair = pairs[int(index)]
                margin = float(pair.difference_features @ model.weights)
                delta = beta * (margin - pair.reference_margin)
                coefficient = -beta / (1.0 + math.exp(float(np.clip(delta, -40, 40))))
                gradient += coefficient * pair.difference_features
            gradient /= len(indices)
            gradient += l2_to_reference * (model.weights - reference.weights)
            optimizer.step(model.weights, gradient)
        losses.append(dpo_loss(model, pairs, beta))
    return TrainingHistory(losses, epochs, "DPO pairwise logistic on hard negatives")


def _nll_from_probability_rows(rows: Sequence[tuple[np.ndarray, int]]) -> float:
    return -float(
        np.mean([math.log(max(float(probabilities[target]), 1e-12))
                 for probabilities, target in rows])
    )


def fit_temperature(model: SchemaPolicy, encoded: Sequence[EncodedExample]) -> float:
    """Choose one validation NLL-minimizing temperature; argmax decisions are unchanged."""

    candidates = np.exp(np.linspace(math.log(0.25), math.log(4.0), 240))
    losses = []
    for temperature in candidates:
        rows = [
            (_softmax(model.scores(item.features) / temperature), item.target_index)
            for item in encoded
        ]
        losses.append(_nll_from_probability_rows(rows))
    model.temperature = float(candidates[int(np.argmin(losses))])
    return model.temperature


def fit_lexical_baseline(model: LexicalPolicy,
                         validation: Sequence[RoutingExample]) -> dict[str, float]:
    """Tune only the NO_TOOL bias and calibration temperature on validation NLL."""

    if not validation:
        raise ValueError("Lexical calibration requires validation examples")
    biases = np.linspace(0.0, 1.75, 141)
    temperatures = np.exp(np.linspace(math.log(0.25), math.log(4.0), 120))
    best = (float("inf"), model.no_tool_bias, model.temperature)
    for bias in biases:
        model.no_tool_bias = float(bias)
        raw = [model.scores_for(example) for example in validation]
        for temperature in temperatures:
            rows = [
                (_softmax(scores / temperature), example.target_index())
                for scores, example in zip(raw, validation)
            ]
            loss = _nll_from_probability_rows(rows)
            candidate = (loss, float(bias), float(temperature))
            if candidate < best:
                best = candidate
    _, model.no_tool_bias, model.temperature = best
    return {
        "no_tool_bias": model.no_tool_bias,
        "temperature": model.temperature,
        "validation_nll": best[0],
    }
