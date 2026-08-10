"""Reproducible BFCL schema-routing objective laboratory."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import platform
import sys
from typing import Any, Sequence
import zipfile

import numpy as np

from .bfcl import (
    NO_TOOL_NAME,
    RoutingExample,
    ToolSchema,
    assert_split_integrity,
    dataset_fingerprint,
    load_bfcl,
    split_examples,
)
from .routing_evaluation import (
    exact_mcnemar,
    paired_cluster_bootstrap,
    predict_lexical,
    predict_schema,
    risk_coverage,
    summarize,
    write_predictions_csv,
)
from .report import build_public_reports, build_report
from .schema_policy import (
    LexicalPolicy,
    SchemaPairVectorizer,
    SchemaPolicy,
    conditional_cross_entropy,
    encode_examples,
    fit_lexical_baseline,
    fit_temperature,
    mine_hard_preferences,
    train_dpo,
    train_sft,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = ROOT / "data" / "bfcl"
STAGES = ("lexical", "sft", "dpo")
RESULT_SCHEMA_VERSION = 1
REPRODUCIBILITY_FILES = (
    "download_data.py",
    "pyproject.toml",
    "requirements-lock.txt",
    "run_demo.py",
    "tooluse_lab/__init__.py",
    "tooluse_lab/bfcl.py",
    "tooluse_lab/experiment.py",
    "tooluse_lab/report.py",
    "tooluse_lab/routing_evaluation.py",
    "tooluse_lab/schema_policy.py",
)
MAX_METADATA_BYTES = 2 * 1024 * 1024
MAX_MODEL_ARCHIVE_BYTES = 2 * 1024 * 1024
MAX_FEATURE_DIMENSION = 1_000_000
MODEL_ARRAY_NAMES = {
    "sft_weights",
    "sft_temperature",
    "dpo_weights",
    "dpo_temperature",
    "lexical_no_tool_bias",
    "lexical_temperature",
}


def _validate_npz_envelope(path: Path, dimension: int) -> None:
    """Reject hostile ZIP structure before NumPy allocates or decompresses arrays."""

    expected = {f"{name}.npy" for name in MODEL_ARRAY_NAMES}
    vector_members = {"sft_weights.npy", "dpo_weights.npy"}
    maximum_total = 2 * dimension * np.dtype("float64").itemsize + 6 * 4096
    try:
        with zipfile.ZipFile(path) as archive:
            infos = archive.infolist()
            names = [info.filename for info in infos]
            if len(names) != len(set(names)) or set(names) != expected:
                raise ValueError("model archive has an unexpected ZIP member manifest")
            total = 0
            for info in infos:
                if info.flag_bits & 0x1:
                    raise ValueError("model archive must not contain encrypted members")
                maximum = dimension * np.dtype("float64").itemsize + 4096
                if info.filename not in vector_members:
                    maximum = 4096
                if info.file_size <= 0 or info.file_size > maximum:
                    raise ValueError("model archive exceeds its uncompressed size boundary")
                total += info.file_size
            if total > maximum_total:
                raise ValueError("model archive exceeds its total uncompressed size boundary")
    except (OSError, zipfile.BadZipFile) as exc:
        raise ValueError("model archive is not a valid NPZ container") from exc


def _hash_draw(value: str, seed: int) -> float:
    digest = hashlib.blake2b(f"{seed}|{value}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") / 2**64


def partition_post_training(
    train: Sequence[RoutingExample], *, seed: int
) -> tuple[tuple[RoutingExample, ...], tuple[RoutingExample, ...], dict[str, Any]]:
    """Reserve complete training groups for preference refinement.

    This partition happens strictly inside the outer training split. Supervised-MLE
    and preference records are group-disjoint; validation and test remain untouched.
    """

    preference_groups = {
        example.group_id
        for example in train
        if _hash_draw(example.group_id, seed + 17) >= 0.75
    }
    sft = tuple(example for example in train if example.group_id not in preference_groups)
    preference = tuple(example for example in train if example.group_id in preference_groups)
    if not sft or not preference:
        raise ValueError("Inner supervised/preference partition produced an empty subset")
    integrity = assert_split_integrity({"sft": sft, "preference": preference})
    return sft, preference, {
        "sft_n": len(sft),
        "preference_n": len(preference),
        "sft_groups": len({example.group_id for example in sft}),
        "preference_groups": len({example.group_id for example in preference}),
        "target_preference_group_fraction": 0.25,
        "integrity": integrity,
    }


def _accuracy(model: SchemaPolicy, encoded) -> float:
    return float(
        np.mean(
            [
                int(np.argmax(model.scores(item.features))) == item.target_index
                for item in encoded
            ]
        )
    )


def select_conservative_dpo_blend(
    reference: SchemaPolicy,
    candidate: SchemaPolicy,
    validation_encoded,
    *,
    alphas: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0),
) -> tuple[SchemaPolicy, dict[str, Any]]:
    """Choose a validation-only interpolation, with exact rollback available."""

    trials = []
    delta = candidate.weights - reference.weights
    for alpha in alphas:
        if not 0 <= alpha <= 1:
            raise ValueError("DPO blend alphas must be in [0, 1]")
        model = reference.clone()
        model.weights = reference.weights + float(alpha) * delta
        trials.append(
            {
                "alpha": float(alpha),
                "exact_routing_accuracy": _accuracy(model, validation_encoded),
                "negative_log_likelihood": conditional_cross_entropy(model, validation_encoded),
            }
        )
    # Accuracy is primary; NLL breaks ties; smaller alpha wins exact ties.
    selected = min(
        trials,
        key=lambda row: (
            -row["exact_routing_accuracy"],
            row["negative_log_likelihood"],
            row["alpha"],
        ),
    )
    model = reference.clone()
    model.weights = reference.weights + selected["alpha"] * delta
    return model, {
        "selection_split": "validation",
        "primary": "exact routing accuracy",
        "tie_break": "conditional NLL, then smaller alpha",
        "alpha_grid": [float(value) for value in alphas],
        "trials": trials,
        "selected_alpha": selected["alpha"],
        "rollback_available": True,
    }


def _category_counts(examples: Sequence[RoutingExample]) -> dict[str, int]:
    return {
        category: sum(example.source_category == category for example in examples)
        for category in ("simple_python", "multiple", "irrelevance")
    }


def _failure_summary(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    failures = [row for row in rows if not row["action_correct"]]
    return {
        "failures": len(failures),
        "unnecessary_tool": sum(row["unnecessary_tool"] for row in failures),
        "missed_tool": sum(row["missed_tool"] for row in failures),
        "wrong_tool": sum(
            row["tool_task"]
            and row["predicted_action"] != NO_TOOL_NAME
            and not row["action_correct"]
            for row in failures
        ),
        "by_category": {
            category: sum(row["source_category"] == category for row in failures)
            for category in ("simple_python", "multiple", "irrelevance")
        },
    }


def _config_hash(config: dict[str, Any]) -> str:
    encoded = json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def reproducibility_record(source_root: str | Path = ROOT) -> dict[str, Any]:
    """Bind a benchmark result to the executable source and runtime lock.

    The digest deliberately excludes generated reports and artifacts, which would
    otherwise make the record self-referential. Paths and bytes are length-framed
    so different file boundaries cannot produce the same concatenation.
    """

    root = Path(source_root)
    digest = hashlib.sha256()
    for relative in REPRODUCIBILITY_FILES:
        path = root / relative
        if not path.is_file():
            raise FileNotFoundError(f"reproducibility source is missing: {relative}")
        raw = path.read_bytes()
        name = relative.encode("utf-8")
        digest.update(len(name).to_bytes(4, "big"))
        digest.update(name)
        digest.update(len(raw).to_bytes(8, "big"))
        digest.update(raw)
    return {
        "source_tree_sha256": digest.hexdigest(),
        "runtime_lock_sha256": _sha256_file(root / "requirements-lock.txt"),
        "source_files": list(REPRODUCIBILITY_FILES),
    }


def run_experiment(
    output_dir: str | Path,
    seed: int = 20260808,
    bootstrap_reps: int = 2000,
    *,
    data_dir: str | Path = DEFAULT_DATA_DIR,
    report_root: str | Path = ROOT,
) -> dict[str, Any]:
    """Train/evaluate the CPU routing policy and persist auditable local artifacts."""

    if bootstrap_reps < 100:
        raise ValueError("Use at least 100 bootstrap repetitions")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    examples, provenance = load_bfcl(data_dir, verify=True)
    outer = split_examples(examples, seed=seed)
    sft_examples, preference_examples, inner_audit = partition_post_training(
        outer.train, seed=seed
    )

    vectorizer = SchemaPairVectorizer(4096)
    encoded_sft = encode_examples(sft_examples, vectorizer)
    encoded_preference = encode_examples(preference_examples, vectorizer)
    encoded_validation = encode_examples(outer.validation, vectorizer)
    encoded_test = encode_examples(outer.test, vectorizer)

    lexical = LexicalPolicy()
    lexical_fit = fit_lexical_baseline(lexical, outer.validation)

    sft = SchemaPolicy(vectorizer.dimension, seed=seed)
    sft_history = train_sft(
        sft,
        encoded_sft,
        epochs=36,
        batch_size=32,
        learning_rate=0.025,
        l2=2e-4,
        seed=seed + 11,
    )
    fit_temperature(sft, encoded_validation)

    reference = sft.clone()
    preferences = mine_hard_preferences(reference, encoded_preference)
    raw_dpo = reference.clone()
    dpo_history = train_dpo(
        raw_dpo,
        reference,
        preferences,
        epochs=20,
        batch_size=32,
        learning_rate=0.008,
        beta=0.7,
        l2_to_reference=4e-4,
        seed=seed + 23,
    )
    dpo, dpo_guard = select_conservative_dpo_blend(
        reference, raw_dpo, encoded_validation
    )
    fit_temperature(dpo, encoded_validation)

    rows = {
        "lexical": predict_lexical(lexical, outer.test),
        "sft": predict_schema(sft, encoded_test),
        "dpo": predict_schema(dpo, encoded_test),
    }
    metrics = {stage: summarize(stage_rows) for stage, stage_rows in rows.items()}
    for stage in STAGES:
        metrics[stage]["risk_coverage"] = risk_coverage(rows[stage])

    comparisons = {
        "lexical_to_sft": paired_cluster_bootstrap(
            rows["lexical"], rows["sft"], repetitions=bootstrap_reps, seed=seed + 50
        ),
        "sft_to_dpo": paired_cluster_bootstrap(
            rows["sft"], rows["dpo"], repetitions=bootstrap_reps, seed=seed + 51
        ),
        "mcnemar_sft_to_dpo": exact_mcnemar(rows["sft"], rows["dpo"]),
    }

    # Post-hoc feature-dependence diagnostics use development-test labels only for
    # reporting, never for fitting or model selection.
    ablation_rows = {
        "full_schema": rows["dpo"],
        "without_parameter_text": predict_schema(
            dpo,
            encode_examples(outer.test, vectorizer, include_parameters=False),
        ),
        "function_name_only": predict_schema(
            dpo,
            encode_examples(
                outer.test,
                vectorizer,
                include_description=False,
                include_parameters=False,
            ),
        ),
    }
    ablations = {
        name: summarize(stage_rows)["exact_decision_accuracy"]
        for name, stage_rows in ablation_rows.items()
    }

    config = {
        "seed": seed,
        "bootstrap_repetitions": bootstrap_reps,
        "feature_dimension": vectorizer.dimension,
        "outer_split": (
            "constructed normalized-query/label-family groups; deterministic 65/15/20 hash; "
            "non-target candidate schemas may recur"
        ),
        "inner_training_partition": "75% supervised-MLE / 25% preference groups in outer train",
        "sft": {
            "epochs": 36,
            "batch_size": 32,
            "learning_rate": 0.025,
            "l2": 2e-4,
        },
        "dpo": {
            "epochs": 20,
            "batch_size": 32,
            "learning_rate": 0.008,
            "beta": 0.7,
            "l2_to_reference": 4e-4,
            "blend_grid": [0.0, 0.25, 0.5, 0.75, 1.0],
        },
        "calibration": "validation conditional NLL temperature scaling",
        "primary_metric": "held-out exact routing accuracy (tool name or NO_TOOL)",
    }
    result: dict[str, Any] = {
        "result_schema_version": RESULT_SCHEMA_VERSION,
        "title": "Schema-Conditioned Small-Model Tool Routing on BFCL V4",
        "scope": (
            "Tool-name selection and relevance detection over observed BFCL schemas; "
            "not argument generation, API execution, or an official BFCL leaderboard score."
        ),
        "config": config | {"config_sha256": _config_hash(config)},
        "reproducibility": reproducibility_record(ROOT),
        "runtime": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
        "model": {
            "type": "schema-conditioned conditional-logit router",
            "parameters": dpo.n_parameters,
            "initialization": "random; no pretrained checkpoint",
            "stage_key_note": (
                "The internal 'sft' key denotes supervised conditional-MLE fitting with "
                "the SFT cross-entropy objective, not fine-tuning a pretrained model."
            ),
            "decision_rule": "argmax over observed schemas plus learned NO_TOOL sentinel",
            "temperatures": {
                "lexical": lexical.temperature,
                "sft": sft.temperature,
                "dpo": dpo.temperature,
            },
        },
        "data": {
            "provenance": provenance,
            "dataset_fingerprint_sha256": dataset_fingerprint(examples),
            "total_n": len(examples),
            "outer_split": {
                name: {
                    "n": len(split),
                    "groups": len({example.group_id for example in split}),
                    "categories": _category_counts(split),
                }
                for name, split in outer.as_dict().items()
            },
            "post_training_partition": inner_audit,
            "leakage": outer.audit,
            "candidate_policy": (
                "Use only each BFCL row's native function menu and append one NO_TOOL sentinel; "
                "no synthetic distractors."
            ),
        },
        "training": {
            "sft_loss": sft_history.losses,
            "dpo_loss": dpo_history.losses,
            "preferences": {
                "n": len(preferences),
                "construction": (
                    "For each group-held-out preference record, pair the gold decision "
                    "with the frozen supervised-MLE model's highest-scoring observed rejection."
                ),
            },
            "lexical_validation_fit": lexical_fit,
            "dpo_guard": dpo_guard,
        },
        "metrics": metrics,
        "comparison": comparisons,
        "ablations": ablations,
        "failure_summary": {stage: _failure_summary(rows[stage]) for stage in STAGES},
        "limitations": [
            "The fast track is a random-init 4,097-parameter router, not a pretrained LM.",
            "The primary endpoint covers tool-name selection/NO_TOOL only; arguments are not generated.",
            "This is a BFCL-derived group split, not a score comparable to the official leaderboard.",
            "BFCL rows are benchmark interactions, not online production traffic.",
            "DPO-style pairs are deterministically constructed from gold routing labels and "
            "supervised-model hard negatives, not human preferences.",
            "Non-target candidate tool families may recur across splits; this is not unseen-tool evaluation.",
        ],
    }

    (output / "split_manifest.jsonl").write_text(
        "".join(
            json.dumps(example.public_manifest_row(), sort_keys=True) + "\n"
            for split in outer.as_dict().values()
            for example in split
        ),
        encoding="utf-8",
    )
    (output / "preferences.jsonl").write_text(
        "".join(
            json.dumps(
                {
                    "task_id": pair.task_id,
                    "group_id": pair.group_id,
                    "source_category": pair.source_category,
                    "chosen_name": pair.chosen_name,
                    "rejected_name": pair.rejected_name,
                },
                sort_keys=True,
            )
            + "\n"
            for pair in preferences
        ),
        encoding="utf-8",
    )
    write_predictions_csv(output / "predictions.csv", rows)
    np.savez_compressed(
        output / "models.npz",
        sft_weights=sft.weights,
        sft_temperature=np.asarray(sft.temperature),
        dpo_weights=dpo.weights,
        dpo_temperature=np.asarray(dpo.temperature),
        lexical_no_tool_bias=np.asarray(lexical.no_tool_bias),
        lexical_temperature=np.asarray(lexical.temperature),
    )
    local_files = (
        "models.npz",
        "predictions.csv",
        "preferences.jsonl",
        "split_manifest.jsonl",
    )
    result["local_artifact_manifest"] = {
        "privacy": "local-only; hashes are public, row-level contents and model state are not",
        "files": {
            name: {
                "bytes": (output / name).stat().st_size,
                "sha256": _sha256_file(output / name),
            }
            for name in local_files
        },
    }
    (output / "experiment.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    public_root = Path(report_root)
    public_root.mkdir(parents=True, exist_ok=True)
    (public_root / "RESULTS.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    build_report(result, output / "report.html")
    build_public_reports(result, report_root)
    return result


def load_artifacts(output_dir: str | Path):
    output = Path(output_dir)
    metadata_path = output / "experiment.json"
    model_path = output / "models.npz"
    for path, maximum in (
        (metadata_path, MAX_METADATA_BYTES),
        (model_path, MAX_MODEL_ARCHIVE_BYTES),
    ):
        if not path.is_file():
            raise ValueError(f"required artifact is missing: {path.name}")
        size = path.stat().st_size
        if size <= 0 or size > maximum:
            raise ValueError(f"artifact size is outside the accepted boundary: {path.name}")
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("experiment metadata is not valid UTF-8 JSON") from exc
    if not isinstance(metadata, dict) or metadata.get("result_schema_version") != RESULT_SCHEMA_VERSION:
        raise ValueError("unsupported or missing experiment result schema")
    artifact_manifest = metadata.get("local_artifact_manifest")
    if not isinstance(artifact_manifest, dict) or not isinstance(artifact_manifest.get("files"), dict):
        raise ValueError("experiment metadata is missing its local artifact manifest")
    model_contract = artifact_manifest["files"].get("models.npz")
    if not isinstance(model_contract, dict):
        raise ValueError("experiment metadata is missing the model archive contract")
    expected_model_bytes = model_contract.get("bytes")
    expected_model_sha256 = model_contract.get("sha256")
    if (
        not isinstance(expected_model_bytes, int)
        or isinstance(expected_model_bytes, bool)
        or expected_model_bytes != model_path.stat().st_size
        or not isinstance(expected_model_sha256, str)
        or len(expected_model_sha256) != 64
        or _sha256_file(model_path) != expected_model_sha256
    ):
        raise ValueError("model archive does not match the recorded size and SHA-256")
    config = metadata.get("config")
    if not isinstance(config, dict):
        raise ValueError("experiment metadata is missing its configuration")
    dimension = config.get("feature_dimension")
    if not isinstance(dimension, int) or isinstance(dimension, bool):
        raise ValueError("feature dimension must be an integer")
    if not 512 <= dimension <= MAX_FEATURE_DIMENSION:
        raise ValueError("feature dimension is outside the accepted boundary")

    _validate_npz_envelope(model_path, dimension)

    try:
        with np.load(model_path, allow_pickle=False) as archive:
            if set(archive.files) != MODEL_ARRAY_NAMES:
                raise ValueError("model archive has an unexpected array manifest")
            loaded = {name: np.asarray(archive[name]).copy() for name in MODEL_ARRAY_NAMES}
    except (OSError, ValueError) as exc:
        if isinstance(exc, ValueError) and str(exc).startswith("model archive"):
            raise
        raise ValueError("model archive is invalid or unsupported") from exc

    expected_shapes = {
        "sft_weights": (dimension,),
        "sft_temperature": (),
        "dpo_weights": (dimension,),
        "dpo_temperature": (),
        "lexical_no_tool_bias": (),
        "lexical_temperature": (),
    }
    for name, value in loaded.items():
        if value.shape != expected_shapes[name]:
            raise ValueError(f"model array has an invalid shape: {name}")
        if value.dtype != np.dtype("float64") or not np.all(np.isfinite(value)):
            raise ValueError(f"model array must contain finite float64 values: {name}")
    if float(loaded["sft_temperature"]) <= 0 or float(loaded["dpo_temperature"]) <= 0:
        raise ValueError("schema-policy temperatures must be positive")
    if float(loaded["lexical_temperature"]) <= 0:
        raise ValueError("lexical-policy temperature must be positive")

    vectorizer = SchemaPairVectorizer(dimension)
    lexical = LexicalPolicy(float(loaded["lexical_no_tool_bias"]))
    lexical.temperature = float(loaded["lexical_temperature"])
    models: dict[str, Any] = {"lexical": lexical}
    for stage in ("sft", "dpo"):
        model = SchemaPolicy(vectorizer.dimension)
        model.weights = loaded[f"{stage}_weights"]
        model.temperature = float(loaded[f"{stage}_temperature"])
        models[stage] = model
    return metadata, vectorizer, models


def predict_prompt(
    prompt: str,
    candidates: Sequence[ToolSchema],
    stage: str,
    vectorizer: SchemaPairVectorizer,
    model: LexicalPolicy | SchemaPolicy,
) -> dict[str, Any]:
    """Rank a caller-supplied schema menu; never execute arbitrary functions."""

    if not prompt.strip():
        raise ValueError("prompt must not be empty")
    if not candidates:
        raise ValueError("at least one candidate schema is required")
    names = [schema.name for schema in candidates]
    if len(names) != len(set(names)) or NO_TOOL_NAME in names:
        raise ValueError("candidate names must be unique and must not use the reserved sentinel")
    example = RoutingExample(
        task_id="interactive",
        query=prompt,
        candidates=tuple(candidates),
        target_name=NO_TOOL_NAME,
        source_category="interactive",
        group_id="interactive",
    )
    if isinstance(model, LexicalPolicy):
        probabilities = model.probabilities_for(example)
    else:
        features = vectorizer.transform_example(example)
        probabilities = model.probabilities(features)
    decision_names = [schema.name for schema in example.candidates_with_sentinel()]
    order = sorted(
        range(len(decision_names)),
        key=lambda index: (-float(probabilities[index]), decision_names[index]),
    )
    return {
        "stage": stage,
        "selected_action": decision_names[order[0]],
        "confidence": float(probabilities[order[0]]),
        "ranking": [
            {"action": decision_names[index], "probability": float(probabilities[index])}
            for index in order
        ],
        "execution": "not performed; this demo is a safe schema router",
    }
