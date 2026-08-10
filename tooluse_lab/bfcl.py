"""Pinned Berkeley Function-Calling Leaderboard (BFCL) data pipeline.

The project uses three single-turn BFCL V4 categories:

* ``simple_python`` supplies positive examples with one offered function;
* ``multiple`` supplies positive examples with genuine 2--4 function menus;
* ``irrelevance`` supplies examples where none of the offered functions applies.

Raw benchmark rows are acquired on demand and never vendored in this repository.
The parser intentionally supports only the pinned, audited single-turn shapes so a
future upstream schema change fails loudly rather than silently changing results.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Iterable, Mapping, Sequence


BFCL_REPOSITORY = "https://github.com/ShishirPatil/gorilla"
BFCL_COMMIT = "6ea57973c7a6097fd7c5915698c54c17c5b1b6c8"
BFCL_LICENSE = "Apache-2.0"
BFCL_LICENSE_URL = f"{BFCL_REPOSITORY}/blob/{BFCL_COMMIT}/LICENSE"
BFCL_DATA_PREFIX = (
    "berkeley-function-call-leaderboard/bfcl_eval/data"
)


@dataclass(frozen=True)
class DataFile:
    relative_path: str
    size_bytes: int
    sha256: str
    records: int

    @property
    def url(self) -> str:
        return (
            "https://raw.githubusercontent.com/ShishirPatil/gorilla/"
            f"{BFCL_COMMIT}/{BFCL_DATA_PREFIX}/{self.relative_path}"
        )


DATA_FILES: tuple[DataFile, ...] = (
    DataFile(
        "BFCL_v4_simple_python.json",
        283_274,
        "82dd63ba502eb2520c6b5d1d9a5c4b590e03ff261565175561f6228a367d1991",
        400,
    ),
    DataFile(
        "possible_answer/BFCL_v4_simple_python.json",
        63_627,
        "90cd5bc653690ee8e459b5b3f3fc9458606f7f3fcbf795bb51b7dc581f8c86dc",
        400,
    ),
    DataFile(
        "BFCL_v4_multiple.json",
        316_583,
        "aef168155ebd74b7ac2401198b201343bc7d16d7a3d7e0d4e6d8ee82c6969b2a",
        200,
    ),
    DataFile(
        "possible_answer/BFCL_v4_multiple.json",
        32_254,
        "244e00ce9395df948bcafc7bee64e8f9c87ef70887587d83cae45b13699f3047",
        200,
    ),
    DataFile(
        "BFCL_v4_irrelevance.json",
        159_940,
        "2b6ed4c2e992cdcf5f1678a701851f944bef7550ee026ed1ddb89efed5be01a6",
        240,
    ),
)

NO_TOOL_NAME = "__NO_TOOL__"
NO_TOOL_DESCRIPTION = (
    "Choose no tool because none of the available function schemas can satisfy "
    "the user's request."
)


@dataclass(frozen=True)
class ToolSchema:
    """One function schema offered to the policy at inference time."""

    name: str
    description: str
    parameters: dict[str, Any]

    @property
    def is_no_tool(self) -> bool:
        return self.name == NO_TOOL_NAME

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


NO_TOOL_SCHEMA = ToolSchema(NO_TOOL_NAME, NO_TOOL_DESCRIPTION, {})


@dataclass(frozen=True)
class RoutingExample:
    """A query, its observed function menu, and the correct routing decision."""

    task_id: str
    query: str
    candidates: tuple[ToolSchema, ...]
    target_name: str
    source_category: str
    group_id: str
    expected_arguments: dict[str, Any] | None = None
    split: str = "unassigned"

    @property
    def is_no_tool(self) -> bool:
        return self.target_name == NO_TOOL_NAME

    @property
    def candidate_names(self) -> tuple[str, ...]:
        return tuple(schema.name for schema in self.candidates)

    def candidates_with_sentinel(self) -> tuple[ToolSchema, ...]:
        return self.candidates + (NO_TOOL_SCHEMA,)

    def target_index(self) -> int:
        names = [schema.name for schema in self.candidates_with_sentinel()]
        try:
            return names.index(self.target_name)
        except ValueError as exc:  # pragma: no cover - constructor validation catches this
            raise ValueError(f"Target {self.target_name!r} is not in the candidate menu") from exc

    def public_manifest_row(self) -> dict[str, Any]:
        """Return identifiers and shapes without redistributing query text."""

        return {
            "task_id": self.task_id,
            "source_category": self.source_category,
            "group_id": self.group_id,
            "split": self.split,
            "candidate_count": len(self.candidates),
            "target_is_no_tool": self.is_no_tool,
        }


@dataclass(frozen=True)
class DatasetSplits:
    train: tuple[RoutingExample, ...]
    validation: tuple[RoutingExample, ...]
    test: tuple[RoutingExample, ...]
    audit: dict[str, Any]

    def as_dict(self) -> dict[str, tuple[RoutingExample, ...]]:
        return {
            "train": self.train,
            "validation": self.validation,
            "test": self.test,
        }


_WORD_RE = re.compile(r"[a-z]+(?:[0-9]+)?", re.I)
_CAMEL_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_GENERIC_TOOL_WORDS = {
    "api",
    "calculate",
    "check",
    "compute",
    "create",
    "determine",
    "fetch",
    "find",
    "function",
    "generate",
    "get",
    "lookup",
    "query",
    "request",
    "retrieve",
    "return",
    "run",
    "search",
    "service",
    "tool",
}


def normalize_text(text: str) -> str:
    """Normalize surface forms for exact leakage checks, not model features."""

    text = _CAMEL_RE.sub(" ", text)
    tokens = _WORD_RE.findall(text.lower())
    return " ".join(tokens)


def function_family(name: str) -> str:
    """Create a conservative semantic-family key from a function name.

    Generic API verbs are removed and the first three remaining tokens are
    sorted. This groups obvious aliases such as ``calculate_triangle_area`` and
    ``triangle_area.calculate`` while avoiding any inspection of test labels.
    """

    tokens = [token for token in normalize_text(name).split() if token not in _GENERIC_TOOL_WORDS]
    if not tokens:
        tokens = normalize_text(name).split()
    return ".".join(sorted(tokens[:3])) or "unnamed"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing BFCL file: {path}. Run `python download_data.py --accept-license`."
        )
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSONL at {path}:{line_number}: {exc.msg}") from exc
        if not isinstance(value, dict):
            raise ValueError(f"Expected an object at {path}:{line_number}")
        rows.append(value)
    return rows


def verify_data_files(data_dir: str | Path, *, require_manifest: bool = False) -> dict[str, Any]:
    """Verify every pinned file before it is parsed or used for training."""

    root = Path(data_dir)
    verified: list[dict[str, Any]] = []
    for spec in DATA_FILES:
        path = root / spec.relative_path
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing BFCL file: {path}. Run `python download_data.py --accept-license`."
            )
        payload = path.read_bytes()
        digest = hashlib.sha256(payload).hexdigest()
        if len(payload) != spec.size_bytes or digest != spec.sha256:
            raise ValueError(
                f"BFCL integrity check failed for {path}: got {len(payload)} bytes / "
                f"{digest}; expected {spec.size_bytes} bytes / {spec.sha256}."
            )
        records = sum(bool(line.strip()) for line in payload.decode("utf-8").splitlines())
        if records != spec.records:
            raise ValueError(
                f"BFCL record-count check failed for {path}: {records} != {spec.records}."
            )
        verified.append(
            {
                "relative_path": spec.relative_path,
                "size_bytes": spec.size_bytes,
                "sha256": spec.sha256,
                "records": records,
            }
        )
    manifest_path = root / ".download-manifest.json"
    if require_manifest and not manifest_path.is_file():
        raise FileNotFoundError(f"Missing acquisition manifest: {manifest_path}")
    return {
        "dataset": "Berkeley Function-Calling Leaderboard V4",
        "repository": BFCL_REPOSITORY,
        "commit": BFCL_COMMIT,
        "license": BFCL_LICENSE,
        "files": verified,
    }


def _parse_question(value: Any, task_id: str) -> str:
    if not isinstance(value, list) or len(value) != 1 or not isinstance(value[0], list):
        raise ValueError(f"{task_id}: expected one single-turn BFCL conversation")
    user_messages = [
        message.get("content")
        for message in value[0]
        if isinstance(message, Mapping) and message.get("role") == "user"
    ]
    if len(user_messages) != 1 or not isinstance(user_messages[0], str):
        raise ValueError(f"{task_id}: expected exactly one textual user message")
    query = user_messages[0].strip()
    if not query:
        raise ValueError(f"{task_id}: user query is empty")
    return query


def _parse_schema(value: Any, task_id: str) -> ToolSchema:
    if not isinstance(value, Mapping):
        raise ValueError(f"{task_id}: function schema must be an object")
    name, description, parameters = (
        value.get("name"),
        value.get("description", ""),
        value.get("parameters"),
    )
    if not isinstance(name, str) or not name.strip() or name == NO_TOOL_NAME:
        raise ValueError(f"{task_id}: function name is invalid")
    if not isinstance(description, str) or not isinstance(parameters, Mapping):
        raise ValueError(f"{task_id}: malformed description or parameters for {name!r}")
    return ToolSchema(name.strip(), description.strip(), dict(parameters))


def _answer_map(rows: Iterable[dict[str, Any]], category: str) -> dict[str, tuple[str, dict[str, Any]]]:
    answers: dict[str, tuple[str, dict[str, Any]]] = {}
    for row in rows:
        task_id = row.get("id")
        truth = row.get("ground_truth")
        if not isinstance(task_id, str) or not isinstance(truth, list) or len(truth) != 1:
            raise ValueError(f"{category}: malformed answer row {task_id!r}")
        call = truth[0]
        if not isinstance(call, Mapping) or len(call) != 1:
            raise ValueError(f"{task_id}: routing track expects exactly one target function")
        target_name, arguments = next(iter(call.items()))
        if not isinstance(target_name, str) or not isinstance(arguments, Mapping):
            raise ValueError(f"{task_id}: malformed ground-truth call")
        if task_id in answers:
            raise ValueError(f"{category}: duplicate answer id {task_id}")
        answers[task_id] = (target_name, dict(arguments))
    return answers


def _component_group_ids(rows: Sequence[dict[str, Any]]) -> dict[str, str]:
    """Union records sharing a query or a split-defining label-bearing family.

    Positive records connect on the target function family. Irrelevance records
    connect on every offered family because ``NO_TOOL`` is their label. Non-target
    candidates in positive multi-tool menus are deliberately not split keys and
    may therefore recur across partitions.
    """

    parents = list(range(len(rows)))

    def find(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def union(left: int, right: int) -> None:
        a, b = find(left), find(right)
        if a != b:
            parents[max(a, b)] = min(a, b)

    seen_queries: dict[str, int] = {}
    seen_families: dict[str, int] = {}
    for index, row in enumerate(rows):
        query_key = normalize_text(str(row["query"]))
        if query_key in seen_queries:
            union(index, seen_queries[query_key])
        else:
            seen_queries[query_key] = index
        # Positive target families are label-bearing and must never cross splits.
        # For irrelevance records, use the offered schema family as the group key.
        target = str(row["target_name"])
        family_names = (
            [target]
            if target != NO_TOOL_NAME
            else [schema.name for schema in row["candidates"]]
        )
        for name in family_names:
            family = function_family(name)
            if family in seen_families:
                union(index, seen_families[family])
            else:
                seen_families[family] = index

    members: dict[int, list[str]] = {}
    for index, row in enumerate(rows):
        members.setdefault(find(index), []).append(str(row["task_id"]))
    component_ids = {
        root: hashlib.sha256("\n".join(sorted(task_ids)).encode("utf-8")).hexdigest()[:16]
        for root, task_ids in members.items()
    }
    return {str(row["task_id"]): component_ids[find(index)] for index, row in enumerate(rows)}


def load_bfcl(data_dir: str | Path, *, verify: bool = True) -> tuple[list[RoutingExample], dict[str, Any]]:
    """Load and strictly validate the pinned BFCL-derived routing corpus."""

    root = Path(data_dir)
    provenance = verify_data_files(root) if verify else {
        "dataset": "BFCL-compatible fixture",
        "commit": "fixture",
        "license": "test fixture",
    }
    specs = (
        (
            "simple_python",
            root / "BFCL_v4_simple_python.json",
            root / "possible_answer/BFCL_v4_simple_python.json",
        ),
        (
            "multiple",
            root / "BFCL_v4_multiple.json",
            root / "possible_answer/BFCL_v4_multiple.json",
        ),
    )
    raw: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for category, question_path, answer_path in specs:
        questions = _read_jsonl(question_path)
        answers = _answer_map(_read_jsonl(answer_path), category)
        question_ids: set[str] = set()
        for row in questions:
            task_id = row.get("id")
            functions = row.get("function")
            if not isinstance(task_id, str) or task_id in seen_ids:
                raise ValueError(f"{category}: missing or duplicate id {task_id!r}")
            if not isinstance(functions, list) or not functions:
                raise ValueError(f"{task_id}: positive record needs at least one candidate")
            candidates = tuple(_parse_schema(value, task_id) for value in functions)
            names = [schema.name for schema in candidates]
            if len(names) != len(set(names)):
                raise ValueError(f"{task_id}: duplicate candidate function names")
            if task_id not in answers:
                raise ValueError(f"{task_id}: missing ground truth")
            target_name, arguments = answers[task_id]
            if target_name not in names:
                raise ValueError(f"{task_id}: target {target_name!r} is not offered")
            raw.append(
                {
                    "task_id": task_id,
                    "query": _parse_question(row.get("question"), task_id),
                    "candidates": candidates,
                    "target_name": target_name,
                    "source_category": category,
                    "expected_arguments": arguments,
                }
            )
            seen_ids.add(task_id)
            question_ids.add(task_id)
        extra = set(answers) - question_ids
        if extra:
            raise ValueError(f"{category}: {len(extra)} answer ids have no question row")

    for row in _read_jsonl(root / "BFCL_v4_irrelevance.json"):
        task_id = row.get("id")
        functions = row.get("function")
        if not isinstance(task_id, str) or task_id in seen_ids:
            raise ValueError(f"irrelevance: missing or duplicate id {task_id!r}")
        if not isinstance(functions, list) or not functions:
            raise ValueError(f"{task_id}: irrelevance record needs an observed candidate")
        candidates = tuple(_parse_schema(value, task_id) for value in functions)
        names = [schema.name for schema in candidates]
        if len(names) != len(set(names)):
            raise ValueError(f"{task_id}: duplicate candidate function names")
        raw.append(
            {
                "task_id": task_id,
                "query": _parse_question(row.get("question"), task_id),
                "candidates": candidates,
                "target_name": NO_TOOL_NAME,
                "source_category": "irrelevance",
                "expected_arguments": None,
            }
        )
        seen_ids.add(task_id)

    groups = _component_group_ids(raw)
    examples = [RoutingExample(**row, group_id=groups[row["task_id"]]) for row in raw]
    provenance = dict(provenance)
    provenance.update(
        {
            "records": len(examples),
            "categories": {
                category: sum(example.source_category == category for example in examples)
                for category in ("simple_python", "multiple", "irrelevance")
            },
            "native_candidate_count": {
                "minimum": min(len(example.candidates) for example in examples),
                "maximum": max(len(example.candidates) for example in examples),
                "mean": sum(len(example.candidates) for example in examples) / len(examples),
            },
            # ``semantic_groups`` is retained for artifact compatibility. These
            # are constructed split groups, not a claim of complete semantic
            # equivalence or unseen-tool isolation.
            "semantic_groups": len({example.group_id for example in examples}),
            "split_groups": len({example.group_id for example in examples}),
            "grouping_contract": (
                "Normalized-query and label-bearing function-family connections; "
                "positive non-target candidates are not grouping keys."
            ),
        }
    )
    return examples, provenance


def _split_for_group(group_id: str, seed: int) -> str:
    digest = hashlib.blake2b(f"{seed}|{group_id}".encode("utf-8"), digest_size=8).digest()
    draw = int.from_bytes(digest, "big") / 2**64
    if draw < 0.65:
        return "train"
    if draw < 0.80:
        return "validation"
    return "test"


def split_examples(examples: Sequence[RoutingExample], *, seed: int = 20260808) -> DatasetSplits:
    """Assign constructed query/label-family groups to a deterministic split."""

    if not examples:
        raise ValueError("Cannot split an empty BFCL corpus")
    assigned = [replace(example, split=_split_for_group(example.group_id, seed)) for example in examples]
    by_split = {
        name: tuple(example for example in assigned if example.split == name)
        for name in ("train", "validation", "test")
    }
    if any(not rows for rows in by_split.values()):
        raise ValueError("Deterministic split produced an empty partition; choose another seed")
    audit = assert_split_integrity(by_split)
    return DatasetSplits(
        train=by_split["train"],
        validation=by_split["validation"],
        test=by_split["test"],
        audit=audit,
    )


def assert_split_integrity(groups: Mapping[str, Sequence[RoutingExample]]) -> dict[str, Any]:
    """Prove that IDs, normalized queries, and constructed groups are disjoint."""

    def split_family_keys(examples: Sequence[RoutingExample]) -> set[str]:
        keys: set[str] = set()
        for example in examples:
            if example.target_name != NO_TOOL_NAME:
                keys.add(function_family(example.target_name))
            else:
                keys.update(function_family(schema.name) for schema in example.candidates)
        return keys

    names = list(groups)
    pairs: list[dict[str, Any]] = []
    for index, left_name in enumerate(names):
        for right_name in names[index + 1 :]:
            left, right = groups[left_name], groups[right_name]
            row = {
                "left": left_name,
                "right": right_name,
                "task_id_overlap": len(
                    {example.task_id for example in left}
                    & {example.task_id for example in right}
                ),
                "normalized_query_overlap": len(
                    {normalize_text(example.query) for example in left}
                    & {normalize_text(example.query) for example in right}
                ),
                "semantic_group_overlap": len(
                    {example.group_id for example in left}
                    & {example.group_id for example in right}
                ),
                "split_family_overlap": len(
                    split_family_keys(left) & split_family_keys(right)
                ),
                # This diagnostic is allowed to be nonzero: non-target candidates
                # in positive menus are not split keys. Reporting the intersection
                # prevents the split from being mistaken for unseen-tool evaluation.
                "candidate_name_intersection": len(
                    {schema.name for example in left for schema in example.candidates}
                    & {schema.name for example in right for schema in example.candidates}
                ),
            }
            pairs.append(row)
            if any(value for key, value in row.items() if key.endswith("_overlap")):
                raise AssertionError(f"BFCL split leakage detected: {json.dumps(row)}")
    return {
        "passed": True,
        "pairs": pairs,
        "contract": (
            "No task ID, normalized query, or constructed split-group ID crosses partitions. "
            "Split groups connect label-bearing target families for positive records and "
            "offered families for irrelevance records; non-target candidate schemas may recur."
        ),
    }


def dataset_fingerprint(examples: Sequence[RoutingExample]) -> str:
    """Content fingerprint used to bind reports to the exact parsed corpus."""

    digest = hashlib.sha256()
    for example in sorted(examples, key=lambda item: item.task_id):
        value = {
            "task_id": example.task_id,
            "query": example.query,
            "candidates": [schema.to_dict() for schema in example.candidates],
            "target_name": example.target_name,
            "source_category": example.source_category,
            "group_id": example.group_id,
        }
        digest.update(json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()
