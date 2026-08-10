"""Small BFCL-shaped fixtures used only by offline tests."""

from __future__ import annotations

import json
from pathlib import Path


def _schema(name: str, topic: str) -> dict:
    return {
        "name": name,
        "description": f"Handle {topic} requests using the {topic} service.",
        "parameters": {
            "type": "dict",
            "properties": {
                "value": {"type": "string", "description": f"The {topic} value."}
            },
            "required": ["value"],
        },
    }


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def write_fixture(root: Path, *, per_category: int = 36) -> Path:
    simple, simple_answers = [], []
    multiple, multiple_answers = [], []
    irrelevant = []
    for index in range(per_category):
        topic = f"topic{index}"
        target = f"{topic}.resolve"
        simple.append(
            {
                "id": f"simple_python_{index}",
                "question": [[{"role": "user", "content": f"Resolve {topic} value item{index}."}]],
                "function": [_schema(target, topic)],
            }
        )
        simple_answers.append(
            {
                "id": f"simple_python_{index}",
                "ground_truth": [{target: {"value": [f"item{index}"]}}],
            }
        )

        correct_topic = f"choice{index}"
        correct = f"{correct_topic}.select"
        distractor = f"noise{index}.select"
        multiple.append(
            {
                "id": f"multiple_{index}",
                "question": [[{
                    "role": "user",
                    "content": f"Select {correct_topic} value option{index}.",
                }]],
                "function": [
                    _schema(distractor, f"noise{index}"),
                    _schema(correct, correct_topic),
                ],
            }
        )
        multiple_answers.append(
            {
                "id": f"multiple_{index}",
                "ground_truth": [{correct: {"value": [f"option{index}"]}}],
            }
        )

        irrelevant.append(
            {
                "id": f"irrelevance_{index}",
                "question": [[{
                    "role": "user",
                    "content": f"Explain unrelated subject{index} without a service.",
                }]],
                "function": [_schema(f"foreign{index}.lookup", f"foreign{index}")],
            }
        )
    _write_jsonl(root / "BFCL_v4_simple_python.json", simple)
    _write_jsonl(
        root / "possible_answer" / "BFCL_v4_simple_python.json", simple_answers
    )
    _write_jsonl(root / "BFCL_v4_multiple.json", multiple)
    _write_jsonl(root / "possible_answer" / "BFCL_v4_multiple.json", multiple_answers)
    _write_jsonl(root / "BFCL_v4_irrelevance.json", irrelevant)
    return root
