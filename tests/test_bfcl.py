import json
from pathlib import Path
import tempfile
import unittest

from tests.bfcl_fixture import write_fixture
from tooluse_lab.bfcl import (
    NO_TOOL_NAME,
    RoutingExample,
    ToolSchema,
    assert_split_integrity,
    dataset_fingerprint,
    load_bfcl,
    split_examples,
)


class BFCLDataTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.data = write_fixture(Path(self.temporary.name), per_category=40)

    def tearDown(self):
        self.temporary.cleanup()

    def test_strict_parser_preserves_native_menus_and_no_tool_labels(self):
        examples, provenance = load_bfcl(self.data, verify=False)
        self.assertEqual(len(examples), 120)
        multiple = next(row for row in examples if row.source_category == "multiple")
        irrelevant = next(row for row in examples if row.source_category == "irrelevance")
        self.assertEqual(len(multiple.candidates), 2)
        self.assertIn(multiple.target_name, multiple.candidate_names)
        self.assertEqual(irrelevant.target_name, NO_TOOL_NAME)
        self.assertNotIn(NO_TOOL_NAME, irrelevant.candidate_names)
        self.assertEqual(provenance["records"], 120)

    def test_group_split_is_reproducible_and_leakage_free(self):
        examples, _ = load_bfcl(self.data, verify=False)
        first = split_examples(examples, seed=19)
        second = split_examples(examples, seed=19)
        self.assertEqual(
            [row.task_id for row in first.test], [row.task_id for row in second.test]
        )
        self.assertTrue(first.audit["passed"])
        self.assertTrue(assert_split_integrity(first.as_dict())["passed"])
        split_groups = [
            {row.group_id for row in rows} for rows in first.as_dict().values()
        ]
        self.assertFalse(split_groups[0] & split_groups[1])
        self.assertFalse(split_groups[0] & split_groups[2])
        self.assertFalse(split_groups[1] & split_groups[2])

    def test_fingerprint_changes_when_query_changes(self):
        examples, _ = load_bfcl(self.data, verify=False)
        before = dataset_fingerprint(examples)
        path = self.data / "BFCL_v4_simple_python.json"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[0]["question"][0][0]["content"] += " changed"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        changed, _ = load_bfcl(self.data, verify=False)
        self.assertNotEqual(before, dataset_fingerprint(changed))

    def test_target_must_be_in_observed_menu(self):
        answer = self.data / "possible_answer" / "BFCL_v4_multiple.json"
        rows = [json.loads(line) for line in answer.read_text().splitlines()]
        rows[0]["ground_truth"] = [{"not_offered": {"value": ["x"]}}]
        answer.write_text("".join(json.dumps(row) + "\n" for row in rows))
        with self.assertRaisesRegex(ValueError, "is not offered"):
            load_bfcl(self.data, verify=False)

    def test_non_target_candidate_recurrence_is_audited_but_allowed(self):
        shared = ToolSchema("shared.lookup", "Shared distractor", {})
        left_target = ToolSchema("alpha.resolve", "Resolve alpha", {})
        right_target = ToolSchema("beta.resolve", "Resolve beta", {})
        left = RoutingExample(
            "left",
            "Resolve alpha",
            (shared, left_target),
            left_target.name,
            "multiple",
            "left-group",
        )
        right = RoutingExample(
            "right",
            "Resolve beta",
            (shared, right_target),
            right_target.name,
            "multiple",
            "right-group",
        )

        audit = assert_split_integrity({"train": (left,), "test": (right,)})

        self.assertTrue(audit["passed"])
        self.assertEqual(audit["pairs"][0]["split_family_overlap"], 0)
        self.assertEqual(audit["pairs"][0]["candidate_name_intersection"], 1)


if __name__ == "__main__":
    unittest.main()
