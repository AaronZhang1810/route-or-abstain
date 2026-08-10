import json
from pathlib import Path
import unittest

from tooluse_lab.experiment import reproducibility_record
from tooluse_lab.report import build_html, build_markdown


ROOT = Path(__file__).resolve().parents[1]


class CheckedPublicOutputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = json.loads((ROOT / "RESULTS.json").read_text(encoding="utf-8"))

    def test_public_reports_match_the_canonical_aggregate_result(self):
        self.assertEqual(
            (ROOT / "REPORT.md").read_text(encoding="utf-8"),
            build_markdown(self.result),
        )
        self.assertEqual(
            (ROOT / "docs" / "index.html").read_text(encoding="utf-8"),
            build_html(self.result),
        )

    def test_public_result_is_bound_to_current_executable_source(self):
        self.assertEqual(self.result["result_schema_version"], 1)
        self.assertEqual(self.result["reproducibility"], reproducibility_record(ROOT))

    def test_public_result_contains_only_aggregate_evidence(self):
        serialized = json.dumps(self.result, ensure_ascii=False)
        self.assertNotIn('"task_id":', serialized)
        self.assertNotIn('"predicted_action":', serialized)
        manifest = self.result["local_artifact_manifest"]["files"]
        self.assertEqual(
            set(manifest),
            {"models.npz", "predictions.csv", "preferences.jsonl", "split_manifest.jsonl"},
        )
        for contract in manifest.values():
            self.assertEqual(set(contract), {"bytes", "sha256"})
            self.assertGreater(contract["bytes"], 0)
            self.assertRegex(contract["sha256"], r"^[0-9a-f]{64}$")


if __name__ == "__main__":
    unittest.main()
