import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from tests.bfcl_fixture import write_fixture
from tooluse_lab.bfcl import load_bfcl, split_examples
from tooluse_lab.experiment import load_artifacts, predict_prompt, run_experiment


class EndToEndExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        cls.data = write_fixture(cls.root / "data", per_category=36)
        cls.artifacts = cls.root / "artifacts"
        real_loader = load_bfcl

        def fixture_loader(path, verify=True):
            return real_loader(path, verify=False)

        with patch("tooluse_lab.experiment.load_bfcl", side_effect=fixture_loader):
            cls.result = run_experiment(
                cls.artifacts,
                seed=20260808,
                bootstrap_reps=100,
                data_dir=cls.data,
                report_root=cls.root,
            )

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_report_generation_is_aggregate_only(self):
        paths = (
            self.root / "REPORT.md",
            self.root / "docs" / "index.html",
            self.artifacts / "report.html",
        )
        for path in paths:
            with self.subTest(path=path):
                self.assertTrue(path.is_file())
                text = path.read_text(encoding="utf-8")
                self.assertNotIn("Resolve topic0 value item0", text)
                self.assertNotIn("Explain unrelated subject0", text)
        self.assertIn("BFCL-derived routing study", paths[0].read_text(encoding="utf-8"))

    def test_preference_mining_never_uses_validation_or_test_ids(self):
        examples, _ = load_bfcl(self.data, verify=False)
        outer = split_examples(examples, seed=20260808)
        train_ids = {row.task_id for row in outer.train}
        held_out_ids = {row.task_id for row in outer.validation + outer.test}
        preferences = [
            json.loads(line)
            for line in (self.artifacts / "preferences.jsonl").read_text().splitlines()
        ]
        preference_ids = {row["task_id"] for row in preferences}
        self.assertTrue(preference_ids <= train_ids)
        self.assertFalse(preference_ids & held_out_ids)
        self.assertEqual(self.result["training"]["dpo_guard"]["selection_split"], "validation")

    def test_serialized_model_reproduces_saved_prediction(self):
        examples, _ = load_bfcl(self.data, verify=False)
        outer = split_examples(examples, seed=20260808)
        example_by_id = {row.task_id: row for row in outer.test}
        with (self.artifacts / "predictions.csv").open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        saved = next(row for row in rows if row["stage"] == "dpo")
        example = example_by_id[saved["task_id"]]
        _, vectorizer, models = load_artifacts(self.artifacts)
        prediction = predict_prompt(
            example.query,
            example.candidates,
            "dpo",
            vectorizer,
            models["dpo"],
        )
        self.assertEqual(prediction["selected_action"], saved["predicted_action"])
        self.assertAlmostEqual(prediction["confidence"], float(saved["confidence"]), places=12)

    def test_public_result_contains_no_row_level_predictions(self):
        public = json.loads((self.artifacts / "experiment.json").read_text())
        self.assertNotIn("predictions", public)
        serialized = json.dumps(public)
        self.assertNotIn("Resolve topic0 value item0", serialized)
        self.assertNotIn("Explain unrelated subject0", serialized)
        self.assertTrue(public["data"]["leakage"]["passed"])

    def test_public_results_bind_reports_to_source_and_runtime_lock(self):
        public_path = self.root / "RESULTS.json"
        self.assertTrue(public_path.is_file())
        public = json.loads(public_path.read_text(encoding="utf-8"))
        self.assertEqual(public, self.result)
        self.assertEqual(public["result_schema_version"], 1)
        record = public["reproducibility"]
        self.assertEqual(len(record["source_tree_sha256"]), 64)
        self.assertEqual(
            record["runtime_lock_sha256"],
            hashlib.sha256((Path(__file__).parents[1] / "requirements-lock.txt").read_bytes()).hexdigest(),
        )
        self.assertIn("tooluse_lab/experiment.py", record["source_files"])

    def test_artifact_loader_rejects_wrong_manifest_shape_and_nonfinite_values(self):
        metadata = self.artifacts / "experiment.json"
        archive = self.artifacts / "models.npz"
        original_metadata = metadata.read_bytes()
        original_archive = archive.read_bytes()

        def update_model_contract() -> None:
            parsed = json.loads(metadata.read_text(encoding="utf-8"))
            parsed["local_artifact_manifest"]["files"]["models.npz"] = {
                "bytes": archive.stat().st_size,
                "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
            }
            metadata.write_text(json.dumps(parsed), encoding="utf-8")

        try:
            with np.load(archive, allow_pickle=False) as source:
                values = {name: np.asarray(source[name]).copy() for name in source.files}

            oversized = dict(values)
            oversized["sft_weights"] = np.zeros(1_000_000, dtype=np.float64)
            np.savez_compressed(archive, **oversized)
            update_model_contract()
            with self.assertRaisesRegex(ValueError, "uncompressed size boundary"):
                load_artifacts(self.artifacts)

            np.savez_compressed(archive, **values, unexpected=np.asarray(1.0))
            with self.assertRaisesRegex(ValueError, "does not match the recorded"):
                load_artifacts(self.artifacts)
            update_model_contract()
            with self.assertRaisesRegex(ValueError, "unexpected ZIP member manifest"):
                load_artifacts(self.artifacts)

            values["sft_weights"] = values["sft_weights"][:-1]
            np.savez_compressed(archive, **values)
            update_model_contract()
            with self.assertRaisesRegex(ValueError, "invalid shape"):
                load_artifacts(self.artifacts)

            values["sft_weights"] = np.zeros(4096, dtype=np.float64)
            values["sft_weights"][0] = np.nan
            np.savez_compressed(archive, **values)
            update_model_contract()
            with self.assertRaisesRegex(ValueError, "finite float64"):
                load_artifacts(self.artifacts)

            parsed = json.loads(original_metadata)
            parsed["result_schema_version"] = 999
            metadata.write_text(json.dumps(parsed), encoding="utf-8")
            archive.write_bytes(original_archive)
            with self.assertRaisesRegex(ValueError, "unsupported or missing"):
                load_artifacts(self.artifacts)
        finally:
            metadata.write_bytes(original_metadata)
            archive.write_bytes(original_archive)


if __name__ == "__main__":
    unittest.main()
