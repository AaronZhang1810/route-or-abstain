from pathlib import Path
import tempfile
import unittest

import numpy as np

from tests.bfcl_fixture import write_fixture
from tooluse_lab.bfcl import load_bfcl, split_examples
from tooluse_lab.experiment import partition_post_training, select_conservative_dpo_blend
from tooluse_lab.schema_policy import (
    SchemaPairVectorizer,
    SchemaPolicy,
    conditional_cross_entropy,
    conditional_gradient,
    dpo_gradient,
    dpo_loss,
    encode_examples,
    mine_hard_preferences,
    train_dpo,
    train_sft,
)


class SchemaPolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        data = write_fixture(Path(cls.temporary.name), per_category=42)
        examples, _ = load_bfcl(data, verify=False)
        cls.outer = split_examples(examples, seed=31)
        cls.sft_rows, cls.preference_rows, _ = partition_post_training(
            cls.outer.train, seed=31
        )
        cls.vectorizer = SchemaPairVectorizer(1024)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_pair_features_are_deterministic_and_normalized(self):
        row = self.sft_rows[0]
        first = self.vectorizer.transform_pair(row.query, row.candidates[0])
        second = self.vectorizer.transform_pair(row.query, row.candidates[0])
        np.testing.assert_array_equal(first, second)
        self.assertAlmostEqual(float(np.linalg.norm(first)), 1.0)

    def test_sft_reduces_conditional_cross_entropy(self):
        encoded = encode_examples(self.sft_rows, self.vectorizer)
        model = SchemaPolicy(self.vectorizer.dimension, seed=7)
        before = conditional_cross_entropy(model, encoded)
        history = train_sft(
            model, encoded, epochs=12, learning_rate=0.025, seed=8
        )
        after = conditional_cross_entropy(model, encoded)
        self.assertLess(after, before * 0.75)
        self.assertLess(history.losses[-1], history.losses[0])

    def test_conditional_gradient_matches_finite_difference(self):
        encoded = encode_examples(self.sft_rows[:5], self.vectorizer)
        model = SchemaPolicy(self.vectorizer.dimension, seed=21)
        analytic = conditional_gradient(model, encoded)
        index, epsilon = 37, 1e-6
        original = model.weights[index]
        model.weights[index] = original + epsilon
        plus = conditional_cross_entropy(model, encoded)
        model.weights[index] = original - epsilon
        minus = conditional_cross_entropy(model, encoded)
        model.weights[index] = original
        numeric = (plus - minus) / (2 * epsilon)
        self.assertAlmostEqual(float(analytic[index]), numeric, places=6)

    def test_dpo_improves_mined_preference_margin(self):
        sft_encoded = encode_examples(self.sft_rows, self.vectorizer)
        preference_encoded = encode_examples(self.preference_rows, self.vectorizer)
        reference = SchemaPolicy(self.vectorizer.dimension, seed=9)
        train_sft(reference, sft_encoded, epochs=8, seed=10)
        pairs = mine_hard_preferences(reference, preference_encoded)
        model = reference.clone()
        before = dpo_loss(model, pairs)
        train_dpo(model, reference, pairs, epochs=8, seed=11)
        after = dpo_loss(model, pairs)
        self.assertLess(after, before)

    def test_dpo_gradient_matches_finite_difference(self):
        sft_encoded = encode_examples(self.sft_rows, self.vectorizer)
        preference_encoded = encode_examples(self.preference_rows[:7], self.vectorizer)
        reference = SchemaPolicy(self.vectorizer.dimension, seed=22)
        train_sft(reference, sft_encoded, epochs=3, seed=23)
        pairs = mine_hard_preferences(reference, preference_encoded)
        model = reference.clone()
        model.weights += 0.01
        analytic = dpo_gradient(model, pairs, beta=0.7)
        index, epsilon = 41, 1e-6
        original = model.weights[index]
        model.weights[index] = original + epsilon
        plus = dpo_loss(model, pairs, beta=0.7)
        model.weights[index] = original - epsilon
        minus = dpo_loss(model, pairs, beta=0.7)
        model.weights[index] = original
        numeric = (plus - minus) / (2 * epsilon)
        self.assertAlmostEqual(float(analytic[index]), numeric, places=6)

    def test_validation_guard_can_roll_back(self):
        class Item:
            features = np.asarray([[1.0, 0.0], [0.0, 1.0]])
            target_index = 0

        validation = [Item()]
        reference = SchemaPolicy(2, seed=12)
        reference.weights = np.asarray([1.0, 0.0])
        bad = reference.clone()
        bad.weights = np.asarray([-1.0, 0.0])
        selected, report = select_conservative_dpo_blend(
            reference, bad, validation, alphas=(0.0, 1.0)
        )
        self.assertEqual(report["selected_alpha"], 0.0)
        chosen = next(
            row for row in report["trials"] if row["alpha"] == report["selected_alpha"]
        )
        self.assertEqual(
            chosen["exact_routing_accuracy"],
            max(row["exact_routing_accuracy"] for row in report["trials"]),
        )
        np.testing.assert_array_equal(selected.weights, reference.weights)


if __name__ == "__main__":
    unittest.main()
