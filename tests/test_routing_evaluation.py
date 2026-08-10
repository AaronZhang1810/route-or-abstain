import unittest

from tooluse_lab.routing_evaluation import (
    exact_mcnemar,
    paired_cluster_bootstrap,
    summarize,
    wilson_interval,
)


def row(task: str, group: str, success: bool, *, category: str = "multiple"):
    return {
        "task_id": task,
        "source_category": category,
        "group_id": group,
        "native_candidate_count": 2,
        "true_action": "target",
        "predicted_action": "target" if success else "other",
        "confidence": 0.8,
        "target_probability": 0.8 if success else 0.2,
        "probabilities": [0.8, 0.2] if success else [0.2, 0.8],
        "ranked_actions": ["target", "other"] if success else ["other", "target"],
        "target_rank": 1 if success else 2,
        "action_correct": success,
        "tool_task": True,
        "tool_name_correct": success,
        "no_tool_correct": False,
        "unnecessary_tool": False,
        "missed_tool": False,
    }


class RoutingStatisticsTests(unittest.TestCase):
    def test_summary_uses_exact_routing_endpoint(self):
        result = summarize([row("a", "g1", True), row("b", "g2", False)])
        self.assertEqual(result["exact_decision_accuracy"], 0.5)
        self.assertEqual(result["native_multi_candidate_accuracy"], 0.5)
        self.assertEqual(result["positive_mrr"], 0.75)

    def test_group_bootstrap_is_reproducible(self):
        left = [row("a", "g1", False), row("b", "g1", False), row("c", "g2", True)]
        right = [row("a", "g1", True), row("b", "g1", True), row("c", "g2", True)]
        first = paired_cluster_bootstrap(left, right, repetitions=200, seed=4)
        second = paired_cluster_bootstrap(left, right, repetitions=200, seed=4)
        self.assertEqual(first, second)
        self.assertAlmostEqual(first["difference"], 2 / 3)
        self.assertEqual(first["clusters"], 2)
        self.assertIn("bootstrap_fraction_positive", first)
        self.assertNotIn("probability_positive", first)

    def test_exact_mcnemar_counts_discordant_items(self):
        left = [row("a", "g1", False), row("b", "g2", True)]
        right = [row("a", "g1", True), row("b", "g2", False)]
        result = exact_mcnemar(left, right)
        self.assertEqual(result["a_only"], 1)
        self.assertEqual(result["b_only"], 1)
        self.assertEqual(result["discordant"], 2)

    def test_wilson_interval_contains_rate(self):
        low, high = wilson_interval(7, 10)
        self.assertLess(low, 0.7)
        self.assertGreater(high, 0.7)


if __name__ == "__main__":
    unittest.main()
