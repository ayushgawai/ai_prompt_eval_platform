"""Tests for A/B testing engine."""

from __future__ import annotations

import tempfile
import unittest

from src.ab_testing.engine import ABTestEngine
from src.versioning.prompts import PromptStore
from src.providers.llm import MockProvider, LLMRequest


class TestABTestEngine(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.store = PromptStore(data_dir=self.tmpdir)
        self.provider = MockProvider()
        self.engine = ABTestEngine(prompt_store=self.store, provider=self.provider)
        self.store.register("chat", "You are v1", version="v1", tags=["current"])
        self.store.register("chat", "You are v2", version="v2", tags=["candidate"])

    def test_run_test_basic(self):
        result = self.engine.run_test(
            prompt_id="chat", version_a="v1", version_b="v2",
            test_inputs=["hello", "world"],
        )
        self.assertIsNotNone(result.winner)
        self.assertIn(result.winner, ("A", "B"))
        self.assertEqual(len(result.variants), 2)
        self.assertEqual(len(result.variants["A"].responses), 2)
        self.assertEqual(len(result.variants["B"].responses), 2)

    def test_missing_version_raises(self):
        with self.assertRaises(ValueError):
            self.engine.run_test("chat", "v1", "v99", ["input"])

    def test_summary(self):
        result = self.engine.run_test(
            prompt_id="chat", version_a="v1", version_b="v2",
            test_inputs=["test"],
        )
        summary = result.summary()
        self.assertIn("test_id", summary)
        self.assertIn("winner", summary)
        self.assertIn("variants", summary)
        self.assertEqual(summary["variants"]["A"]["num_responses"], 1)

    def test_metrics_recorded(self):
        result = self.engine.run_test(
            prompt_id="chat", version_a="v1", version_b="v2",
            test_inputs=["hi"],
        )
        self.assertIn("avg_latency_ms", result.variants["A"].metrics)
        self.assertIn("avg_total_tokens", result.variants["A"].metrics)
        self.assertGreater(result.variants["A"].metrics["avg_latency_ms"], 0)

    def test_with_evaluator(self):
        def evaluator(output: str) -> float:
            return 0.8 if "mock" in output else 0.3
        result = self.engine.run_test(
            prompt_id="chat", version_a="v1", version_b="v2",
            test_inputs=["hello"], evaluator=evaluator,
        )
        self.assertIn("avg_quality_score", result.variants["A"].metrics)
        self.assertIsNotNone(result.winner)

    def test_test_ids_unique(self):
        r1 = self.engine.run_test("chat", "v1", "v2", ["a"])
        r2 = self.engine.run_test("chat", "v1", "v2", ["b"])
        self.assertNotEqual(r1.test_id, r2.test_id)


if __name__ == "__main__":
    unittest.main()
