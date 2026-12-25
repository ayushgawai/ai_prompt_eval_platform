"""Tests for metrics tracker."""

from __future__ import annotations

import os
import tempfile
import unittest

from src.metrics.tracker import MetricsTracker


class TestMetricsTracker(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.path = os.path.join(self.tmpdir, "metrics.jsonl")
        self.tracker = MetricsTracker(log_path=self.path)

    def test_record_and_query(self):
        self.tracker.record("accuracy", 0.95, {"model": "v1"})
        self.tracker.record("accuracy", 0.87, {"model": "v2"})
        results = self.tracker.query(name="accuracy")
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0].name, "accuracy")
        self.assertEqual(results[0].value, 0.95)

    def test_query_by_name(self):
        self.tracker.record("latency", 100.0)
        self.tracker.record("accuracy", 0.9)
        latency = self.tracker.query(name="latency")
        self.assertEqual(len(latency), 1)

    def test_summary(self):
        self.tracker.record("score", 0.8)
        self.tracker.record("score", 0.6)
        self.tracker.record("score", 1.0)
        s = self.tracker.summary("score")
        self.assertEqual(s["count"], 3)
        self.assertAlmostEqual(s["mean"], 0.8)
        self.assertEqual(s["min"], 0.6)
        self.assertEqual(s["max"], 1.0)

    def test_empty_query(self):
        self.assertEqual(self.tracker.query(name="nonexistent"), [])

    def test_empty_summary(self):
        self.assertIsNone(self.tracker.summary("never_recorded"))


if __name__ == "__main__":
    unittest.main()
