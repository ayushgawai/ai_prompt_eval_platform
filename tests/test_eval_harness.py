"""Tests for eval harness."""

from __future__ import annotations

import os
import tempfile
import unittest

from src.eval_harness.harness import EvalHarness, EvalCase


def echo_fn(prompt: str) -> str:
    return f"response to: {prompt}"


class TestEvalHarness(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.harness = EvalHarness(baseline_path=os.path.join(self.tmpdir, "baselines.json"))

    def test_run_suite_passes(self):
        cases = [
            EvalCase(name="greeting", prompt_input="hello",
                     expected_contains=["response to: hello"], min_score=0.5),
        ]
        result = self.harness.run_suite("suite_a", cases, echo_fn)
        self.assertTrue(result.passed)
        self.assertEqual(result.pass_rate, 1.0)

    def test_run_suite_fails(self):
        cases = [
            EvalCase(name="check", prompt_input="input",
                     expected_contains=["nonexistent keyword xyz"], min_score=1.0),
        ]
        result = self.harness.run_suite("suite_b", cases, echo_fn)
        self.assertFalse(result.passed)
        self.assertFalse(result.results[0].passed)

    def test_regression_baseline(self):
        cases = [
            EvalCase(name="t1", prompt_input="a", expected_contains=["response"], min_score=0.0),
            EvalCase(name="t2", prompt_input="b", expected_contains=["response"], min_score=0.0),
        ]
        r1 = self.harness.run_suite("reg_suite", cases, echo_fn, update_baseline=True)
        self.assertEqual(len(r1.regression_failures), 0)
        self.assertIsNotNone(self.harness._baselines.get("reg_suite"))

    def test_score_calculation(self):
        cases = [
            EvalCase(name="contains", prompt_input="x", expected_contains=["response"], min_score=0.5),
            EvalCase(name="not_contains", prompt_input="x", expected_not_contains=["badword"], min_score=0.5),
        ]
        result = self.harness.run_suite("scores", cases, echo_fn)
        self.assertTrue(result.results[0].passed)
        self.assertTrue(result.results[1].passed)

    def test_pass_rate(self):
        cases = [
            EvalCase(name="ok", prompt_input="a", expected_contains=["response"], min_score=0.0),
            EvalCase(name="ok2", prompt_input="b", expected_contains=["response"], min_score=0.0),
        ]
        result = self.harness.run_suite("pr", cases, echo_fn)
        self.assertEqual(result.pass_rate, 1.0)


if __name__ == "__main__":
    unittest.main()
