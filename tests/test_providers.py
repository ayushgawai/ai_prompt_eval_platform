"""Tests for providers."""

from __future__ import annotations

import unittest

from src.providers.llm import MockProvider, LLMRequest, get_provider


class TestMockProvider(unittest.TestCase):
    def setUp(self):
        self.provider = MockProvider()

    def test_complete(self):
        req = LLMRequest(prompt="What is AI?", model="mock-v1")
        resp = self.provider.complete(req)
        self.assertEqual(resp.provider, "mock")
        self.assertIn("What is AI?", resp.content)
        self.assertEqual(resp.model, "mock-v1")
        self.assertGreater(resp.latency_ms, 0)
        self.assertIn("total_tokens", resp.token_usage)

    def test_token_usage(self):
        req = LLMRequest(prompt="hi", model="m")
        resp = self.provider.complete(req)
        self.assertGreater(resp.token_usage["total_tokens"], 0)

    def test_factory(self):
        p = get_provider("mock", api_key="ignored")
        self.assertIsInstance(p, MockProvider)

    def test_factory_invalid(self):
        with self.assertRaises(ValueError):
            get_provider("nonexistent", api_key="ignored")


class TestLLMRequest(unittest.TestCase):
    def test_defaults(self):
        req = LLMRequest(prompt="test", model="m")
        self.assertEqual(req.temperature, 0.7)
        self.assertEqual(req.max_tokens, 1024)
        self.assertIsNone(req.system_prompt)

    def test_custom_values(self):
        req = LLMRequest(prompt="test", model="m", temperature=0.1,
                         max_tokens=512, system_prompt="Be concise")
        self.assertEqual(req.temperature, 0.1)
        self.assertEqual(req.max_tokens, 512)
        self.assertEqual(req.system_prompt, "Be concise")


if __name__ == "__main__":
    unittest.main()
