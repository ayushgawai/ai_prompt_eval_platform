"""Tests for FastAPI endpoints."""

from __future__ import annotations

import json
import os
import tempfile
import unittest

from fastapi.testclient import TestClient

from src.api.app import app, PromptStore


class TestAPI(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.store = PromptStore(data_dir=self.tmpdir)
        import src.api.app as api_mod
        api_mod._store = self.store
        from src.ab_testing.engine import ABTestEngine
        api_mod._engine = ABTestEngine(prompt_store=self.store, provider=api_mod._engine.provider)
        api_mod._metrics.log_path = os.path.join(self.tmpdir, "metrics.jsonl")
        self.client = TestClient(app)

    def test_health(self):
        r = self.client.get("/health")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["status"], "ok")

    def test_register_prompt(self):
        r = self.client.post("/prompts/register", json={
            "prompt_id": "test1", "content": "Hello!", "version": "v1",
        })
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["version"], "v1")

    def test_list_versions(self):
        self.client.post("/prompts/register", json={"prompt_id": "p1", "content": "c1", "version": "v1"})
        self.client.post("/prompts/register", json={"prompt_id": "p1", "content": "c2", "version": "v2"})
        r = self.client.get("/prompts/p1/versions")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(len(r.json()), 2)

    def test_get_version(self):
        self.client.post("/prompts/register", json={"prompt_id": "p1", "content": "hello", "version": "v1"})
        r = self.client.get("/prompts/p1/versions/v1")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["content"], "hello")

    def test_get_missing_version(self):
        r = self.client.get("/prompts/nope/versions/v1")
        self.assertEqual(r.status_code, 404)

    def test_diff(self):
        self.client.post("/prompts/register", json={"prompt_id": "p1", "content": "a\nb", "version": "v1"})
        self.client.post("/prompts/register", json={"prompt_id": "p1", "content": "a\nc", "version": "v2"})
        r = self.client.post("/prompts/p1/diff?v1=v1&v2=v2")
        self.assertEqual(r.status_code, 200)
        self.assertIn("+ c", r.json()["diff"])

    def test_complete(self):
        r = self.client.post("/complete", json={"prompt": "hi", "provider": "mock", "model": "m"})
        self.assertEqual(r.status_code, 200)
        data = r.json()
        self.assertIn("hi", data["content"])
        self.assertEqual(data["provider"], "mock")

    def test_ab_test_endpoint(self):
        self.client.post("/prompts/register", json={"prompt_id": "ab1", "content": "v1", "version": "v1"})
        self.client.post("/prompts/register", json={"prompt_id": "ab1", "content": "v2", "version": "v2"})
        r = self.client.post("/ab-tests/run", json={
            "prompt_id": "ab1", "version_a": "v1", "version_b": "v2",
            "test_inputs": ["input1"],
        })
        self.assertEqual(r.status_code, 200)
        data = r.json()
        self.assertIn("winner", data)

    def test_eval_suite(self):
        r = self.client.post("/eval/suite", json={
            "suite_name": "test_suite",
            "cases": [
                {"name": "c1", "prompt_input": "hi",
                 "expected_contains": ["response"], "min_score": 0.0},
            ],
        })
        self.assertEqual(r.status_code, 200)
        data = r.json()
        self.assertIn("results", data)


if __name__ == "__main__":
    unittest.main()
