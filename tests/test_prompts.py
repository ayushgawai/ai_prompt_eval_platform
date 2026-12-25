"""Tests for prompt versioning."""

from __future__ import annotations

import tempfile
import unittest

from src.versioning.prompts import PromptStore, PromptVersion


class TestPromptStore(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.store = PromptStore(data_dir=self.tmpdir)

    def test_register_and_retrieve(self):
        pv = self.store.register("greeting", "Hello, world!", version="v1", tags=["chat"])
        self.assertEqual(pv.version, "v1")
        self.assertEqual(pv.content, "Hello, world!")
        self.assertEqual(pv.tags, ["chat"])
        retrieved = self.store.get_version("greeting", "v1")
        self.assertIsNotNone(retrieved)
        self.assertEqual(retrieved.content, "Hello, world!")

    def test_auto_version(self):
        pv = self.store.register("greeting2", "First version")
        self.assertEqual(pv.version, "v1")
        pv2 = self.store.register("greeting2", "Second version")
        self.assertEqual(pv2.version, "v2")

    def test_list_versions(self):
        self.store.register("q", "Q1", version="v1")
        self.store.register("q", "Q2", version="v2")
        versions = self.store.list_versions("q")
        self.assertEqual(len(versions), 2)

    def test_content_hash(self):
        pv = self.store.register("h", "content here")
        self.assertEqual(len(pv.content_hash), 12)
        same = PromptVersion("h", "v2", "content here")
        self.assertEqual(pv.content_hash, same.content_hash)

    def test_diff(self):
        self.store.register("d", "line1\nline2\nline3", version="v1")
        self.store.register("d", "line1\nchanged\nline3", version="v2")
        d = self.store.diff("d", "v1", "v2")
        self.assertIn("- line2", d)
        self.assertIn("+ changed", d)

    def test_get_missing(self):
        self.assertIsNone(self.store.get_version("nonexistent", "v1"))

    def test_list_prompt_ids(self):
        self.store.register("a", "aaa")
        self.store.register("b", "bbb")
        ids = self.store.list_prompt_ids()
        self.assertIn("a", ids)
        self.assertIn("b", ids)


class TestPromptVersion(unittest.TestCase):
    def test_hash_stable(self):
        pv1 = PromptVersion("id", "v1", "same content")
        pv2 = PromptVersion("id", "v2", "same content")
        self.assertEqual(pv1.content_hash, pv2.content_hash)

    def test_hash_changes(self):
        pv1 = PromptVersion("id", "v1", "content A")
        pv2 = PromptVersion("id", "v2", "content B")
        self.assertNotEqual(pv1.content_hash, pv2.content_hash)


if __name__ == "__main__":
    unittest.main()
