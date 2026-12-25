"""Prompt versioning module."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Any


@dataclass
class PromptVersion:
    """A versioned prompt with metadata."""
    prompt_id: str
    version: str
    content: str
    tags: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())

    @property
    def content_hash(self) -> str:
        return hashlib.sha256(self.content.encode()).hexdigest()[:12]


class PromptStore:
    """JSON-file backed prompt version store."""

    def __init__(self, data_dir: str = ".prompt_store"):
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)
        self._prompts: dict[str, dict[str, Any]] = {}
        self._load()

    def _prompt_path(self, prompt_id: str) -> str:
        return os.path.join(self.data_dir, f"{prompt_id}.json")

    def _load(self) -> None:
        for fname in os.listdir(self.data_dir):
            if fname.endswith(".json"):
                with open(os.path.join(self.data_dir, fname)) as f:
                    data = json.load(f)
                    pid = data["prompt_id"]
                    self._prompts[pid] = data

    def _save(self, prompt_id: str) -> None:
        with open(self._prompt_path(prompt_id), "w") as f:
            json.dump(self._prompts[prompt_id], f, indent=2)

    def register(self, prompt_id: str, content: str, version: str | None = None,
                 tags: list[str] | None = None, metadata: dict[str, Any] | None = None) -> PromptVersion:
        if prompt_id not in self._prompts:
            self._prompts[prompt_id] = {"prompt_id": prompt_id, "versions": []}

        if version is None:
            existing = self._prompts[prompt_id]["versions"]
            version = f"v{len(existing) + 1}"

        pv = PromptVersion(
            prompt_id=prompt_id,
            version=version,
            content=content,
            tags=tags or [],
            metadata=metadata or {},
        )

        entry = {
            "version": pv.version,
            "content": pv.content,
            "content_hash": pv.content_hash,
            "tags": pv.tags,
            "metadata": pv.metadata,
            "created_at": pv.created_at,
        }
        self._prompts[prompt_id]["versions"].append(entry)
        self._save(prompt_id)
        return pv

    def get_version(self, prompt_id: str, version: str) -> PromptVersion | None:
        if prompt_id not in self._prompts:
            return None
        for v in self._prompts[prompt_id]["versions"]:
            if v["version"] == version:
                return PromptVersion(
                    prompt_id=prompt_id,
                    version=v["version"],
                    content=v["content"],
                    tags=v.get("tags", []),
                    metadata=v.get("metadata", {}),
                    created_at=v.get("created_at", ""),
                )
        return None

    def list_versions(self, prompt_id: str) -> list[PromptVersion]:
        if prompt_id not in self._prompts:
            return []
        return [
            PromptVersion(
                prompt_id=prompt_id,
                version=v["version"],
                content=v["content"],
                tags=v.get("tags", []),
                metadata=v.get("metadata", {}),
                created_at=v.get("created_at", ""),
            )
            for v in self._prompts[prompt_id]["versions"]
        ]

    def list_prompt_ids(self) -> list[str]:
        return list(self._prompts.keys())

    def diff(self, prompt_id: str, v1: str, v2: str) -> str | None:
        """Simple unified-style diff between two versions."""
        pv1 = self.get_version(prompt_id, v1)
        pv2 = self.get_version(prompt_id, v2)
        if not pv1 or not pv2:
            return None
        lines1 = pv1.content.splitlines()
        lines2 = pv2.content.splitlines()
        result = []
        result.append(f"--- {prompt_id}@{v1}")
        result.append(f"+++ {prompt_id}@{v2}")
        max_len = max(len(lines1), len(lines2))
        for i in range(max_len):
            l1 = lines1[i] if i < len(lines1) else ""
            l2 = lines2[i] if i < len(lines2) else ""
            if l1 != l2:
                if l1:
                    result.append(f"- {l1}")
                if l2:
                    result.append(f"+ {l2}")
        return "\n".join(result)
