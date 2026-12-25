"""Quality metrics tracking."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


@dataclass
class MetricRecord:
    name: str
    value: float
    tags: dict[str, str] = field(default_factory=dict)
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())


class MetricsTracker:
    """JSONL-backed metrics tracker."""

    def __init__(self, log_path: str = ".metrics/metrics.jsonl"):
        self.log_path = log_path
        os.makedirs(os.path.dirname(log_path), exist_ok=True)

    def record(self, name: str, value: float, tags: dict[str, str] | None = None) -> MetricRecord:
        rec = MetricRecord(name=name, value=value, tags=tags or {})
        with open(self.log_path, "a") as f:
            f.write(json.dumps({
                "name": rec.name, "value": rec.value,
                "tags": rec.tags, "timestamp": rec.timestamp,
            }) + "\n")
        return rec

    def query(self, name: str | None = None, since: str | None = None) -> list[MetricRecord]:
        results = []
        if not os.path.exists(self.log_path):
            return results
        with open(self.log_path) as f:
            for line in f:
                data = json.loads(line.strip())
                if name and data["name"] != name:
                    continue
                if since and data["timestamp"] < since:
                    continue
                results.append(MetricRecord(**data))
        return results

    def summary(self, name: str) -> dict[str, float] | None:
        records = [r for r in self.query(name=name) if r.name == name]
        if not records:
            return None
        values = [r.value for r in records]
        return {
            "count": len(values),
            "mean": round(sum(values) / len(values), 4),
            "min": min(values),
            "max": max(values),
        }
