"""A/B testing framework."""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


@dataclass
class VariantResult:
    variant_id: str
    prompt_version: Any
    responses: list[Any] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)


@dataclass
class ABTestResult:
    test_id: str
    config: dict[str, Any]
    variants: dict[str, VariantResult]
    winner: str | None = None
    started_at: str = ""
    completed_at: str = ""

    def summary(self) -> dict[str, Any]:
        return {
            "test_id": self.test_id,
            "winner": self.winner,
            "variants": {
                vid: {"num_responses": len(vr.responses), "metrics": vr.metrics}
                for vid, vr in self.variants.items()
            },
        }


class ABTestEngine:
    """Runs A/B tests comparing prompt variants."""

    def __init__(self, prompt_store: Any, provider: Any):
        self.prompt_store = prompt_store
        self.provider = provider
        self._tests: dict[str, ABTestResult] = {}

    def _make_test_id(self) -> str:
        return hashlib.sha256(
            f"{datetime.utcnow().isoformat()}{random.random()}".encode()
        ).hexdigest()[:10]

    def run_test(self, prompt_id: str, version_a: str, version_b: str,
                 test_inputs: list[str], config: dict[str, Any] | None = None,
                 evaluator: Any = None) -> ABTestResult:
        """Run an A/B test between two prompt versions."""
        test_id = self._make_test_id()
        started = datetime.utcnow().isoformat()

        pv_a = self.prompt_store.get_version(prompt_id, version_a)
        pv_b = self.prompt_store.get_version(prompt_id, version_b)
        if not pv_a or not pv_b:
            raise ValueError("One or both prompt versions not found")

        model = (config or {}).get("model", "mock-model")
        temperature = (config or {}).get("temperature", 0.7)

        variant_results: dict[str, VariantResult] = {}

        for label, pv in [("A", pv_a), ("B", pv_b)]:
            responses = []
            for inp in test_inputs:
                from src.providers.llm import LLMRequest
                req = LLMRequest(prompt=inp, model=model, temperature=temperature)
                resp = self.provider.complete(req)
                responses.append(resp)

            avg_latency = sum(r.latency_ms for r in responses) / len(responses) if responses else 0
            avg_tokens = (
                sum(r.token_usage.get("total_tokens", 0) for r in responses) / len(responses)
                if responses else 0
            )

            vr = VariantResult(
                variant_id=label, prompt_version=pv, responses=responses,
                metrics={"avg_latency_ms": round(avg_latency, 2),
                         "avg_total_tokens": round(avg_tokens, 2),
                         "num_responses": len(responses)},
            )

            if evaluator:
                scores = [evaluator(resp.content) for resp in responses]
                vr.metrics["avg_quality_score"] = round(sum(scores) / len(scores), 4) if scores else 0
                vr.metrics["quality_scores"] = scores

            variant_results[label] = vr

        winner = self._determine_winner(variant_results)
        result = ABTestResult(
            test_id=test_id, config=config or {}, variants=variant_results,
            winner=winner, started_at=started,
            completed_at=datetime.utcnow().isoformat(),
        )
        self._tests[test_id] = result
        return result

    def _determine_winner(self, variants: dict[str, VariantResult]) -> str | None:
        """Pick winner based on avg_quality_score or lowest latency."""
        scored = {}
        for vid, vr in variants.items():
            if "avg_quality_score" in vr.metrics:
                scored[vid] = vr.metrics["avg_quality_score"]
            else:
                scored[vid] = -vr.metrics.get("avg_latency_ms", float("inf"))
        if not scored:
            return None
        return max(scored, key=scored.get)
