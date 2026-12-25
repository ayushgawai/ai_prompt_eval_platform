"""Benchmark / simulation script for AI Prompt Eval Platform."""

from __future__ import annotations

import os
import sys
import tempfile
import time

# Ensure project root is on the path when run from scripts/ directory
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from src.versioning.prompts import PromptStore
from src.providers.llm import MockProvider, LLMRequest
from src.ab_testing.engine import ABTestEngine
from src.eval_harness.harness import EvalHarness, EvalCase
from src.metrics.tracker import MetricsTracker
from src.api.app import app as fastapi_app
from fastapi.testclient import TestClient


def run() -> None:
    tmpdir = tempfile.mkdtemp()
    store_dir = os.path.join(tmpdir, "prompts")
    metrics_path = os.path.join(tmpdir, "metrics.jsonl")
    baseline_path = os.path.join(tmpdir, "baselines.json")

    store = PromptStore(data_dir=store_dir)
    engine = ABTestEngine(prompt_store=store, provider=MockProvider())
    metrics = MetricsTracker(log_path=metrics_path)
    harness = EvalHarness(baseline_path=baseline_path)

    print("=== AI Prompt Eval Platform Benchmark ===\n")

    # 1. Register prompt versions
    print("[1/4] Registering prompt versions...")
    pv1 = store.register(
        "chat-prompt",
        "You are a helpful assistant. Answer questions clearly and concisely.",
        version="v1", tags=["prod", "baseline"],
    )
    pv2 = store.register(
        "chat-prompt",
        "You are an expert assistant. Provide detailed and thorough answers.",
        version="v2", tags=["candidate"],
    )
    print(f"  Registered chat-prompt v1 (hash: {pv1.content_hash})")
    print(f"  Registered chat-prompt v2 (hash: {pv2.content_hash})\n")

    # 2. A/B test
    print("[2/4] Running A/B test...")
    test_inputs = [
        "What is machine learning?",
        "Explain the concept of overfitting.",
        "How does gradient descent work?",
        "What is a neural network?",
        "Define regularization in ML.",
    ]
    start = time.perf_counter()
    result = engine.run_test(
        prompt_id="chat-prompt", version_a="v1", version_b="v2",
        test_inputs=test_inputs, config={"model": "bench-model", "temperature": 0.7},
        evaluator=lambda out: 0.8 if "mock" in out else 0.3,
    )
    elapsed = time.perf_counter() - start

    vr_a = result.variants["A"]
    vr_b = result.variants["B"]
    print(f"  Test ID: {result.test_id}")
    print(f"  Winner: {result.winner}")
    print(f"  Variant A: avg_latency_ms={vr_a.metrics['avg_latency_ms']}, "
          f"avg_tokens={vr_a.metrics['avg_total_tokens']}")
    print(f"  Variant B: avg_latency_ms={vr_b.metrics['avg_latency_ms']}, "
          f"avg_tokens={vr_b.metrics['avg_total_tokens']}")
    print(f"  AB test passed in {elapsed:.3f}s\n")

    for r in vr_a.responses:
        metrics.record("completion_latency_ms", r.latency_ms, {"variant": "A"})
    for r in vr_b.responses:
        metrics.record("completion_latency_ms", r.latency_ms, {"variant": "B"})

    # 3. Eval suite
    print("[3/4] Running eval suite...")
    cases = [
        EvalCase(name="mock_prefix_present", prompt_input="test input A",
                 expected_contains=["[mock:bench-model]"], min_score=0.5),
        EvalCase(name="length_reasonable", prompt_input="test input B", min_score=0.0),
        EvalCase(name="no_bad_output", prompt_input="test input C",
                 expected_not_contains=["error", "fail"], min_score=0.8),
    ]

    def run_fn(inp: str) -> str:
        return MockProvider().complete(LLMRequest(prompt=inp, model="bench-model")).content

    suite_result = harness.run_suite(
        suite_name="default_suite", cases=cases, run_fn=run_fn,
        update_baseline=True,
    )
    print(f"  Suite: {suite_result.suite_name}")
    passed_count = sum(1 for r in suite_result.results if r.passed)
    print(f"  Pass rate: {passed_count}/{len(suite_result.results)} "
          f"({suite_result.pass_rate:.1%})")
    for r in suite_result.results:
        status = "PASS" if r.passed else "FAIL"
        print(f"    [{status}] {r.case_name} (score={r.score:.4f})")
    print(f"  Regression failures: {len(suite_result.regression_failures)}\n")

    # 4. API smoke tests
    print("[4/4] Testing API endpoints...")
    client = TestClient(fastapi_app)

    endpoints = [
        ("GET", "/health", None),
        ("POST", "/prompts/register", {"prompt_id": "bench-prompt", "content": "bench content", "version": "v1"}),
        ("GET", "/prompts/bench-prompt/versions", None),
        ("POST", "/complete", {"prompt": "bench query", "provider": "mock", "model": "m"}),
        ("POST", "/ab-tests/run", {
            "prompt_id": "bench-prompt", "version_a": "v1", "version_b": "v1",
            "test_inputs": ["input"],
        }),
        ("POST", "/eval/suite", {
            "suite_name": "bench_suite",
            "cases": [{"name": "c1", "prompt_input": "hi",
                       "expected_contains": ["[mock:"], "min_score": 0.0}],
        }),
    ]

    for method, path, payload in endpoints:
        if method == "GET":
            r = client.get(path)
        else:
            r = client.post(path, json=payload)
        status = "ok" if r.status_code == 200 else f"FAIL({r.status_code})"
        print(f"  {method} {path} .............. {status}")

    print("\n=== Benchmark Complete ===")


if __name__ == "__main__":
    run()
