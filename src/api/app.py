"""FastAPI backend for ai_prompt_eval_platform."""

from __future__ import annotations

import os
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.providers.llm import get_provider, LLMRequest
from src.versioning.prompts import PromptStore
from src.ab_testing.engine import ABTestEngine
from src.metrics.tracker import MetricsTracker
from src.eval_harness.harness import EvalHarness, EvalCase


DATA_DIR = os.environ.get("APE_DATA_DIR", ".prompt_store")
_store = PromptStore(data_dir=DATA_DIR)
_engine = ABTestEngine(prompt_store=_store, provider=get_provider("mock", api_key="mock"))
_metrics = MetricsTracker()
_harness = EvalHarness()

app = FastAPI(title="AI Prompt Eval Platform", version="0.1.0")


class RegisterPromptRequest(BaseModel):
    prompt_id: str
    content: str
    version: str | None = None
    tags: list[str] | None = None
    metadata: dict[str, Any] | None = None


class CompleteRequest(BaseModel):
    provider: str = "mock"
    prompt: str
    model: str = "mock-model"
    temperature: float = 0.7
    max_tokens: int = 1024
    system_prompt: str | None = None


class ABTestRequest(BaseModel):
    prompt_id: str
    version_a: str
    version_b: str
    test_inputs: list[str]
    model: str = "mock-model"
    temperature: float = 0.7


class EvalSuiteRequest(BaseModel):
    suite_name: str
    cases: list[dict[str, Any]]
    update_baseline: bool = False
    regression_threshold: float = 0.05


@app.get("/health")
def health():
    return {"status": "ok", "prompt_count": len(_store.list_prompt_ids())}


@app.post("/prompts/register")
def register_prompt(req: RegisterPromptRequest):
    pv = _store.register(
        prompt_id=req.prompt_id, content=req.content,
        version=req.version, tags=req.tags, metadata=req.metadata,
    )
    return {"prompt_id": pv.prompt_id, "version": pv.version, "hash": pv.content_hash}


@app.get("/prompts/{prompt_id}/versions")
def list_versions(prompt_id: str):
    versions = _store.list_versions(prompt_id)
    if not versions:
        raise HTTPException(404, "prompt not found")
    return [{"version": v.version, "hash": v.content_hash, "tags": v.tags,
             "created_at": v.created_at} for v in versions]


@app.get("/prompts/{prompt_id}/versions/{version}")
def get_version(prompt_id: str, version: str):
    pv = _store.get_version(prompt_id, version)
    if not pv:
        raise HTTPException(404, "version not found")
    return {"version": pv.version, "content": pv.content, "hash": pv.content_hash,
            "tags": pv.tags, "created_at": pv.created_at}


@app.post("/prompts/{prompt_id}/diff")
def diff_versions(prompt_id: str, v1: str, v2: str):
    d = _store.diff(prompt_id, v1, v2)
    if d is None:
        raise HTTPException(404, "version(s) not found")
    return {"diff": d}


@app.post("/complete")
def complete(req: CompleteRequest):
    try:
        prov = get_provider(req.provider, api_key="mock")
    except Exception as e:
        raise HTTPException(400, str(e))
    llm_req = LLMRequest(
        prompt=req.prompt, model=req.model, temperature=req.temperature,
        max_tokens=req.max_tokens, system_prompt=req.system_prompt,
    )
    resp = prov.complete(llm_req)
    _metrics.record("completion_latency_ms", resp.latency_ms,
                    {"provider": resp.provider, "model": resp.model})
    return {
        "content": resp.content, "model": resp.model, "provider": resp.provider,
        "latency_ms": resp.latency_ms, "token_usage": resp.token_usage,
    }


@app.post("/ab-tests/run")
def run_ab_test(req: ABTestRequest):
    prov = get_provider("mock", api_key="mock")
    _engine.provider = prov
    result = _engine.run_test(
        prompt_id=req.prompt_id, version_a=req.version_a, version_b=req.version_b,
        test_inputs=req.test_inputs,
        config={"model": req.model, "temperature": req.temperature},
    )
    return result.summary()


@app.post("/eval/suite")
def run_eval_suite(req: EvalSuiteRequest):
    cases = [EvalCase(**c) for c in req.cases]
    def run_fn(inp: str) -> str:
        llm_req = LLMRequest(prompt=inp, model="mock-model")
        return get_provider("mock", api_key="mock").complete(llm_req).content

    result = _harness.run_suite(
        suite_name=req.suite_name, cases=cases, run_fn=run_fn,
        regression_threshold=req.regression_threshold,
        update_baseline=req.update_baseline,
    )
    return {
        "suite_name": result.suite_name, "passed": result.passed,
        "pass_rate": result.pass_rate,
        "results": [{"case": r.case_name, "passed": r.passed,
                      "score": r.score, "details": r.details} for r in result.results],
        "regression_failures": result.regression_failures,
    }


@app.get("/metrics/summary/{metric_name}")
def metrics_summary(metric_name: str):
    s = _metrics.summary(metric_name)
    if s is None:
        raise HTTPException(404, "no data for metric")
    return {"metric": metric_name, **s}
