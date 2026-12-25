"""CLI for ai_prompt_eval_platform."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ape",
        description="AI Prompt Eval Platform CLI",
    )
    sub = parser.add_subparsers(dest="command")

    p_register = sub.add_parser("register", help="Register a prompt version")
    p_register.add_argument("--prompt-id", required=True)
    p_register.add_argument("--content", required=True)
    p_register.add_argument("--version", default=None)
    p_register.add_argument("--tags", default="")
    p_register.add_argument("--store-dir", default=".prompt_store")

    p_list = sub.add_parser("list", help="List prompt versions")
    p_list.add_argument("--prompt-id", required=True)
    p_list.add_argument("--store-dir", default=".prompt_store")

    p_show = sub.add_parser("show", help="Show a specific version")
    p_show.add_argument("--prompt-id", required=True)
    p_show.add_argument("--version", required=True)
    p_show.add_argument("--store-dir", default=".prompt_store")

    p_diff = sub.add_parser("diff", help="Diff two versions")
    p_diff.add_argument("--prompt-id", required=True)
    p_diff.add_argument("--v1", required=True)
    p_diff.add_argument("--v2", required=True)
    p_diff.add_argument("--store-dir", default=".prompt_store")

    p_complete = sub.add_parser("complete", help="Run a completion")
    p_complete.add_argument("--prompt", required=True)
    p_complete.add_argument("--provider", default="mock")
    p_complete.add_argument("--model", default="mock-model")
    p_complete.add_argument("--temperature", type=float, default=0.7)
    p_complete.add_argument("--max-tokens", type=int, default=1024)

    p_ab = sub.add_parser("ab-test", help="Run an A/B test")
    p_ab.add_argument("--prompt-id", required=True)
    p_ab.add_argument("--version-a", required=True)
    p_ab.add_argument("--version-b", required=True)
    p_ab.add_argument("--inputs", required=True, help="Comma-separated test inputs")
    p_ab.add_argument("--model", default="mock-model")
    p_ab.add_argument("--store-dir", default=".prompt_store")

    p_eval = sub.add_parser("eval", help="Run an eval suite")
    p_eval.add_argument("--suite", required=True)
    p_eval.add_argument("--cases", required=True, help="Path to JSON eval cases")

    p_serve = sub.add_parser("serve", help="Start the API server")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--store-dir", default=".prompt_store")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cmd = args.command

    if cmd == "register":
        from src.versioning.prompts import PromptStore
        tags = [t.strip() for t in args.tags.split(",") if t.strip()]
        store = PromptStore(data_dir=args.store_dir)
        pv = store.register(args.prompt_id, args.content, args.version, tags=tags)
        print(json.dumps({"version": pv.version, "hash": pv.content_hash}, indent=2))

    elif cmd == "list":
        from src.versioning.prompts import PromptStore
        store = PromptStore(data_dir=args.store_dir)
        versions = store.list_versions(args.prompt_id)
        for v in versions:
            print(f"  {v.version}  {v.content_hash}  {','.join(v.tags) or '-'}")

    elif cmd == "show":
        from src.versioning.prompts import PromptStore
        store = PromptStore(data_dir=args.store_dir)
        pv = store.get_version(args.prompt_id, args.version)
        if not pv:
            print("not found", file=sys.stderr)
            return 1
        print(json.dumps({"version": pv.version, "content": pv.content,
                          "tags": pv.tags, "created_at": pv.created_at}, indent=2))

    elif cmd == "diff":
        from src.versioning.prompts import PromptStore
        store = PromptStore(data_dir=args.store_dir)
        d = store.diff(args.prompt_id, args.v1, args.v2)
        if d:
            print(d)
        else:
            print("version(s) not found", file=sys.stderr)
            return 1

    elif cmd == "complete":
        from src.providers.llm import get_provider, LLMRequest
        prov = get_provider(args.provider, api_key="mock")
        resp = prov.complete(LLMRequest(
            prompt=args.prompt, model=args.model,
            temperature=args.temperature, max_tokens=args.max_tokens,
        ))
        print(json.dumps({
            "content": resp.content, "provider": resp.provider,
            "model": resp.model, "latency_ms": resp.latency_ms,
            "token_usage": resp.token_usage,
        }, indent=2))

    elif cmd == "ab-test":
        from src.ab_testing.engine import ABTestEngine
        from src.providers.llm import get_provider
        from src.versioning.prompts import PromptStore
        store = PromptStore(data_dir=args.store_dir)
        inputs = [i.strip() for i in args.inputs.split(",") if i.strip()]
        engine = ABTestEngine(prompt_store=store, provider=get_provider("mock", api_key="mock"))
        result = engine.run_test(
            prompt_id=args.prompt_id, version_a=args.version_a,
            version_b=args.version_b, test_inputs=inputs,
            config={"model": args.model},
        )
        print(json.dumps(result.summary(), indent=2))

    elif cmd == "eval":
        from src.eval_harness.harness import EvalHarness, EvalCase
        from src.providers.llm import get_provider, LLMRequest
        with open(args.cases) as f:
            raw_cases = json.load(f)
        cases = [EvalCase(**c) for c in raw_cases]
        def run_fn(inp: str) -> str:
            return get_provider("mock", api_key="mock").complete(LLMRequest(prompt=inp)).content
        h = EvalHarness()
        result = h.run_suite(args.suite, cases, run_fn, update_baseline=True)
        print(json.dumps({
            "suite": result.suite_name, "passed": result.passed,
            "pass_rate": result.pass_rate,
            "results": [{"case": r.case_name, "passed": r.passed,
                          "score": r.score} for r in result.results],
            "regression_failures": result.regression_failures,
        }, indent=2))

    elif cmd == "serve":
        import uvicorn
        os.environ.setdefault("APE_DATA_DIR", args.store_dir)
        uvicorn.run("src.api.app:app", host=args.host, port=args.port, reload=False)

    else:
        parser.print_help()
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
