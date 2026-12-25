# AI Prompt Eval Platform

Prompt versioning and A/B testing platform for GenAI workflows.

```
┌─────────────────────────────────────────────────────────────────┐
│                      AI Prompt Eval Platform                      │
│                                                                  │
│  ┌──────────┐   ┌───────────┐   ┌──────────────────────────┐   │
│  │  CLI     │   │ FastAPI   │   │                          │   │
│  │  (ape)   │◄──│  REST API │   │  OpenAI / Anthropic      │   │
│  │          │   │           │   │  Provider Abstraction    │   │
│  └────┬─────┘   └─────┬─────┘   └──────────┬───────────────┘   │
│       │               │                    │                    │
│  ┌────┴───────────────┴────────────────────┴───────────────┐   │
│  │                    Core Engine Layer                      │   │
│  │  ┌─────────────┐  ┌──────────────┐  ┌─────────────────┐ │   │
│  │  │  Prompt     │  │  A/B Test    │  │  Quality        │ │   │
│  │  │  Versioning │  │  Engine      │  │  Metrics        │ │   │
│  │  └─────────────┘  └──────────────┘  └─────────────────┘ │   │
│  │  ┌─────────────┐  ┌──────────────┐                       │   │
│  │  │  Eval       │  │  Regression  │                       │   │
│  │  │  Harness    │  │  Gate        │                       │   │
│  │  └─────────────┘  └──────────────┘                       │   │
│  └──────────────────────────────────────────────────────────┘   │
│                                                                  │
│  Storage: JSON files on disk (per prompt and metrics log)        │
│                                                                  │
│  ┌────────────┐  ┌────────────┐  ┌──────────────────────┐       │
│  │ .prompt_   │  │ .metrics/  │  │  .eval/               │       │
│  │ store/     │  │ metrics    │  │  baselines.json       │       │
│  │ <id>.json  │  │ .jsonl     │  │                       │       │
│  └────────────┘  └────────────┘  └──────────────────────┘       │
└─────────────────────────────────────────────────────────────────┘
```

## Design

| Component | Purpose | Storage | Key Types |
|-----------|---------|---------|-----------|
| **Prompt Versioning** | Register, list, diff prompt versions | JSON files (`.prompt_store/`) | `PromptVersion`, `PromptStore` |
| **Provider Abstraction** | Unified interface for OpenAI/Anthropic/mock | None (runtime) | `LLMRequest`, `LLMResponse`, `BaseProvider` |
| **A/B Testing** | Compare two prompt variants with N test inputs | In-memory (session) | `ABTestEngine`, `ABTestResult` |
| **Metrics Tracker** | Append-only metric logging | JSONL (`.metrics/`) | `MetricsTracker`, `MetricRecord` |
| **Eval Harness** | Run eval suites with regression gates | JSON baselines (`.eval/`) | `EvalHarness`, `EvalSuiteResult` |
| **FastAPI Backend** | REST API over all components | Same as components | 8 endpoints |
| **CLI (`ape`)** | Terminal interface to all features | Same as components | 9 subcommands |

## Prerequisites

- Python 3.10+
- pip

## Install

```bash
git clone https://github.com/ayushgawai/ai_prompt_eval_platform.git
cd ai_prompt_eval_platform
pip install -e ".[dev]"
# optional providers:
pip install -e ".[providers]"
```

## Run

Start the API server:

```bash
ape serve --host 0.0.0.0 --port 8000
# or
uvicorn src.api.app:app --host 0.0.0.0 --port 8000
```

The API docs are available at `http://localhost:8000/docs`.

## CLI

```bash
# Register a prompt
ape register --prompt-id "greeting" --content "Hello, how can I help?" --version "v1" --tags "chat"

# List versions
ape list --prompt-id "greeting"

# Show a version
ape show --prompt-id "greeting" --version "v1"

# Diff two versions
ape diff --prompt-id "greeting" --v1 "v1" --v2 "v2"

# Run a completion (mock provider by default)
ape complete --prompt "What is AI?" --provider mock --model mock-v1

# Run an A/B test
ape ab-test --prompt-id "greeting" --version-a "v1" --version-b "v2" --inputs "hello,how are you"

# Run an eval suite
ape eval --suite "my_suite" --cases examples/eval_cases.json
```

## Test

```bash
pytest tests/ -v
```

## Benchmark / Simulation

Runs a simulated end-to-end workflow using the mock provider (no API keys required).
Scale down honestly -- this exercises the versioning, A/B, eval, and API layers with
in-memory mock completions, not real LLM calls.

```bash
python scripts/bench.py
```

Actual output from a recent run:

```
=== AI Prompt Eval Platform Benchmark ===

[1/4] Registering prompt versions...
  Registered chat-prompt v1 (hash: 2dc523e96b92)
  Registered chat-prompt v2 (hash: 4a2529ce0b50)

[2/4] Running A/B test...
  Test ID: 9db1576f57
  Winner: A
  Variant A: avg_latency_ms=1.94, avg_tokens=10.2
  Variant B: avg_latency_ms=1.94, avg_tokens=10.2
  AB test passed in 0.000s

[3/4] Running eval suite...
  Suite: default_suite
  Pass rate: 3/3 (100.0%)
    [PASS] mock_prefix_present (score=1.0000)
    [PASS] length_reasonable (score=1.0000)
    [PASS] no_bad_output (score=1.0000)
  Regression failures: 0

[4/4] Testing API endpoints...
  GET /health .............. ok
  POST /prompts/register .............. ok
  GET /prompts/bench-prompt/versions .............. ok
  POST /complete .............. ok
  POST /ab-tests/run ....... ok
  POST /eval/suite ......... ok

=== Benchmark Complete ===
```

Test summary: 40 tests across 6 test modules, all passing.

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Health check |
| `POST` | `/prompts/register` | Register a prompt version |
| `GET` | `/prompts/{id}/versions` | List versions for a prompt |
| `GET` | `/prompts/{id}/versions/{ver}` | Get a specific version |
| `POST` | `/prompts/{id}/diff` | Diff two versions |
| `POST` | `/complete` | Run an LLM completion |
| `POST` | `/ab-tests/run` | Run an A/B test |
| `POST` | `/eval/suite` | Run an eval suite |
| `GET` | `/metrics/summary/{name}` | Get metric summary |

## Limitations

- **No real LLM calls by default**: The mock provider returns deterministic strings. Real calls require `pip install -e ".[providers]"` and setting API keys via environment variables (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`).
- **JSON file storage**: Not designed for high-concurrency or large-scale deployments. For production use, replace `PromptStore` with a database backend and `MetricsTracker` with a time-series store.
- **In-memory A/B tests**: Test results are not persisted across restarts. Add a results backend for durability.
- **Single-node only**: No distributed execution. Scaling requires external orchestration.
- **Limited evaluators**: The eval harness uses simple keyword-matching heuristics. Integrate LLM-as-judge or custom scoring functions for production use.
- **No user auth or multi-tenancy**: Single-user design. Add authentication for shared deployments.
- **No prompt template engine**: Prompts are plain text. Integrate Jinja2 or similar for variable interpolation.
- **Benchmark uses mock provider**: The bench script does not test against real LLMs. Results reflect mock latency and output, not real model quality.
