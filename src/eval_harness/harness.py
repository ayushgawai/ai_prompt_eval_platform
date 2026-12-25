"""Eval harness with regression gates."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable


@dataclass
class EvalCase:
    name: str
    prompt_input: str
    expected_contains: list[str] | None = None
    expected_not_contains: list[str] | None = None
    min_score: float | None = None
    tags: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class EvalResult:
    case_name: str
    passed: bool
    score: float
    details: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class EvalSuiteResult:
    suite_name: str
    results: list[EvalResult]
    regression_baseline: dict[str, float] | None = None
    regression_failures: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(r.passed for r in self.results) and not self.regression_failures

    @property
    def pass_rate(self) -> float:
        if not self.results:
            return 0.0
        return sum(1 for r in self.results if r.passed) / len(self.results)


class EvalHarness:
    """Run eval suites with regression gates."""

    def __init__(self, baseline_path: str = ".eval/baselines.json"):
        self.baseline_path = baseline_path
        os.makedirs(os.path.dirname(baseline_path), exist_ok=True)
        self._baselines: dict[str, dict[str, float]] = {}
        self._load_baselines()

    def _load_baselines(self) -> None:
        if os.path.exists(self.baseline_path):
            with open(self.baseline_path) as f:
                self._baselines = json.load(f)

    def _save_baselines(self) -> None:
        with open(self.baseline_path, "w") as f:
            json.dump(self._baselines, f, indent=2)

    def run_suite(self, suite_name: str, cases: list[EvalCase],
                  run_fn: Callable[[str], str],
                  regression_threshold: float = 0.05,
                  update_baseline: bool = False) -> EvalSuiteResult:
        """Run an eval suite with optional regression gate."""
        results = []
        for case in cases:
            output = run_fn(case.prompt_input)
            score = self._score_output(case, output)
            passed = score >= (case.min_score or 0.0)
            results.append(EvalResult(
                case_name=case.name, passed=passed, score=score,
                details=f"score={score:.4f}, output_len={len(output)}",
                metadata={"output_snippet": output[:200]},
            ))

        regression_failures = []
        baseline = self._baselines.get(suite_name)

        if baseline and not update_baseline:
            for res in results:
                prev = baseline.get(res.case_name)
                if prev is not None:
                    if (prev - res.score) / (prev + 1e-9) > regression_threshold:
                        regression_failures.append(
                            f"{res.case_name}: {prev:.4f} -> {res.score:.4f} "
                            f"(drop of {(prev - res.score) / (prev + 1e-9):.2%})"
                        )

        if update_baseline:
            self._baselines[suite_name] = {r.case_name: r.score for r in results}
            self._save_baselines()

        return EvalSuiteResult(
            suite_name=suite_name, results=results,
            regression_baseline=baseline, regression_failures=regression_failures,
        )

    def _score_output(self, case: EvalCase, output: str) -> float:
        score = 1.0
        output_lower = output.lower()
        if case.expected_contains:
            matched = sum(1 for kw in case.expected_contains if kw.lower() in output_lower)
            score *= matched / len(case.expected_contains)
        if case.expected_not_contains:
            blocked = sum(1 for kw in case.expected_not_contains if kw.lower() in output_lower)
            score *= max(0.0, 1.0 - blocked / len(case.expected_not_contains))
        return round(score, 4)
