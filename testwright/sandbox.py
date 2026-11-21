"""Deterministic sandbox runner.

Each test runs against a fresh in-process ShopAPI instance with seed data, so runs
are isolated and repeatable (Lecture 6: execution-based evaluation). No network,
no shell, no generated code: the runner only interprets the DSL.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from fastapi.testclient import TestClient

from demo_api.app import USERS, create_app
from .dsl import Suite, TestCase

_VAR = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


@dataclass
class StepResult:
    method: str
    path: str
    status: int | None
    expected_status: int | None
    body: Any
    failures: list[str] = field(default_factory=list)


@dataclass
class TestResult:
    name: str
    criterion: str
    category: str
    passed: bool
    steps: list[StepResult]
    error: str | None = None

    def summary(self, max_body: int = 160) -> str:
        """Observation masking (Lecture 5): keep conclusions, truncate raw payloads."""
        lines = [f"test '{self.name}' ({self.criterion}, {self.category}): {'PASS' if self.passed else 'FAIL'}"]
        if self.error:
            lines.append(f"  error: {self.error}")
        for i, s in enumerate(self.steps, 1):
            body = json.dumps(s.body)[:max_body] if s.body is not None else "null"
            mark = "ok" if not s.failures else "; ".join(s.failures)
            lines.append(f"  step {i}: {s.method} {s.path} -> {s.status} (expected {s.expected_status}) {mark} | body {body}")
        return "\n".join(lines)


def _subst(value: Any, vars_: dict[str, Any]) -> Any:
    if isinstance(value, str):
        whole = _VAR.fullmatch(value)
        if whole:
            return vars_.get(whole.group(1), value)
        return _VAR.sub(lambda m: str(vars_.get(m.group(1), m.group(0))), value)
    if isinstance(value, dict):
        return {k: _subst(v, vars_) for k, v in value.items()}
    if isinstance(value, list):
        return [_subst(v, vars_) for v in value]
    return value


def _subset(expected: Any, actual: Any, path: str = "") -> list[str]:
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            return [f"{path or 'body'} expected object, got {type(actual).__name__}"]
        out = []
        for k, v in expected.items():
            if k not in actual:
                out.append(f"missing field {path + k}")
            else:
                out += _subset(v, actual[k], path + k + ".")
        return out
    if isinstance(expected, float) or isinstance(actual, float):
        try:
            if abs(float(expected) - float(actual)) > 0.01:
                return [f"{path.rstrip('.')}: expected {expected}, got {actual}"]
            return []
        except (TypeError, ValueError):
            pass
    if expected != actual:
        return [f"{path.rstrip('.')}: expected {expected!r}, got {actual!r}"]
    return []


def _items_match(items: Any, fields: dict) -> bool:
    return isinstance(items, list) and any(isinstance(i, dict) and not _subset(fields, i) for i in items)


def run_test(test: TestCase, bugs: set[str] | None = None) -> TestResult:
    client = TestClient(create_app(bugs), raise_server_exceptions=False)
    tokens: dict[str, str] = {}
    vars_: dict[str, Any] = {}
    results: list[StepResult] = []
    passed = True
    for step in test.steps:
        headers = dict(step.headers or {})
        if step.as_ != "anonymous":
            if step.as_ not in tokens:
                r = client.post("/auth/login", json={"username": step.as_, "password": USERS[step.as_]["password"]})
                tokens[step.as_] = r.json().get("token", "")
            headers["Authorization"] = f"Bearer {tokens[step.as_]}"
        path = _subst(step.path, vars_)
        try:
            r = client.request(step.method.upper(), path, json=_subst(step.json_, vars_),
                               params=_subst(step.query, vars_), headers=headers)
            try:
                body = r.json()
            except Exception:
                body = r.text[:200]
            status = r.status_code
        except Exception as exc:  # malformed request built from the test
            return TestResult(test.name, test.criterion, test.category, False, results, error=str(exc)[:200])
        res = StepResult(step.method.upper(), path, status, step.expect.status if step.expect else None, body)
        if step.expect:
            e = step.expect
            if status != e.status:
                res.failures.append(f"status {status} != {e.status}")
            if e.json_ is not None:
                res.failures += _subset(_subst(e.json_, vars_), body)
            if e.detail_contains and (not isinstance(body, dict) or e.detail_contains.lower() not in str(body.get("detail", "")).lower()):
                res.failures.append(f"detail does not contain {e.detail_contains!r}")
            items = body.get("items") if isinstance(body, dict) else None
            if e.items_contain and not _items_match(items, _subst(e.items_contain, vars_)):
                res.failures.append(f"items do not contain {e.items_contain}")
            if e.items_not_contain and _items_match(items, _subst(e.items_not_contain, vars_)):
                res.failures.append(f"items unexpectedly contain {e.items_not_contain}")
        for var, field_name in (step.save or {}).items():
            if isinstance(body, dict) and field_name in body:
                vars_[var] = body[field_name]
            else:
                res.failures.append(f"cannot save {var}: field {field_name!r} not in response")
        if res.failures:
            passed = False
        results.append(res)
    return TestResult(test.name, test.criterion, test.category, passed, results)


def run_suite(suite: Suite, bugs: set[str] | None = None) -> list[TestResult]:
    return [run_test(t, bugs) for t in suite.tests]
