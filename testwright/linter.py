"""Zero-token test-file linter (Lecture 2: deterministic gates before LLM calls).

Works on the parsed tree of the suite. Its messages double as the fix_instruction
for the Tier 1 fast-patch loop.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import yaml
from pydantic import ValidationError

from .dsl import METHODS, Suite, TestCase
from .spec import Spec, default_spec

_SECRET = re.compile(r"(bearer\s+\S+|tok-[a-z]+-\d+|-pass\b)", re.I)
_VAR = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


@dataclass
class Issue:
    rule: str
    test: str | None
    message: str
    blocking: bool = True  # False = needs human approval rather than a fix

    def __str__(self) -> str:
        where = f"[{self.test}] " if self.test else ""
        return f"{self.rule} {where}{self.message}"


def _walk_strings(value: Any):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from _walk_strings(v)
    elif isinstance(value, list):
        for v in value:
            yield from _walk_strings(v)


def _assertions(test: TestCase) -> list[tuple[int, Any]]:
    out = []
    for step in test.steps:
        if step.expect:
            out.append((step.expect.status, step.expect.model_dump(by_alias=True, exclude_none=True)))
    return out


def lint_test(test: TestCase, criteria: set[str], spec: Spec) -> list[Issue]:
    issues: list[Issue] = []
    if criteria and test.criterion not in criteria:
        issues.append(Issue("L003", test.name, f"criterion {test.criterion!r} is not one of {sorted(criteria)}"))
    if not any(s.expect for s in test.steps):
        issues.append(Issue("L002", test.name, "test has no assertion; add expect.status to at least one step"))
    saved: set[str] = set()
    for i, step in enumerate(test.steps, 1):
        if step.method.upper() not in METHODS:
            issues.append(Issue("L004", test.name, f"step {i}: unknown method {step.method}"))
        elif spec.find(step.method, step.path) is None:
            issues.append(Issue("L004", test.name, f"step {i}: {step.method} {step.path} is not in the OpenAPI spec"))
        for header in (step.headers or {}):
            if header.lower() == "authorization":
                issues.append(Issue("L005", test.name, f"step {i}: do not set Authorization; use 'as: <user>'"))
        login_call = step.path.startswith("/auth/login")
        for s in _walk_strings(step.model_dump(by_alias=True, exclude_none=True)):
            if _SECRET.search(s) and not login_call:
                issues.append(Issue("L005", test.name, f"step {i}: hardcoded token or password {s!r}"))
            for var in _VAR.findall(s):
                if var not in saved:
                    issues.append(Issue("L008", test.name, f"step {i}: variable ${{{var}}} is used before it is saved"))
        saved |= set((step.save or {}).keys())
    return issues


def lint(suite_data: str | dict, criteria: set[str] | None = None, spec: Spec | None = None,
         previous: Suite | None = None) -> tuple[Suite | None, list[Issue]]:
    """Return (parsed suite or None, issues). Blocking issues must be fixed before running."""
    spec = spec or default_spec()
    criteria = set(criteria or ())
    try:
        data = yaml.safe_load(suite_data) if isinstance(suite_data, str) else suite_data
        suite = Suite.model_validate(data)
    except (yaml.YAMLError, ValidationError, TypeError) as exc:
        msg = str(exc).replace("\n", " ")[:400]
        return None, [Issue("L001", None, f"file does not parse as a test suite: {msg}")]

    issues: list[Issue] = []
    names = [t.name for t in suite.tests]
    for dup in {n for n in names if names.count(n) > 1}:
        issues.append(Issue("L007", dup, "duplicate test name"))
    if not suite.tests:
        issues.append(Issue("L002", None, "suite has no tests"))
    for test in suite.tests:
        issues += lint_test(test, criteria, spec)

    # L009: a retry may not delete or weaken an assertion that came from a criterion.
    if previous is not None:
        now = {t.name: t for t in suite.tests}
        for old in previous.tests:
            new = now.get(old.name)
            if new is None:
                issues.append(Issue("L009", old.name, "test from the previous version was deleted", blocking=False))
                continue
            old_status = [s for s, _ in _assertions(old)]
            new_status = [s for s, _ in _assertions(new)]
            if old_status and old_status[-1] != (new_status[-1] if new_status else None):
                issues.append(Issue("L009", old.name,
                                    f"final expected status changed {old_status[-1]} -> {new_status[-1] if new_status else None}",
                                    blocking=False))
    return suite, issues
