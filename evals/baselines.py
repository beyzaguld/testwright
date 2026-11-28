"""Baselines for Table 2: what you get *without* the Testwright graph.

one_shot       today's n8n flow, unchanged: one prompt -> one file, no checks. Kept as-is so the
               numbers in the progress report can be reproduced.
one_shot_fair  the same single call, but the prompt states the two format rules the scorer relies on:
               `criterion` must be the criterion id (AC1, AC2, ...) and only the listed keys are allowed.
               Without these the original baseline lost whole suites to a single unknown key and
               scored 0% coverage because it wrote the criterion text instead of its id.
retry          a compute-matched "cheap agent": generate -> lint -> run in the sandbox -> feed the errors
               back -> regenerate, until the suite is clean and passes or the call/token budget runs out.
               No router, no planner, no critic, no memory, no fallbacks. This answers "would simply
               retrying with error feedback have been enough?"

Every baseline suite is scored twice:
  strict   exactly what the agent's suites must satisfy (the DSL schema + linter)
  lenient  unknown keys dropped, criterion text mapped to its id, tests that still do not validate
           dropped one by one instead of rejecting the whole file
"""
from __future__ import annotations

import json
import re
from typing import Any

import yaml
from pydantic import ValidationError

from testwright import prompts as P
from testwright.dsl import DSL_REFERENCE, Suite, TestCase
from testwright.linter import lint
from testwright.llm import LLM, extract_json
from testwright.sandbox import run_suite
from testwright.spec import default_spec

FAIR_RULES = """\
Format rules (the file is checked automatically):
- "criterion" must be exactly one of the criterion ids from the ticket ({ids}), not the criterion text.
- Use only the keys listed above. Unknown keys make the whole file invalid (for example, use "query" for
  query parameters, not "params").
- Every test needs name, criterion, category and steps.
"""


# ---------------------------------------------------------------------------------------------
# prompts

def _user_prompt(ticket: dict) -> str:
    spec = default_spec()
    eps = "\n".join(e.describe() for e in spec.endpoints)
    crit = "\n".join(f"{k}: {v}" for k, v in ticket["criteria"].items())
    return f"Ticket {ticket['id']}: {ticket['title']}\n{ticket.get('description', '')}\n{crit}\n\nEndpoints:\n{eps}"


def _system(ticket: dict, fair: bool) -> str:
    system = ("Write API tests for the ticket. Reply with JSON only: {\"ticket\": id, \"tests\": [ ... ]}.\n"
              + DSL_REFERENCE + P.DOMAIN_NOTES)
    if fair:
        system += FAIR_RULES.format(ids=", ".join(ticket["criteria"]))
    return system


def _to_yaml(parsed: Any, ticket_id: str) -> str | None:
    if isinstance(parsed, dict) and isinstance(parsed.get("tests"), list):
        parsed["ticket"] = ticket_id
        return yaml.safe_dump(parsed, sort_keys=False, allow_unicode=True)
    if isinstance(parsed, list):
        return yaml.safe_dump({"ticket": ticket_id, "tests": parsed}, sort_keys=False, allow_unicode=True)
    return None


# ---------------------------------------------------------------------------------------------
# one-shot

def one_shot(llm: LLM, ticket: dict, fair: bool = False) -> tuple[str | None, list[dict]]:
    """One call, no checks. Returns (suite_yaml or None, attempts log with the raw reply)."""
    raw = llm.text("baseline", "one_shot_fair" if fair else "one_shot", _system(ticket, fair),
                   _user_prompt(ticket), 3000)
    suite_yaml = _to_yaml(extract_json(raw), ticket["id"])
    return suite_yaml, [{"call": 1, "raw": raw, "extracted": suite_yaml is not None, "suite_yaml": suite_yaml}]


# ---------------------------------------------------------------------------------------------
# retry loop (compute-matched)

def check(suite_yaml: str | None, ticket: dict, build: set[str]) -> tuple[bool, str]:
    """Same gates the agent uses, as plain feedback text: linter, then the sandbox on `build`."""
    if suite_yaml is None:
        return False, "Your reply did not contain a JSON object with a \"tests\" list."
    suite, issues = lint(suite_yaml, set(ticket["criteria"]))
    blocking = [i for i in issues if i.blocking]
    if suite is None or blocking:
        return False, "Linter errors:\n" + "\n".join(f"- {i}" for i in (blocking or issues))
    results = run_suite(suite, build)
    failed = [r for r in results if not r.passed]
    if failed:
        return False, "These tests failed when run against the API:\n" + "\n".join(r.summary() for r in failed)
    return True, "ok"


def retry(llm: LLM, ticket: dict, build: set[str], max_calls: int = 6,
          token_budget: int = 7_400) -> tuple[str | None, list[dict]]:
    """Generate, check, feed the errors back. Stops when the suite is clean and passes on `build`,
    after `max_calls` calls, or once `token_budget` tokens have been used (checked before each call).
    Returns the last suite that parsed, and the attempts log."""
    system = _system(ticket, fair=True)
    base_user = _user_prompt(ticket)
    user = base_user
    last_good: str | None = None
    attempts: list[dict] = []
    for call in range(1, max_calls + 1):
        if call > 1 and llm.trace is not None and llm.trace.tokens >= token_budget:
            break
        raw = llm.text("baseline", "retry", system, user, 3000)
        suite_yaml = _to_yaml(extract_json(raw), ticket["id"])
        ok, feedback = check(suite_yaml, ticket, build)
        if suite_yaml is not None and lint(suite_yaml, set(ticket["criteria"]))[0] is not None:
            last_good = suite_yaml
        attempts.append({"call": call, "raw": raw, "extracted": suite_yaml is not None, "ok": ok,
                         "suite_yaml": suite_yaml, "feedback": feedback[:2000]})
        if ok:
            break
        previous = suite_yaml if suite_yaml is not None else raw
        user = (f"{base_user}\n\nYour previous file:\n{previous[:4000]}\n\n{feedback[:2500]}\n\n"
                "Fix the problems and reply with the complete corrected JSON file.")
    return last_good, attempts


# ---------------------------------------------------------------------------------------------
# lenient scoring

_ALLOWED = {
    "test": set(TestCase.model_fields),
    "step": {"as", "method", "path", "json", "query", "headers", "expect", "save"},
    "expect": {"status", "json", "detail_contains", "items_contain", "items_not_contain"},
}
_AC_ID = re.compile(r"\bAC\s*-?\s*(\d+)\b", re.I)


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


def map_criterion(value: Any, criteria: dict[str, str]) -> str | None:
    """Map what the model wrote in `criterion` to a criterion id, or None if it cannot be matched."""
    if value is None:
        return None
    s = str(value).strip()
    if s in criteria:
        return s
    m = _AC_ID.search(s)
    if m and f"AC{m.group(1)}" in criteria:
        return f"AC{m.group(1)}"
    ns = _norm(s)
    if len(ns) >= 12:
        for cid, text in criteria.items():
            nt = _norm(text)
            if ns in nt or nt in ns:
                return cid
    return None


def lenient_normalize(suite_yaml: str | None, ticket: dict) -> tuple[str | None, dict]:
    """Repair format slips without touching what a test checks. Returns (suite_yaml, repair stats)."""
    stats = {"dropped_keys": 0, "criteria_mapped": 0, "tests_dropped": 0}
    if suite_yaml is None:
        return None, stats
    data = yaml.safe_load(suite_yaml)
    tests = data.get("tests") if isinstance(data, dict) else None
    if not isinstance(tests, list):
        return None, stats
    kept = []
    for i, t in enumerate(tests, 1):
        if not isinstance(t, dict):
            stats["tests_dropped"] += 1
            continue
        t = dict(t)
        for k in list(t):
            if k not in _ALLOWED["test"]:
                t.pop(k)
                stats["dropped_keys"] += 1
        t.setdefault("name", f"test {i}")
        t.setdefault("category", "happy_path")  # category is a label only; the runner ignores it
        mapped = map_criterion(t.get("criterion"), ticket["criteria"])
        if mapped and mapped != t.get("criterion"):
            stats["criteria_mapped"] += 1
        t["criterion"] = mapped or str(t.get("criterion") or "unmapped")
        steps = []
        for st in t.get("steps") or []:
            if not isinstance(st, dict):
                continue
            st = dict(st)
            for k in list(st):
                if k not in _ALLOWED["step"]:
                    st.pop(k)
                    stats["dropped_keys"] += 1
            if isinstance(st.get("save"), dict):
                bad = [k for k, v in st["save"].items() if not isinstance(v, str)]
                for k in bad:
                    st["save"].pop(k)
                    stats["dropped_keys"] += 1
            if isinstance(st.get("expect"), dict):
                ex = dict(st["expect"])
                for k in list(ex):
                    if k not in _ALLOWED["expect"]:
                        ex.pop(k)
                        stats["dropped_keys"] += 1
                st["expect"] = ex
            steps.append(st)
        t["steps"] = steps
        try:
            TestCase.model_validate(t)
        except ValidationError:
            stats["tests_dropped"] += 1
            continue
        kept.append(t)
    out = {"ticket": ticket["id"], "tests": kept}
    Suite.model_validate(out)
    return yaml.safe_dump(out, sort_keys=False, allow_unicode=True), stats


def detects_bug(suite_yaml: str | None, ticket: dict, build: set[str]) -> bool:
    """True if the suite catches the bug: some test passes on the clean build and fails on `build`."""
    if not suite_yaml:
        return False
    suite, _ = lint(suite_yaml, set(ticket["criteria"]))
    if suite is None or not suite.tests:
        return False
    clean, buggy = run_suite(suite), run_suite(suite, build)
    return any(c.passed and not b.passed for c, b in zip(clean, buggy))


def attempts_json(attempts: list[dict]) -> str:
    return json.dumps(attempts, indent=2, ensure_ascii=False)

