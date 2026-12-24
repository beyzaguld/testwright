r"""The Testwright agent graph (LangGraph).

START -> gate -> router --new_feature/bug_fix/change_existing--> planner (ReAct) --Send--> workers --> assemble
                       \--access_control--> rules (extract + deterministic matrix) ---------------> assemble
                       \--no_test_needed--> close        \--human_review--> escalate
assemble -> lint --blocking--> fix -> lint ... -> run (sandbox) -> critic
critic --test_bug, iter<3--> fix      (Tier 1: fast grounded patch)
critic --still failing--> reflect --lesson to memory, reset--> planner   (Tier 2: Reflexion, trials<3)
critic --pass / product_bug--> outcome (tier-2 tools -> approval queue)
"""
from __future__ import annotations

import json
import operator
import os
import re
from dataclasses import dataclass, field
from typing import Annotated, Any, TypedDict

import yaml
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from . import prompts as P
from .dsl import DSL_REFERENCE, Suite, TestCase, to_yaml
from .hitl import ApprovalQueue
from .linter import lint, lint_test
from .llm import LLM, Backend, extract_json
from .memory import EpisodicMemory, Lesson, Scratchpad
from .sandbox import TestResult, run_suite
from .spec import PRECONDITION_ERRORS, build_valid_payload, compose_steps, default_spec, setup_steps
from .tools import PLANNER_TOOLS, TOOLS, ToolBox
from .trace import BudgetExceeded, Event, Trace

ROUTES = ("new_feature", "bug_fix", "change_existing", "access_control", "no_test_needed", "human_review")
CATEGORIES = ("happy_path", "negative", "auth", "boundary", "scenario", "regression")
TIERS = ("S", "M", "L")
RESET = "__RESET__"

SUBMIT_PLAN = {
    "name": "submit_plan",
    "description": "Submit the final test plan. Call once, after looking up what you need.",
    "parameters": {
        "type": "object",
        "required": ["plan"],
        "properties": {"plan": {"type": "array", "items": {
            "type": "object",
            "required": ["id", "criterion", "category", "endpoint", "goal", "expected_status"],
            "properties": {
                "id": {"type": "string", "description": "C1, C2, ..."},
                "criterion": {"type": "string", "description": "acceptance criterion id, e.g. AC1"},
                "category": {"type": "string", "enum": ["happy_path", "negative", "auth", "boundary", "scenario", "regression"]},
                "endpoint": {"type": "string", "description": "METHOD /path exactly as in the spec"},
                "goal": {"type": "string", "description": "what this test proves"},
                "expected_status": {"type": "integer"},
                "update_of": {"type": "string", "description": "name of an existing test this case updates (change_existing only)"},
                "file": {"type": "string", "description": "file of that existing test"},
            }}}},
    },
}


_TEST_ARG = {"type": "object", "required": ["test"], "properties": {
    "test": {"type": "object", "description": "the whole JSON test: name, steps"}}}
WORKER_REACT_TOOLS = [
    {"name": "run_test", "description": "Run your draft test in the sandbox and see what every step really returned.",
     "parameters": _TEST_ARG},
    {"name": "submit_test", "description": "Hand in a test that still fails, only when the test is right and the API "
                                           "does not do what the criterion says.", "parameters": _TEST_ARG},
]


def merge_cases(old: list, new: list) -> list:
    """Reducer for worker fan-in: concurrent appends, plus an explicit reset between trials."""
    if new and new[0] == RESET:
        return list(new[1:])
    return (old or []) + new


class State(TypedDict, total=False):
    ticket: dict
    build_bugs: list[str]          # the build under test (eval injects planted bugs here)
    before_fix_bugs: list[str]     # the previous build, for bug_fix reproduction checks
    route: str
    route_confidence: float
    route_reason: str
    model_tier: str
    scratchpad: dict
    context: str
    plan: list[dict]
    cases: Annotated[list, merge_cases]
    replaced_tests: Annotated[list, merge_cases]  # previous versions of existing tests being updated
    suite_yaml: str
    lint_issues: list[str]
    needs_approval: list[str]
    results: list[dict]
    verdicts: list[dict]
    iteration: int
    trial: int
    blocked_hide_attempts: int
    rechecked: list[str]           # tests whose "product bug" evidence already survived one repair attempt
    failure_signature: str         # loop detection: identical failures twice in a row = no progress
    no_progress: bool
    skeleton_swapped: bool         # the deterministic skeleton swap was already used in this trial
    lessons: list[str]
    outcome: dict
    log: Annotated[list, operator.add]


@dataclass
class Config:
    max_iterations: int = 3
    max_trials: int = 3
    planner_max_tools: int = 4
    worker_mode: str = field(default_factory=lambda: os.environ.get("TW_WORKER", "one_shot"))  # or "react"
    worker_max_turns: int = 5
    token_budget: int = 80_000
    temperature: float = 0.0
    route_tier: dict = field(default_factory=lambda: {
        "router": "S", "new_feature": "M", "bug_fix": "S", "change_existing": "M", "access_control": "S"})


@dataclass
class Runtime:
    """Everything nodes need that is not graph state: models per tier, tools, memory, queue, trace."""
    backends: dict[str, Backend]   # tier -> backend
    trace: Trace
    tools: ToolBox
    memory: EpisodicMemory
    queue: ApprovalQueue
    config: Config = field(default_factory=Config)

    def llm(self, tier: str) -> LLM:
        return LLM(self.backends.get(tier) or self.backends["M"], self.trace, self.config.temperature)


# ---------------------------------------------------------------------------------------------
# helpers

def ticket_text(t: dict) -> str:
    crit = "\n".join(f"{k}: {v}" for k, v in t["criteria"].items())
    return f"{t['id']}: {t['title']}\n{t.get('description', '').strip()}\nAcceptance criteria:\n{crit}"


HTTP_CODES = {200, 201, 202, 204, 301, 302, 304, 400, 401, 403, 404, 405, 409, 410, 415, 422, 429, 500, 502, 503}


def statuses_in(text: str) -> set[int]:
    """HTTP status codes mentioned in a text (a whitelist, so ids like 'order 100' are not statuses)."""
    return {int(m) for m in re.findall(r"\b(\d{3})\b", text) if int(m) in HTTP_CODES}


def final_status(test: dict) -> int | None:
    for step in reversed(test.get("steps", [])):
        if isinstance(step, dict) and isinstance(step.get("expect"), dict) and "status" in step["expect"]:
            return step["expect"]["status"]
    return None


def normalize_test(raw: Any, case: dict) -> dict | None:
    """Coerce a model reply into a test dict and fill fields the case already fixes."""
    if isinstance(raw, list) and raw and isinstance(raw[0], dict):
        raw = raw[0]
    if not isinstance(raw, dict):
        return None
    if "tests" in raw and isinstance(raw["tests"], list) and raw["tests"]:
        raw = raw["tests"][0]
    if "steps" not in raw and "method" in raw:
        raw = {"steps": [raw]}
    test = {k: raw[k] for k in ("name", "criterion", "category", "steps") if k in raw}
    name = str(test.get("name") or "")
    if not name or re.fullmatch(r"C\d+|test\d*|AC\d+", name, re.I):
        name = f"{case['criterion']}: {case.get('goal') or case['id']}"
    test["name"] = name[:80]
    test["criterion"] = case["criterion"]
    test["category"] = case.get("category") if case.get("category") in CATEGORIES else "happy_path"
    if case.get("update_of"):
        test["name"] = case["update_of"]
    steps = test.get("steps") or []
    clean = []
    for s in steps if isinstance(steps, list) else []:
        if not isinstance(s, dict):
            continue
        s = {k: v for k, v in s.items()
             if k in ("as", "method", "path", "json", "query", "headers", "expect", "save") and v not in (None, {}, "")}
        if isinstance(s.get("expect"), dict):
            s["expect"] = {k: v for k, v in s["expect"].items()
                           if k in ("status", "json", "detail_contains", "items_contain", "items_not_contain")
                           and v not in (None, {}, "")}
            if isinstance(s["expect"].get("status"), str) and s["expect"]["status"].isdigit():
                s["expect"]["status"] = int(s["expect"]["status"])
        if s.get("as") in (None, "", "none", "None"):
            s.pop("as", None)
        clean.append(s)
    test["steps"] = clean
    return test if clean else None


def validate_test(test: dict) -> list[str]:
    try:
        t = TestCase.model_validate(test)
    except Exception as exc:
        return [str(exc).replace("\n", " ")[:300]]
    return [str(i) for i in lint_test(t, set(), default_spec()) if i.rule in ("L002", "L004", "L005", "L008")]


def plan_argument(args: Any) -> Any:
    """Accept the shapes small models use for submit_plan: {"plan": [...]}, {"plan": "<json>"},
    {"cases": [...]}, a bare list, or a single case object."""
    if isinstance(args, list):
        return args
    if not isinstance(args, dict):
        return None
    plan = args.get("plan", args.get("cases", args.get("test_plan")))
    if isinstance(plan, str):
        plan = extract_json(plan)
    if isinstance(plan, dict):
        plan = plan.get("plan") or plan.get("cases") or [plan]
    if plan is None and {"criterion", "endpoint"} <= set(args):
        plan = [args]
    return plan


def evidence_for(failures: list[str], criterion_text: str) -> tuple[list[str], list[str]]:
    """Split runner failures into product-bug evidence (the criterion states the expected value)
    and unstated assertions (the test checks something the criterion never mentions)."""
    crit = criterion_text.lower()
    evidence, unstated = [], []
    for f in failures:
        f = str(f)
        m = re.match(r"status (\d+) != (\d+)", f)
        if m:
            (evidence if int(m.group(2)) in statuses_in(criterion_text) else unstated).append(
                f"expected status {m.group(2)}, got {m.group(1)}")
            continue
        m = re.match(r"detail does not contain '(.+)'", f)
        if m:
            # Only a message the ticket quotes is evidence; words that merely occur in the prose are not.
            quoted = [q.lower() for q in re.findall(r'"([^"]+)"', criterion_text)]
            stated = any(m.group(1).lower() in q or q in m.group(1).lower() for q in quoted)
            (evidence if stated else unstated).append(f"message {m.group(1)!r}")
            continue
        m = re.match(r"(.+?): expected (.+?), got (.+)", f)
        if m:
            val = m.group(2).strip("'\"")
            (evidence if val.lower() in crit else unstated).append(f"{m.group(1)} = {val}")
            continue
        m = re.match(r"missing field (.+)", f)
        if m:
            (evidence if m.group(1).split(".")[-1].lower() in crit else unstated).append(f"field {m.group(1)}")
            continue
        m = re.match(r"items (?:do not|unexpectedly) contain (.+)", f)
        if m:
            vals = re.findall(r":\s*'?([^,'}]+)", m.group(1))
            stated = any(v.strip().lower() in crit for v in vals) or "${" in m.group(1)
            (evidence if stated else unstated).append(f"items {m.group(1)}")
            continue
        unstated.append(f)
    return evidence, unstated


def criterion_literals(text: str) -> set[str]:
    """Concrete values a test for this criterion should use: numbers (not status codes), CODES, ids."""
    status = {str(s) for s in statuses_in(text)}
    lits = {_num(n) for n in re.findall(r"(?<![\w.])(\d+(?:\.\d+)?)(?![\w.])", text) if n not in status}
    lits |= set(re.findall(r"\b([A-Z][A-Z0-9]{3,})\b", text))
    return lits


def _num(n: str) -> str:
    """Canonical number text, so 30 and 30.0 count as the same literal."""
    return n.rstrip("0").rstrip(".") if "." in n else n


def literals_used(lits: set[str], blob: str) -> set[str]:
    present = {_num(n) for n in re.findall(r"(?<![\w.])(\d+(?:\.\d+)?)(?![\w.])", blob)}
    present |= set(re.findall(r"\b([A-Z][A-Z0-9]{3,})\b", blob))
    return lits & present


def stated_outcomes(criterion_text: str) -> dict:
    """Outcomes a criterion states beyond the status code, as DSL assertions for the checked step."""
    out: dict = {}
    m = re.search(r"\btotal (?:of |is )?(\d+(?:\.\d+)?)", criterion_text)
    if m:
        out.setdefault("json", {})["total"] = float(m.group(1))
    m = re.search(r'status "(\w+)"', criterion_text)
    if m:
        out.setdefault("json", {})["status"] = m.group(1)
    m = re.search(r'message (?:containing|that contains|with) "([^"]+)"', criterion_text)
    if m:
        out["detail_contains"] = m.group(1)
        return out
    neg = re.search(r"(?:does not|doesn't) (?:return|contain|show|include|list) (?:the )?([A-Z][a-z]+(?: [a-z]+)?)",
                    criterion_text)
    if neg:
        out["items_not_contain"] = {"name": neg.group(1)}
    else:
        pos = re.search(r"\b(?:returns|contains|shows|includes|lists) (?:the )?([A-Z][a-z]+(?: [a-z]+)?)", criterion_text)
        if pos:
            out["items_contain"] = {"name": pos.group(1)}
    if "items_contain" not in out and "items_not_contain" not in out and compose_steps(criterion_text) \
            and re.search(r"\b(contains?|appears?|shows?|includes?|lists?)\b", criterion_text) \
            and re.search(r"\border\b", criterion_text):
        # Scenario criteria talk about "that order": the order saved by the place-order step.
        negated = re.search(r"(?:does not|doesn't|do not) (?:contain|appear|show|include|list)", criterion_text)
        out["items_not_contain" if negated else "items_contain"] = {"id": "${oid}"}
    return out


def criterion_endpoint(criterion_text: str) -> str | None:
    """The endpoint a criterion points at: one it names ("GET /orders") or a sub-resource action it
    describes ("Cancelling ..." -> POST /orders/{order_id}/cancel). None when the text is not specific."""
    spec = default_spec()
    m = re.search(r"\b(GET|POST|PUT|PATCH|DELETE) (/[\w/{}$]*)", criterion_text)
    if m:
        ep = spec.find(m.group(1), m.group(2))
        return ep.key if ep else None
    for ep in spec.endpoints:
        segs = ep.path.strip("/").split("/")
        if len(segs) >= 3 and segs[-2].startswith("{") and not segs[-1].startswith("{") \
                and re.search(rf"\b{re.escape(segs[-1][:5])}", criterion_text, re.I):
            return ep.key
    return None


def criterion_query(criterion_text: str, endpoint_key: str) -> dict:
    """Query parameters of the endpoint that the criterion names with a value (max_price 30, status=active)."""
    ep = default_spec().get(endpoint_key)
    out = {}
    for p in (ep.params if ep else []):
        if p.get("in") != "query":
            continue
        m = re.search(rf"\b{re.escape(p['name'])}\s*(?:=|of|is)?\s*([\w.]+)", criterion_text)
        if m:
            v = m.group(1).rstrip(".")
            out[p["name"]] = (float(v) if "." in v else int(v)) if re.fullmatch(r"\d+(\.\d+)?", v) else v
    return out


def missing_query(test: dict, criterion_text: str) -> dict:
    steps = test.get("steps") or []
    if not steps:
        return {}
    last = steps[-1]
    ep = default_spec().find(last.get("method", ""), str(last.get("path", "")).split("?")[0])
    if ep is None:
        return {}
    want = criterion_query(criterion_text, ep.key)
    sent = {k: str(v) for k, v in (last.get("query") or {}).items()}
    if "?" in str(last.get("path", "")):
        sent.update(dict(kv.split("=", 1) for kv in str(last["path"]).split("?", 1)[1].split("&") if "=" in kv))
    return {k: v for k, v in want.items() if _num(str(sent.get(k, ""))) != _num(str(v))}


def missing_outcomes(test: dict, criterion_text: str) -> dict:
    want = stated_outcomes(criterion_text)
    last = (test.get("steps") or [{}])[-1].get("expect") or {}
    missing = {}
    for key, val in want.items():
        if key == "json":
            have = last.get("json") or {}
            miss = {k: v for k, v in val.items() if k not in have or _num(str(have[k])) != _num(str(v))}
            if miss:
                missing["json"] = miss
        elif last.get(key) != val:
            missing[key] = val
    return missing


def alignment_problems(test: dict, case: dict | None, criterion_text: str) -> list[str]:
    """Deterministic check that a test actually exercises its criterion (catches copied examples)."""
    if not case or not test.get("steps"):
        return []
    problems = []
    last = test["steps"][-1]
    method, _, path = case["endpoint"].partition(" ")
    ep = default_spec().find(last.get("method", ""), str(last.get("path", "")))
    named = ep is not None and re.search(rf"{ep.method} {re.escape(ep.path.split('{')[0].rstrip('/'))}\b", criterion_text)
    if ep is None or (ep.key != case["endpoint"] and not named):
        problems.append(f"the last step must call {case['endpoint']} (the endpoint of this case)")
    want = case.get("expected_status")
    got = final_status(test)
    if want and got != want and want in statuses_in(criterion_text):
        problems.append(f"the last step must expect status {want} as the criterion says")
    lits = criterion_literals(criterion_text)
    if lits:
        blob = json.dumps(test.get("steps", []))
        used = literals_used(lits, blob)
        if len(used) * 2 < len(lits):
            problems.append(f"use the values from the criterion: {sorted(lits - used)}")
    miss = missing_outcomes(test, criterion_text)
    if miss:
        problems.append(f"assert the outcome the criterion states in the last step: {json.dumps(miss)}")
    last_expect = test["steps"][-1].get("expect") or {}
    if (final_status(test) or 0) >= 400 and ({"items_contain", "items_not_contain"} & set(last_expect)):
        problems.append("error responses carry a 'detail' message, not items: use detail_contains")
    q = missing_query(test, criterion_text)
    if q:
        problems.append(f"send the query parameters the criterion names in the last step: \"query\": {json.dumps(q)}")
    return problems


# A single value, not a list or an object: a whole items list copied into a test is noise, not a requirement.
VALUE_MISMATCH = re.compile(r"([\w.]+): expected ([^\[{].*), got (.+)")


def adopted_values(test: dict, contested: dict) -> list[str]:
    """Values the worker expected, the API contradicted, and the new draft changed or dropped.

    Taking over what the API returned would make a wrong API look right (a doubly applied discount, for example).
    """
    last = ((test.get("steps") or [{}])[-1].get("expect") or {}).get("json") or {}
    out = []
    for name, value in contested.items():
        cur: Any = last
        for part in name.split("."):
            cur = cur.get(part) if isinstance(cur, dict) else None
        if str(cur) != str(value):
            out.append(f"keep {name} = {value}")
    return out


def unstated_failures(run_text: str, criterion_text: str) -> list[str]:
    """Failures in a sandbox report that the criterion does not state, so the test is wrong, not the product.

    Only the last step can carry product evidence; a failing setup step is always the test's own mistake.
    """
    steps = re.findall(r"^  step (\d+): .*?\(expected [^)]*\) (.*) \| body ", run_text, re.M)
    if not steps:
        return ["the test did not run: " + run_text[:200]]
    crit = criterion_text.lower()
    stated = stated_outcomes(criterion_text)
    out = []
    for i, (num, marks) in enumerate(steps):
        if marks == "ok":
            continue
        for f in marks.split("; "):
            status = re.fullmatch(r"status \S+ != (\d+)", f)
            detail = re.fullmatch(r"detail does not contain ['\"](.*)['\"]", f)
            field_name = re.match(r"([\w.]+):", f)
            ok = i == len(steps) - 1 and (
                (status and int(status.group(1)) in statuses_in(criterion_text))
                or (detail and detail.group(1).lower() in crit)
                or (f.startswith("items ") and ({"items_contain", "items_not_contain"} & set(stated)))
                or (field_name and field_name.group(1).split(".")[0] in (stated.get("json") or {}))
                or VALUE_MISMATCH.fullmatch(f))
            if not ok:
                out.append(f"step {num}: {f}")
    return out


def needs_setup(criterion_text: str) -> bool:
    """The fixture is skipped when the criterion is about the missing precondition itself."""
    return not re.search(r"empty cart|cart is empty|without (adding|items)|not logged|anonymous", criterion_text, re.I)


def skeleton_test(case: dict, criterion_text: str = "") -> dict:
    """Deterministic fallback when the model cannot produce a valid test: fixture setup + one checked call."""
    method, _, path = case["endpoint"].partition(" ")
    statuses = {str(s) for s in statuses_in(criterion_text)}
    ids = [i for i in re.findall(r"\b(\d{2,4})\b", criterion_text) if i not in statuses]
    user = "alice"
    for who in ("admin", "bob", "alice", "anonymous"):
        if re.search(rf"\b{who}\b", criterion_text, re.I):
            user = who
            break
    setup = setup_steps(case["endpoint"], user if user != "anonymous" else "alice") if needs_setup(criterion_text) else []
    actions = compose_steps(criterion_text, user if user != "anonymous" else "alice")
    target = "GET /orders" if re.search(r"GET /orders\b(?!/)", criterion_text) else case["endpoint"]
    if actions and target in ("GET /orders", "GET /orders/{order_id}"):
        # Scenario: the criterion's actions come first, then the checked call refers to the saved order.
        final = {"as": user if user != "anonymous" else "alice", "method": "GET",
                 "path": "/orders" if target == "GET /orders" else "/orders/${oid}",
                 "expect": {"status": 200 if target != case["endpoint"] else int(case.get("expected_status") or 200)}}
        if "status=active" in criterion_text or "active" in criterion_text.lower():
            final["query"] = {"status": "active"}
        if target == "GET /orders":
            negated = re.search(r"(does not|doesn't|not) (contain|appear|show|include|list)", criterion_text, re.I)
            final["expect"]["items_not_contain" if negated else "items_contain"] = {"id": "${oid}"}
        return {"name": f"{case['criterion']}: {case.get('goal', case['id'])}"[:80], "criterion": case["criterion"],
                "category": "scenario", "steps": actions + [final]}
    if "{" in path:
        if ids:
            path = re.sub(r"\{[^}]+\}", ids[0], path)
            setup = [s for s in setup if "save" not in s and s["path"] != "/orders"] if setup else []
            setup = [] if case["endpoint"] != "POST /orders" else setup
        elif any("save" in s for s in setup):
            path = re.sub(r"\{[^}]+\}", "${oid}", path)
        else:
            path = re.sub(r"\{[^}]+\}", "1", path)
    ep = default_spec().find(method, path)
    step = {"method": method, "path": path, "expect": {"status": int(case.get("expected_status") or 200)}}
    if criterion_query(criterion_text, case["endpoint"]):
        step["query"] = criterion_query(criterion_text, case["endpoint"])
    want = stated_outcomes(criterion_text)
    if "json" in want and case["endpoint"] != "GET /products":
        step["expect"]["json"] = want["json"]
    for key in ("items_contain", "items_not_contain"):
        if key in want and "${" not in json.dumps(want[key]):
            step["expect"][key] = want[key]
    if user != "anonymous" and (ep is None or ep.auth or user in criterion_text.lower()):
        step["as"] = user
    if ep and ep.body_schema:
        body = build_valid_payload(ep.body_schema)
        for name in body:
            m = re.search(rf"{name}\s+(-?\d+(?:\.\d+)?)", criterion_text, re.I)
            if m:
                body[name] = float(m.group(1)) if "." in m.group(1) else int(m.group(1))
        step["json"] = body
    code = re.search(r"\b([A-Z][A-Z0-9]{3,})\b", criterion_text)
    if case["endpoint"] == "POST /orders" and code:
        step["json"] = {"discount_code": code.group(1)}
    return {"name": f"{case['criterion']}: {case.get('goal', case['id'])}"[:80], "criterion": case["criterion"],
            "category": case.get("category", "happy_path"), "steps": setup + [step]}


def auto_repair(test: dict, verdict: dict, criterion_text: str, endpoint_key: str | None) -> dict | None:
    """Deterministic repairs tried before asking the LLM fixer (cheaper and cannot hallucinate)."""
    t = json.loads(json.dumps(test))
    changed = False
    crit = criterion_text.lower()
    if verdict.get("source") == "rule:unstated_assertion":
        for step in t["steps"]:
            e = step.get("expect") or {}
            if e.get("detail_contains") and e["detail_contains"].lower() not in crit:
                e.pop("detail_contains")
                changed = True
            if isinstance(e.get("json"), dict):
                kept = {k: v for k, v in e["json"].items() if str(v).lower() in crit}
                if kept != e["json"]:
                    e["json"] = kept
                    if not kept:
                        e.pop("json")
                    changed = True
            if "status" in e and e["status"] not in statuses_in(criterion_text) and step is t["steps"][-1] \
                    and "expected status" in verdict.get("reason", "") and statuses_in(criterion_text):
                e["status"] = sorted(statuses_in(criterion_text))[0]
                changed = True
            got = re.search(r"expected status (\d+), got (\d+)", verdict.get("reason", ""))
            if got and step is t["steps"][-1] and not statuses_in(criterion_text) \
                    and int(got.group(1)) // 100 == int(got.group(2)) // 100 == 2:
                # The criterion states no status: any success code of the same class is acceptable.
                e["status"] = int(got.group(2))
                changed = True
    if verdict.get("source") == "rule:unstated_assertion":
        for step in t["steps"]:
            e = step.get("expect") or {}
            for key in ("items_contain", "items_not_contain"):
                vals = e.get(key)
                if isinstance(vals, dict) and not any(str(v).lower() in crit or "${" in str(v) for v in vals.values()):
                    e.pop(key)
                    changed = True
    if verdict.get("source") == "rule:no_detail_field":
        for step in t["steps"]:
            e = step.get("expect") or {}
            x = e.pop("detail_contains", None)
            if x:
                changed = True
                if x.lower() in crit:
                    negated = re.search(rf"(does not|doesn't|not)\s+\w+[^.]*?{re.escape(x.lower())}", crit)
                    e["items_not_contain" if negated else "items_contain"] = {"name": x}
    if verdict.get("source") == "rule:alignment" and "assert the outcome" in verdict.get("reason", ""):
        miss = missing_outcomes(t, criterion_text)
        if miss and t["steps"]:
            e = t["steps"][-1].setdefault("expect", {"status": 200})
            for key, val in miss.items():
                if key == "json":
                    e.setdefault("json", {}).update(val)
                else:
                    e[key] = val
            changed = True
    if verdict.get("source") == "rule:alignment" and "not items" in verdict.get("reason", "") and t["steps"]:
        e = t["steps"][-1].setdefault("expect", {})
        for key in ("items_contain", "items_not_contain"):
            vals = e.pop(key, None)
            if isinstance(vals, dict) and key == "items_contain":
                stated = [str(v) for v in vals.values() if str(v).lower() in crit]
                if stated:
                    e["detail_contains"] = stated[0]
        want = stated_outcomes(criterion_text).get("detail_contains")
        if want:
            e["detail_contains"] = want
        changed = True
    if verdict.get("source") == "rule:alignment" and "query parameters" in verdict.get("reason", "") and t["steps"]:
        q = missing_query(t, criterion_text)
        if q:
            last = t["steps"][-1]
            last["path"] = str(last.get("path", "")).split("?")[0]
            last["query"] = {**(last.get("query") or {}), **q}
            changed = True
    reason = verdict.get("reason", "")
    if ("cart is empty" in reason or "status 400" in reason or "cannot save" in reason) and endpoint_key \
            and needs_setup(criterion_text):
        last = t["steps"][-1]
        fixture = setup_steps(endpoint_key, last.get("as", "alice"))
        has_cart = any(s.get("path") == "/cart/items" for s in t["steps"][:-1])
        if fixture and not has_cart:
            t["steps"] = fixture[:1] + t["steps"]
            changed = True
    return t if changed else None


# ---------------------------------------------------------------------------------------------
# graph

def build_graph(rt: Runtime, nodes: dict | None = None):
    """Compile the graph. If `nodes` is given, the node functions are also put in it, so the
    component evaluations (evals/router_alone.py, evals/worker_alone.py) can call one node on its own."""
    spec = default_spec()
    cfg = rt.config

    def gate(state: State) -> dict:
        t = state["ticket"]
        pad = Scratchpad(current_objective=f"verified API tests for {t['id']}",
                         pending_todos=["route the ticket", "plan cases", "write tests", "lint", "run", "critique"])
        ok = bool(t.get("criteria"))
        rt.trace.add(Event("gate", "gate", "acceptance_criteria_present", ok=ok,
                           detail=f"{len(t.get('criteria', {}))} criteria"))
        upd = {"scratchpad": pad.model_dump(), "iteration": 0, "trial": 0, "blocked_hide_attempts": 0,
               "lessons": [], "needs_approval": [], "log": [f"gate: {len(t.get('criteria', {}))} criteria"]}
        if not ok:
            upd.update(route="human_review", route_reason="no acceptance criteria", route_confidence=1.0)
        return upd

    def router(state: State) -> dict:
        llm = rt.llm(cfg.route_tier["router"])
        out = llm.json("router", "classify_ticket", P.ROUTER_SYSTEM, "Ticket:\n" + ticket_text(state["ticket"]), 120)
        route, conf, reason = "human_review", 0.0, "router reply was not valid JSON"
        if isinstance(out, dict):
            route = str(out.get("route", "")).strip()
            try:
                conf = float(out.get("confidence", 0))
            except (TypeError, ValueError):
                conf = 0.0
            reason = str(out.get("reason", ""))[:200]
        if route not in ROUTES:
            reason = f"unmapped route {route!r} -> default fallback"
            route = "human_review"
        elif conf < 0.6:
            reason = f"low confidence {conf} for {route} -> default fallback"
            route = "human_review"
        tier = cfg.route_tier.get(route, "M")
        rt.trace.add(Event("router", "route", route, detail=f"conf={conf} tier={tier} {reason}"))
        pad = Scratchpad(**state["scratchpad"])
        pad.known_facts.append(f"route={route} ({reason})")
        return {"route": route, "route_confidence": conf, "route_reason": reason, "model_tier": tier,
                "scratchpad": pad.model_dump(), "log": [f"router: {route} ({conf}) {reason}"]}

    def after_router(state: State) -> str:
        return {"access_control": "rules", "no_test_needed": "close", "human_review": "escalate"}.get(
            state["route"], "planner")

    # -- planner: bounded ReAct loop with tools + deterministic plan validation -------------------
    def validate_plan(plan: Any, criteria: dict) -> tuple[list[dict], list[str]]:
        issues: list[str] = []
        if not isinstance(plan, list) or not plan:
            return [], ["plan must be a non-empty list of cases"]
        good = []
        for i, c in enumerate(plan):
            if not isinstance(c, dict):
                issues.append(f"case {i} is not an object")
                continue
            c = dict(c)
            c.setdefault("id", f"C{i + 1}")
            if c.get("criterion") not in criteria:
                issues.append(f"{c['id']}: criterion {c.get('criterion')!r} is not one of {list(criteria)}")
                continue
            ep = spec.get(str(c.get("endpoint", "")))
            if ep is None:
                issues.append(f"{c['id']}: endpoint {c.get('endpoint')!r} is not in the spec (copy METHOD /path exactly)")
                continue
            c["endpoint"] = ep.key
            named = criterion_endpoint(criteria[c["criterion"]])
            if named and named != ep.key:
                c["endpoint"] = named  # the criterion says which endpoint it is about; trust it over the model
            if c.get("category") not in CATEGORIES:
                c["category"] = "happy_path"
            try:
                c["expected_status"] = int(c.get("expected_status") or 0) or None
            except (TypeError, ValueError):
                c["expected_status"] = None
            good.append(c)
        covered = {c["criterion"] for c in good}
        for ac in criteria:
            if ac not in covered:
                issues.append(f"criterion {ac} has no case")
        return good, issues

    def fallback_plan(state: State) -> list[dict]:
        t, route = state["ticket"], state["route"]
        plan = []
        for i, (ac, text) in enumerate(t["criteria"].items(), 1):
            ep = spec.search(f"{t['title']} {text}", k=1)
            st = sorted(statuses_in(text))
            category = "regression" if route == "bug_fix" else (
                "negative" if st and st[0] >= 400 else "happy_path")
            plan.append({"id": f"C{i}", "criterion": ac, "category": category,
                         "endpoint": criterion_endpoint(text) or (ep[0].key if ep else spec.endpoints[0].key),
                         "goal": text[:80], "expected_status": st[0] if st else 200})
        return plan

    def planner(state: State) -> dict:
        """ReAct planner with native function calling: tool declarations in, tool calls out (Lecture 4).
        The plan itself is submitted through the submit_plan tool, so it arrives schema-shaped."""
        t, route = state["ticket"], state["route"]
        llm = rt.llm(state.get("model_tier", "M"))
        allowed = PLANNER_TOOLS
        declarations = [TOOLS[n].declaration() for n in allowed] + [SUBMIT_PLAN]
        system = P.PLANNER_SYSTEM_FC.format(max_tools=cfg.planner_max_tools, route_rules=P.ROUTE_RULES.get(route, ""))
        # Just-in-time context (Lecture 5): retrieve before the first thought, page in more via tools.
        query = f"{t['title']} {' '.join(t['criteria'].values())}"
        context = rt.tools.call("planner", "search_spec", {"query": query})
        lessons = rt.tools.call("planner", "recall_lessons", {"query": query})
        first = [f"Ticket:\n{ticket_text(t)}", f"Relevant endpoints (from search_spec):\n{context}",
                 f"Lessons from past runs:\n{lessons}"]
        if route == "change_existing":
            first.append("Existing tests (from search_tests):\n" +
                         rt.tools.call("planner", "search_tests", {"query": query}))
        messages = [{"role": "system", "content": system}, {"role": "user", "content": "\n\n".join(first)}]
        tools_used, plan, attempts, idle = 0, None, 0, 0
        for _turn in range(cfg.planner_max_tools + 3):
            text, calls = llm.chat("planner", "react_step", messages, declarations, 500)
            if not calls:
                parsed = extract_json(text)
                if isinstance(parsed, (dict, list)) and plan_argument(parsed):
                    calls = [{"id": "call_text", "name": "submit_plan", "arguments": parsed}]
                else:
                    idle += 1
                    if idle >= 2:  # loop detection: two turns without an action -> stop and fall back
                        rt.trace.trip("planner: two turns without a tool call")
                        break
                    messages += [{"role": "assistant", "content": text[:300]},
                                 {"role": "user", "content": "Do not explain. Call submit_plan now with the plan."}]
                    continue
            calls = calls[:4]
            messages.append({"role": "assistant", "content": text[:400], "tool_calls": calls})
            # Read-only lookups in one step run as a parallel fan-out (Lecture 4); the plan is checked last.
            submit = next((c for c in calls if c["name"] == "submit_plan"), None)
            for call in calls:
                if call is submit:
                    continue
                if tools_used >= cfg.planner_max_tools:
                    obs = "Tool budget used up. Call submit_plan now."
                elif call["name"] not in allowed:
                    obs = f"TOOL ERROR: {call['name']!r} is not available; use one of {allowed} or submit_plan"
                else:
                    obs = rt.tools.call("planner", call["name"], call["arguments"])
                    tools_used += 1
                # Observation masking: keep the tool result short in the working context.
                messages.append({"role": "tool", "tool_call_id": call["id"], "name": call["name"], "content": obs[:1000]})
            if submit is None:
                continue
            raw = plan_argument(submit["arguments"])
            good, issues = validate_plan(raw, t["criteria"])
            rt.trace.add(Event("planner", "gate", "plan_validation", ok=not issues,
                               detail=("; ".join(issues) + f" | sent: {json.dumps(submit['arguments'])[:120]}")[:300]))
            if not issues:
                plan = good
                break
            attempts += 1
            if attempts >= 2:
                plan = good if good else None
                break
            messages.append({"role": "tool", "tool_call_id": submit["id"], "name": "submit_plan",
                             "content": "REJECTED by the plan validator: " + "; ".join(issues) +
                                        '. Call submit_plan again with {"plan": [ {case}, ... ]}.'})
        used_fallback = False
        if not plan:
            plan = fallback_plan(state)
            used_fallback = True
        else:
            # Coverage repair: any criterion the model skipped gets a deterministic case.
            covered = {c["criterion"] for c in plan}
            plan += [c for c in fallback_plan(state) if c["criterion"] not in covered]
        rt.trace.add(Event("planner", "gate", "plan_ready", ok=not used_fallback,
                           detail=f"{len(plan)} cases{' (fallback plan)' if used_fallback else ''}"))
        pad = Scratchpad(**state["scratchpad"])
        pad.known_facts.append(f"plan: {len(plan)} cases" + (" via fallback" if used_fallback else ""))
        pad.pending_todos = ["write tests", "lint", "run", "critique"]
        return {"plan": plan, "context": context, "cases": [RESET], "scratchpad": pad.model_dump(),
                "lessons": [lessons], "log": [f"planner: {len(plan)} cases, {tools_used} tool calls"
                                              + (" (fallback)" if used_fallback else "")]}

    def dispatch(state: State) -> list[Send]:
        """Orchestrator-workers: one worker per planned case, chosen at runtime by the plan."""
        return [Send("worker", {"case": c, "ticket": state["ticket"], "model_tier": state.get("model_tier", "M"),
                                "lessons": state.get("lessons", []), "route": state["route"],
                                "build_bugs": state.get("build_bugs", [])})
                for c in state["plan"]]

    # -- worker (block 05) ------------------------------------------------------------------------
    def react_worker(llm: LLM, system: str, user: str, case: dict, crit_text: str, build_bugs: list) -> dict | None:
        """Bounded ReAct worker: write a draft, run it in the sandbox, read the result, correct it.

        Code decides when it is done: a draft is accepted when it passes the worker checks and the sandbox run.
        A failing test can only be handed in when the failure is about something the criterion states, so the
        worker cannot make a real bug disappear by weakening the test; the critic judges it afterwards.
        """
        messages = [{"role": "system", "content": system + P.WORKER_REACT},
                    {"role": "user", "content": user + "\n\nCall run_test with your first draft."}]
        best, how = None, "turn limit"
        contested: dict = {}  # last-step values the API contradicted: the critic judges these, not the worker
        for _turn in range(cfg.worker_max_turns):
            text, calls = llm.chat("worker", "react_step", messages, WORKER_REACT_TOOLS, 700)
            if not calls:  # a bare JSON test counts as a draft
                calls = [{"id": "call_text", "name": "run_test", "arguments": extract_json(text) or {}}]
                text = ""
            call = calls[0]
            messages.append({"role": "assistant", "content": text[:300], "tool_calls": [call]})
            args = call["arguments"] if isinstance(call["arguments"], dict) else {}
            if call["name"] not in ("run_test", "submit_test") and "steps" in args:
                # the model wrote the test itself as the tool call: {"name": "<test name>", "steps": [...]}
                args = {"test": {"name": call["name"], **args}}
                call["name"], call["arguments"] = "run_test", args
            raw = args.get("test", args)
            test = normalize_test(extract_json(raw) if isinstance(raw, str) else raw, case)
            problems = ((validate_test(test) + alignment_problems(test, case, crit_text)) if test
                        else ["send the whole JSON test in 'test'"])
            if call["name"] not in ("run_test", "submit_test"):
                obs = f"TOOL ERROR: {call['name']!r} is not available; use run_test or submit_test"
            elif problems:
                rt.trace.add(Event("worker", "gate", "worker_output_check", ok=False, detail="; ".join(problems)[:200]))
                obs = "NOT RUN, the draft was rejected: " + "; ".join(problems)[:500]
                miss = missing_outcomes(test, crit_text) if test and test.get("steps") else {}
                if miss:
                    expect = {**(test["steps"][-1].get("expect") or {}), **miss}
                    obs += '\nThe last step needs exactly this: "expect": ' + json.dumps(expect)
            elif adopted_values(test, contested):
                keep = "; ".join(adopted_values(test, contested))
                rt.trace.add(Event("worker", "gate", "assertion_guard", ok=False, detail=f"{case['id']}: {keep}"))
                obs = (f"NOT RUN: {keep}. You expected this and the API returned something else, so it may be a bug. "
                       "Do not copy the API's value. Call submit_test with your value.")
            else:
                suite = yaml.safe_dump({"ticket": "DRAFT", "tests": [test]}, sort_keys=False)
                run_text = rt.tools.call("worker", "run_tests", {"suite_yaml": suite, "bugs": sorted(build_bugs)})
                best = test
                if ": PASS" in run_text.split("\n")[0]:
                    how = "passes"
                    break
                wrong = unstated_failures(run_text, crit_text)
                last_line = [ln for ln in run_text.split("\n") if ln.startswith("  step ")][-1:]
                for f in (last_line[0].split(" | body ")[0].split(") ", 1)[-1].split("; ") if last_line else []):
                    m = VALUE_MISMATCH.fullmatch(f)
                    if m and m.group(3) != "None":
                        contested.setdefault(m.group(1), m.group(2).strip("'"))
                if call["name"] == "submit_test" and not wrong:
                    how = "fails on a stated value"
                    break
                obs = run_text[:900] + "\n" + (
                    "Fix the test: the criterion does not state these: " + "; ".join(wrong)[:400]
                    + (". Remove the exact items list from expect.json; items_contain or items_not_contain is enough."
                       if any("items: expected" in w for w in wrong) else "") if wrong else
                    "The API does not return what the criterion states. Check the caller, the data and the setup steps. "
                    "If they are right, call submit_test with the same test; do not change the stated value.")
            rt.trace.add(Event("worker", "gate", "draft", ok=False, detail=json.dumps(
                (test or {}).get("steps", [])[-1:])[:300]))
            messages.append({"role": "tool", "tool_call_id": call["id"], "name": call["name"], "content": obs})
        if best:
            rt.trace.add(Event("worker", "gate", "react_result", ok=how != "turn limit", detail=f"{case['id']}: {how}"))
        return best

    def worker(payload: dict) -> dict:
        case, t = payload["case"], payload["ticket"]
        llm = rt.llm(payload.get("model_tier", "M"))
        method, _, path = case["endpoint"].partition(" ")
        endpoint_info = rt.tools.call(f"worker", "get_endpoint", {"method": method, "path": path})
        system = P.WORKER_SYSTEM.format(dsl=DSL_REFERENCE, domain=P.DOMAIN_NOTES, category=case["category"],
                                        guidance=P.WORKER_GUIDANCE.get(case["category"], ""))
        parts = [f"Ticket {t['id']}: {t['title']}\n{t.get('description', '').strip()}",
                 f"Criterion {case['criterion']}: {t['criteria'][case['criterion']]}",
                 f"Case: {json.dumps(case)}", f"Endpoint:\n{endpoint_info}", P.EXAMPLE_TEST]
        library = compose_steps(t["criteria"][case["criterion"]])
        if library:
            parts.append("Step library (team step definitions matching this criterion; start with these steps):\n"
                         + json.dumps(library))
        old = None
        if case.get("update_of"):
            old = next((x for x in existing_tests() if x["name"] == case["update_of"]), None)
            if old:
                parts.append("Update this existing test so it matches the new criterion (keep its name):\n" + json.dumps(old))
        if payload.get("lessons"):
            parts.append("Lessons from past runs:\n" + "\n".join(payload["lessons"])[:600])
        user = "\n\n".join(parts) + "\n\nThe JSON test:"
        test = None
        crit_text = t["criteria"][case["criterion"]]
        react = cfg.worker_mode == "react"
        if react:
            test = react_worker(llm, system, "\n\n".join(parts), case, crit_text, payload.get("build_bugs", []))
        for _attempt in range(0 if react else 2):
            test = normalize_test(llm.json("worker", f"write_{case['category']}", system, user, 600), case)
            problems = (validate_test(test) + alignment_problems(test, case, crit_text)) if test else ["reply was not a JSON test"]
            if not problems:
                break
            rt.trace.add(Event("worker", "gate", "worker_output_check", ok=False, detail="; ".join(problems)[:200]))
            user += f"\n\nYour previous test was rejected: {'; '.join(problems)[:400]}. Reply with a corrected JSON test."
            test = None
        if test is None:
            test = skeleton_test(case, crit_text)
            rt.trace.add(Event("worker", "gate", "skeleton_fallback", ok=False, detail=case["id"]))
        if case.get("update_of"):
            test["name"] = case["update_of"]
        return {"cases": [test], "replaced_tests": [old] if old else []}

    # -- access_control route: extract rules (LLM) + deterministic matrix (code) -----------------
    def rules(state: State) -> dict:
        t = state["ticket"]
        llm = rt.llm(state.get("model_tier", "S"))
        ctx = rt.tools.call("rules", "search_spec", {"query": f"{t['title']} {' '.join(t['criteria'].values())}"})
        out = llm.json("rules", "extract_access_rules", P.RULES_SYSTEM, f"{ticket_text(t)}\n\nEndpoints:\n{ctx}", 500)
        rows = out.get("rules") if isinstance(out, dict) else out if isinstance(out, list) else []
        cases = []
        for r in rows or []:
            if not isinstance(r, dict) or r.get("criterion") not in t["criteria"]:
                continue
            method, path = str(r.get("method", "GET")).upper(), str(r.get("path", ""))
            ep = spec.find(method, path)
            who = r.get("as") if r.get("as") in ("anonymous", "alice", "bob", "admin") else "anonymous"
            try:
                status = int(r.get("expected_status"))
            except (TypeError, ValueError):
                continue
            if ep is None:
                continue
            step = {"as": who, "method": method, "path": path, "expect": {"status": status}}
            if ep.body_schema:
                step["json"] = build_valid_payload(ep.body_schema)
            if who == "anonymous":
                step.pop("as")
            cases.append({"name": f"{who} {method} {path} -> {status}", "criterion": r["criterion"],
                          "category": "auth", "steps": [step]})
        covered = {c["criterion"] for c in cases}
        missing = [ac for ac in t["criteria"] if ac not in covered]
        rt.trace.add(Event("rules", "gate", "access_matrix", ok=not missing,
                           detail=f"{len(cases)} rules, missing {missing}"))
        if missing:  # fill gaps with planner-style fallback cases
            fb = {c["criterion"]: c for c in fallback_plan({**state, "route": "access_control"})}
            cases += [skeleton_test({**fb[ac], "category": "auth"}, t["criteria"][ac]) for ac in missing]
        return {"cases": [RESET] + cases, "context": ctx,
                "log": [f"rules: {len(cases)} matrix tests ({len(missing)} filled by fallback)"]}

    # -- assemble, lint, fix ------------------------------------------------------------------------
    def assemble(state: State) -> dict:
        seen: dict[str, int] = {}
        tests = []
        for c in state.get("cases", []):
            c = dict(c)
            n = c["name"]
            if n in seen:
                seen[n] += 1
                c["name"] = f"{n} ({seen[n]})"
            else:
                seen[n] = 1
            tests.append(c)
        suite = {"ticket": state["ticket"]["id"], "tests": tests}
        return {"suite_yaml": yaml.safe_dump(suite, sort_keys=False), "log": [f"assemble: {len(tests)} tests"]}

    def lint_node(state: State) -> dict:
        prev = [p for p in state.get("replaced_tests", []) if p]
        previous = Suite(ticket="previous", tests=[TestCase.model_validate(p) for p in prev]) if prev else None
        _, issues = lint(state["suite_yaml"], set(state["ticket"]["criteria"]), spec, previous)
        blocking = [str(i) for i in issues if i.blocking]
        approval = [str(i) for i in issues if not i.blocking]
        rt.trace.add(Event("lint", "gate", "test_file_linter", ok=not blocking,
                           detail=f"{len(blocking)} blocking, {len(approval)} need approval"))
        return {"lint_issues": blocking, "needs_approval": approval,
                "log": [f"lint: {len(blocking)} blocking issues"]}

    def after_lint(state: State) -> str:
        if not state["lint_issues"]:
            return "run"
        return "fix" if state.get("iteration", 0) < cfg.max_iterations else "escalate"

    def fix(state: State) -> dict:
        t = state["ticket"]
        llm = rt.llm(state.get("model_tier", "M"))
        suite = yaml.safe_load(state["suite_yaml"])
        tests = suite["tests"]
        todo: dict[str, str] = {}
        if state.get("lint_issues"):
            for issue in state["lint_issues"]:
                m = re.search(r"\[(.+?)\]", issue)
                key = m.group(1) if m else "*"
                todo[key] = (todo.get(key, "") + " " + issue).strip()
        else:
            for v in state.get("verdicts", []):
                if v["verdict"] in ("test_bug", "missing_case"):
                    todo[v["test"]] = v.get("fix_instruction") or v.get("reason", "")
        blocked = state.get("blocked_hide_attempts", 0)
        verdict_by_test = {v["test"]: v for v in state.get("verdicts", [])} if not state.get("lint_issues") else {}
        plan_by_crit = {}
        for c in state.get("plan") or []:
            plan_by_crit.setdefault(c["criterion"], c)
        new_tests, auto = [], 0
        swap = not state.get("lint_issues") and (state.get("no_progress") or state.get("iteration", 0) >= cfg.max_iterations)
        if swap:
            # The LLM repair loop is stuck: replace each stuck test with the deterministic skeleton built from
            # the fixture and step libraries (one per criterion), then let the runner and critic judge it.
            swapped_crit = set()
            for test in tests:
                if not todo.get(test["name"]):
                    new_tests.append(test)
                    continue
                ac = test.get("criterion")
                case = plan_by_crit.get(ac) or {"id": test["name"], "criterion": ac, "endpoint":
                                                criterion_endpoint(t["criteria"].get(ac, "")) or "GET /products"}
                if ac in swapped_crit:
                    continue
                swapped_crit.add(ac)
                sk = skeleton_test({**case, "criterion": ac}, t["criteria"].get(ac, ""))
                sk["name"] = test["name"]
                new_tests.append(sk)
                rt.trace.add(Event("fix", "gate", "skeleton_swap", detail=test["name"][:60]))
            suite["tests"] = new_tests
            return {"suite_yaml": yaml.safe_dump(suite, sort_keys=False), "iteration": state.get("iteration", 0) + 1,
                    "skeleton_swapped": True, "no_progress": False,
                    "log": [f"fix: swapped {len(swapped_crit)} stuck tests for skeletons"]}
        for test in tests:
            instr = todo.get(test["name"]) or todo.get("*")
            if not instr:
                new_tests.append(test)
                continue
            crit_text = t["criteria"].get(test.get("criterion"), "")
            case = plan_by_crit.get(test.get("criterion"))
            repaired = auto_repair(test, verdict_by_test.get(test["name"], {}), crit_text,
                                   case["endpoint"] if case else None)
            if repaired:
                auto += 1
                rt.trace.add(Event("fix", "gate", "auto_repair", detail=test["name"][:60]))
                new_tests.append(repaired)
                continue
            method, path = test["steps"][-1].get("method", "GET"), test["steps"][-1].get("path", "/")
            info = rt.tools.call("fix", "get_endpoint", {"method": method, "path": path})
            system = P.FIXER_SYSTEM.format(dsl=DSL_REFERENCE, domain=P.DOMAIN_NOTES)
            user = (f"Criterion {test.get('criterion')}: {crit_text}\nTest:\n{json.dumps(test)}\n"
                    f"Fix instruction: {instr}\nEndpoint:\n{info}\n\nThe corrected JSON test:")
            fixed = normalize_test(llm.json("fix", "repair_test", system, user, 600),
                                   {"id": test["name"], "criterion": test.get("criterion"),
                                    "category": test.get("category"), "goal": test["name"]})
            if fixed:
                fixed["name"] = test["name"]
                # Guard (L009 in code): never weaken an expectation the criterion states explicitly.
                old_s, new_s = final_status(test), final_status(fixed)
                if old_s in statuses_in(crit_text) and new_s != old_s:
                    blocked += 1
                    rt.trace.add(Event("fix", "gate", "assertion_guard", ok=False,
                                       detail=f"blocked {old_s}->{new_s} on '{test['name']}'"))
                    fixed = None
            new_tests.append(fixed or test)
        suite["tests"] = new_tests
        return {"suite_yaml": yaml.safe_dump(suite, sort_keys=False), "iteration": state.get("iteration", 0) + 1,
                "blocked_hide_attempts": blocked,
                "log": [f"fix: repaired {len(todo)} tests, {auto} deterministically (iteration {state.get('iteration', 0) + 1})"]}

    # -- run + critic ----------------------------------------------------------------------------
    def run(state: State) -> dict:
        suite = Suite.model_validate(yaml.safe_load(state["suite_yaml"]))
        current = run_suite(suite, set(state.get("build_bugs", [])))
        rows = []
        before = run_suite(suite, set(state.get("before_fix_bugs", []))) if state["route"] == "bug_fix" else None
        for i, r in enumerate(current):
            rows.append({"name": r.name, "criterion": r.criterion, "category": r.category, "passed": r.passed,
                         "summary": r.summary(),
                         "failing_step": next((k for k, s in enumerate(r.steps, 1) if s.failures), None),
                         "n_steps": len(r.steps),
                         "failure": next((s.failures for s in r.steps if s.failures), []) or ([r.error] if r.error else []),
                         "passed_before_fix": before[i].passed if before else None,
                         "detail": next((s.body.get("detail") for s in r.steps if s.failures and isinstance(s.body, dict)), None)})
        passed = sum(1 for r in rows if r["passed"])
        rt.trace.add(Event("run", "tool", "sandbox_run", ok=passed == len(rows),
                           detail=f"{passed}/{len(rows)} pass on build {sorted(state.get('build_bugs', [])) or 'clean'}"))
        return {"results": rows, "log": [f"run: {passed}/{len(rows)} pass"]}

    def critic(state: State) -> dict:
        t = state["ticket"]
        llm = rt.llm(state.get("model_tier", "M"))
        verdicts = []
        rechecked = list(state.get("rechecked", []))
        suite_tests = {x["name"]: x for x in yaml.safe_load(state["suite_yaml"])["tests"]}
        plan_by_crit = {}
        for c in state.get("plan") or []:
            plan_by_crit.setdefault(c["criterion"], c)
        for r in state["results"]:
            crit = t["criteria"].get(r["criterion"], "")
            if r["passed"]:
                misaligned = [] if state["route"] == "access_control" else alignment_problems(
                    suite_tests.get(r["name"], {}), plan_by_crit.get(r["criterion"]), crit)
                if misaligned:
                    verdicts.append({"test": r["name"], "verdict": "test_bug", "source": "rule:alignment",
                                     "reason": "passes but does not test its criterion: " + "; ".join(misaligned),
                                     "fix_instruction": "; ".join(misaligned)})
                elif state["route"] == "bug_fix" and r["passed_before_fix"]:
                    verdicts.append({"test": r["name"], "verdict": "test_bug", "source": "differential",
                                     "reason": "passes on the build that still has the bug, so it does not reproduce it",
                                     "fix_instruction": "Follow the reproduction steps exactly and assert the fixed behaviour from the criterion."})
                else:
                    verdicts.append({"test": r["name"], "verdict": "pass", "source": "runner"})
                continue
            failure_text = "; ".join(map(str, r["failure"]))
            last = r["failing_step"] == r["n_steps"]
            if not last or "cannot save" in failure_text or r["failing_step"] is None:
                # Evidence: a setup step failed, so the test itself is wrong. No LLM needed.
                verdicts.append({"test": r["name"], "verdict": "test_bug", "source": "rule:setup_step",
                                 "reason": f"step {r['failing_step']} of {r['n_steps']} failed: {failure_text}",
                                 "fix_instruction": f"Step {r['failing_step']} failed ({failure_text}). Fix the setup so the "
                                                    "call can succeed; see the team conventions."})
                continue
            misaligned = [] if state["route"] == "access_control" else alignment_problems(
                suite_tests.get(r["name"], {}), plan_by_crit.get(r["criterion"]), crit)
            if misaligned:
                # The test does not set up the criterion's situation, so its failure says nothing about the API.
                verdicts.append({"test": r["name"], "verdict": "test_bug", "source": "rule:alignment",
                                 "reason": "does not test its criterion: " + "; ".join(misaligned),
                                 "fix_instruction": "; ".join(misaligned)})
                continue
            body_detail = str(r.get("detail") or "").lower()
            pre = next((msg for msg in PRECONDITION_ERRORS if msg in body_detail and msg not in crit.lower()), None)
            if pre:
                # The API refused because the test skipped a precondition (known fixture error), not a product bug.
                verdicts.append({"test": r["name"], "verdict": "test_bug", "source": "rule:precondition",
                                 "reason": f"API answered {pre!r}: {PRECONDITION_ERRORS[pre]}",
                                 "fix_instruction": PRECONDITION_ERRORS[pre]})
                continue
            evidence, unstated = evidence_for(r["failure"], crit)
            sent = json.dumps([s.get("json") for s in suite_tests.get(r["name"], {}).get("steps", [])] +
                              [s.get("path") for s in suite_tests.get(r["name"], {}).get("steps", [])])
            unsent = [e for e in evidence if re.search(r"= ([A-Z][A-Z0-9]{3,})$", e)
                      and re.search(r"= ([A-Z][A-Z0-9]{3,})$", e).group(1) not in sent]
            if unsent:
                verdicts.append({"test": r["name"], "verdict": "test_bug", "source": "rule:unsent_input",
                                 "reason": "expects " + "; ".join(unsent) + " but the request never sends it",
                                 "fix_instruction": "Send the value in the request body of the last step, e.g. "
                                                    '"json": {"discount_code": "..."}; assert the effect stated in the criterion.'})
                continue
            if unstated:
                # The test asserts something the criterion never states: fix the test, do not blame the API.
                verdicts.append({"test": r["name"], "verdict": "test_bug", "source": "rule:unstated_assertion",
                                 "reason": "asserts values the criterion does not state: " + "; ".join(unstated),
                                 "fix_instruction": "Remove or correct these assertions; only assert what the criterion "
                                                    "states: " + "; ".join(unstated)})
                continue
            status_failed = bool(re.search(r"status \d+ != \d+", failure_text))
            if "detail does not contain" in failure_text and not r.get("detail") and not status_failed:
                verdicts.append({"test": r["name"], "verdict": "test_bug", "source": "rule:no_detail_field",
                                 "reason": "detail_contains on a response without a detail field",
                                 "fix_instruction": "Successful responses have no 'detail'. For lists use items_contain or "
                                                    "items_not_contain with the item's fields, e.g. {\"name\": \"...\"}."})
                continue
            status_ev = [e for e in evidence if e.startswith("expected status")]
            # A stated message that is missing because the status is already wrong adds no new doubt.
            if status_ev and all(e.startswith(("expected status", "message ")) for e in evidence):
                # The test is aligned with its criterion, asserts nothing unstated, and the API returned a different
                # status than the one the ticket states: the runner's evidence decides, no LLM opinion needed.
                verdicts.append({"test": r["name"], "verdict": "product_bug", "source": "rule:stated_status",
                                 "reason": "; ".join(status_ev)})
                continue
            out = llm.json("critic", "classify_failure", P.CRITIC_SYSTEM,
                           f"Criterion {r['criterion']}: {crit}\nRunner output:\n{r['summary']}\n\nYour JSON verdict:", 250)
            verdict = out.get("verdict") if isinstance(out, dict) else None
            if evidence and (verdict == "product_bug" or r["name"] in rechecked):
                # Evidence beats opinion: the ticket states the value and the API returned another,
                # confirmed by the LLM or by a repair attempt that did not change the outcome.
                verdicts.append({"test": r["name"], "verdict": "product_bug", "source": "rule:criterion_literal",
                                 "reason": "; ".join(evidence), "llm_verdict": verdict})
            elif evidence:
                rechecked.append(r["name"])
                verdicts.append({"test": r["name"], "verdict": "test_bug", "source": "llm+recheck",
                                 "reason": str(out.get("reason", ""))[:200] if isinstance(out, dict) else "",
                                 "fix_instruction": (str(out.get("fix_instruction", "")) if isinstance(out, dict) else "")[:300]
                                 or "Check the request against the endpoint schema; keep the expected status."})
            elif verdict in ("test_bug", "product_bug"):
                verdicts.append({"test": r["name"], "verdict": verdict, "source": "llm",
                                 "reason": str(out.get("reason", ""))[:200],
                                 "fix_instruction": str(out.get("fix_instruction", ""))[:300]})
            else:
                verdicts.append({"test": r["name"], "verdict": "test_bug", "source": "default",
                                 "reason": failure_text, "fix_instruction": failure_text})
        counts = {v: sum(1 for x in verdicts if x["verdict"] == v) for v in ("pass", "test_bug", "product_bug")}
        rt.trace.add(Event("critic", "gate", "verdicts", ok=counts["test_bug"] == 0, detail=json.dumps(counts)))
        signature = json.dumps(sorted((v["test"], v.get("reason", "")[:80]) for v in verdicts if v["verdict"] == "test_bug"))
        no_progress = counts["test_bug"] > 0 and signature == state.get("failure_signature")
        if no_progress:
            rt.trace.trip("loop detected: the same failures after a fix")
        return {"verdicts": verdicts, "rechecked": rechecked, "failure_signature": signature,
                "no_progress": no_progress, "log": [f"critic: {counts}" + (" (no progress)" if no_progress else "")]}

    def after_critic(state: State) -> str:
        if not any(v["verdict"] == "test_bug" for v in state["verdicts"]):
            return "outcome"
        if state.get("iteration", 0) < cfg.max_iterations and not state.get("no_progress"):
            return "fix"
        if not state.get("skeleton_swapped") and state["route"] != "access_control":
            return "fix"  # one last deterministic repair: swap the stuck tests for fixture-built skeletons
        if state.get("trial", 0) + 1 < cfg.max_trials and state["route"] != "access_control":
            return "reflect"
        rt.trace.trip(f"iterations {cfg.max_iterations} and trials {cfg.max_trials} used")
        return "escalate"

    # -- Tier 2: Reflexion ----------------------------------------------------------------------
    def reflect(state: State) -> dict:
        llm = rt.llm(state.get("model_tier", "M"))
        failing = [r for r in state["results"] if not r["passed"]] or state["results"]
        traj = "\n".join(r["summary"] for r in failing)[:2500]
        reasons = "\n".join(f"- {v['test']}: {v.get('reason', '')}" for v in state["verdicts"] if v["verdict"] == "test_bug")
        out = llm.json("reflect", "self_reflection", P.REFLECT_SYSTEM,
                       f"Ticket {state['ticket']['id']}\nTrajectory:\n{traj}\nCritic notes:\n{reasons}\n\nYour JSON:", 200)
        lesson_text = (out.get("lesson") if isinstance(out, dict) else None) or f"Earlier attempt failed: {reasons[:200]}"
        try:
            importance = int(out.get("importance", 6)) if isinstance(out, dict) else 6
        except (TypeError, ValueError):
            importance = 6
        rt.memory.add(Lesson(text=str(lesson_text)[:300], project=rt.memory.project, ticket=state["ticket"]["id"],
                             source="reflexion", importance=max(1, min(10, importance))))
        # Escalate the model tier for the next trial (cheap tier failed twice).
        tier = state.get("model_tier", "M")
        nxt = TIERS[min(TIERS.index(tier) + 1, len(TIERS) - 1)] if tier in TIERS else "L"
        rt.trace.add(Event("reflect", "gate", "reflexion_trial", detail=f"trial {state.get('trial', 0) + 1}; tier {tier}->{nxt}; lesson: {str(lesson_text)[:80]}"))
        return {"trial": state.get("trial", 0) + 1, "iteration": 0, "model_tier": nxt, "cases": [RESET],
                "replaced_tests": [RESET], "failure_signature": "", "no_progress": False, "skeleton_swapped": False, "log": [f"reflect: lesson stored, trial {state.get('trial', 0) + 1}"]}

    # -- endings -------------------------------------------------------------------------------
    def outcome(state: State) -> dict:
        t = state["ticket"]
        bugs = [v for v in state["verdicts"] if v["verdict"] == "product_bug"]
        approvals = []
        summary = (f"Tests for {t['id']} ({state['route']}): "
                   f"{sum(1 for v in state['verdicts'] if v['verdict'] == 'pass')} pass, {len(bugs)} expected-fail (product bug).")
        if state.get("needs_approval"):
            summary += " Changes existing assertions: " + "; ".join(state["needs_approval"])
        approvals.append(rt.tools.call("outcome", "open_pull_request",
                                       {"ticket": t["id"], "suite_yaml": state["suite_yaml"], "summary": summary}))
        for b in bugs:
            row = next(r for r in state["results"] if r["name"] == b["test"])
            approvals.append(rt.tools.call("outcome", "create_bug_ticket", {
                "ticket": t["id"], "title": f"{t['id']}: {b['test']} fails ({b['reason']})", "evidence": row["summary"]}))
        status = "bug_reported" if bugs else "tests_ready"
        rt.trace.add(Event("outcome", "outcome", status, detail=f"{len(approvals)} items awaiting approval"))
        return {"outcome": {"status": status, "approvals": approvals, "product_bugs": [b["test"] for b in bugs]},
                "log": [f"outcome: {status}"]}

    def escalate(state: State) -> dict:
        item = rt.queue.submit("escalate_to_human", state["ticket"]["id"],
                               {"route": state.get("route"), "reason": state.get("route_reason"),
                                "lint_issues": state.get("lint_issues"), "verdicts": state.get("verdicts")},
                               "the agent could not finish safely on its own")
        rt.trace.add(Event("escalate", "outcome", "human_review", detail=item))
        return {"outcome": {"status": "escalated", "approvals": [item]}, "log": ["escalate: sent to human"]}

    def close(state: State) -> dict:
        rt.trace.add(Event("close", "outcome", "no_tests_needed", detail=state.get("route_reason", "")))
        return {"outcome": {"status": "no_tests_needed", "approvals": []}, "log": ["close: no tests needed"]}

    g = StateGraph(State)
    for name, fn in [("gate", gate), ("router", router), ("planner", planner), ("worker", worker),
                     ("rules", rules), ("assemble", assemble), ("lint", lint_node), ("fix", fix), ("run", run),
                     ("critic", critic), ("reflect", reflect), ("outcome", outcome), ("escalate", escalate),
                     ("close", close)]:
        g.add_node(name, fn)
    g.add_edge(START, "gate")
    g.add_conditional_edges("gate", lambda s: "escalate" if s.get("route") == "human_review" else "router",
                            ["router", "escalate"])
    g.add_conditional_edges("router", after_router, ["planner", "rules", "close", "escalate"])
    g.add_conditional_edges("planner", dispatch, ["worker"])
    g.add_edge("worker", "assemble")
    g.add_edge("rules", "assemble")
    g.add_edge("assemble", "lint")
    g.add_conditional_edges("lint", after_lint, ["run", "fix", "escalate"])
    g.add_edge("fix", "lint")
    g.add_edge("run", "critic")
    g.add_conditional_edges("critic", after_critic, ["fix", "reflect", "outcome", "escalate"])
    g.add_conditional_edges("reflect", lambda s: "rules" if s["route"] == "access_control" else "planner",
                            ["planner", "rules"])
    for end in ("outcome", "escalate", "close"):
        g.add_edge(end, END)
    if nodes is not None:
        nodes.update(gate=gate, router=router, worker=worker)
    return g.compile()


def existing_tests() -> list[dict]:
    from .tools import EXISTING
    out = []
    for f in sorted(EXISTING.glob("*.yaml")):
        out += yaml.safe_load(f.read_text())["tests"]
    return out


def run_ticket(ticket: dict, rt: Runtime, build_bugs: list[str] | None = None,
               before_fix_bugs: list[str] | None = None) -> dict:
    graph = build_graph(rt)
    public = {k: ticket[k] for k in ("id", "title", "description", "criteria") if k in ticket}
    state: State = {"ticket": public, "build_bugs": list(build_bugs or []),
                    "before_fix_bugs": list(before_fix_bugs or [])}
    try:
        final = graph.invoke(state, {"recursion_limit": 80})
    except BudgetExceeded as exc:
        item = rt.queue.submit("escalate_to_human", ticket["id"], {"reason": str(exc)}, "token budget exceeded")
        final = {**state, "outcome": {"status": "escalated", "approvals": [item], "reason": str(exc)}}
    return final
