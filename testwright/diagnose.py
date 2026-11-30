"""Failure attribution from a saved trace (Lecture 6: component-level evaluation).

  python -m testwright.cli diagnose runs/eval/full5/traces/TW-105-clean.json
  python -m testwright.cli diagnose TW-105          # runs/traces/TW-105.json

The critic only says whether a failing test or the product is wrong. This report reads the labelled
events every component writes to the trace and says which component had problems.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path


def _count(events, node, name, ok=None):
    return sum(1 for e in events if e["node"] == node and e["name"] == name and (ok is None or e["ok"] == ok))


def diagnose(trace: dict) -> list[tuple[str, str]]:
    """Return (component, finding) pairs; an empty finding list means nothing went wrong."""
    ev = trace["events"]
    out: list[tuple[str, str]] = []

    route = next((e for e in ev if e["kind"] == "route"), None)
    if route and route["name"] == "human_review":
        out.append(("router", f"sent to a person ({route['detail'][:60]})"))

    rejected = [e["detail"].split(" | ")[0] for e in ev if e["name"] == "plan_validation" and not e["ok"]]
    if rejected:
        out.append(("planner", f"invalid plan ×{len(rejected)}: {rejected[0][:70]}"))
    if n := _count(ev, "planner", "endpoint_corrected"):
        out.append(("planner", f"endpoint corrected from the criterion ×{n}"))
    if n := _count(ev, "planner", "plan_ready", ok=False):
        out.append(("planner", f"fallback plan used ×{n}"))

    # sandbox_run is ok=False when tests fail; that is a result, not a rejected call.
    bad_tools = Counter(e["name"] for e in ev if e["kind"] == "tool" and not e["ok"] and e["name"] != "sandbox_run")
    for name, n in bad_tools.items():
        out.append(("tool call", f"{name} rejected before execution ×{n}"))

    if n := _count(ev, "worker", "worker_output_check", ok=False):
        out.append(("worker", f"draft rejected by acceptance checks ×{n}"))
    if n := _count(ev, "worker", "skeleton_fallback"):
        out.append(("worker", f"replaced by a skeleton ×{n}"))
    if n := _count(ev, "lint", "test_file_linter", ok=False):
        out.append(("linter", f"blocking issues ×{n}"))

    runs = [e["detail"] for e in ev if e["name"] == "sandbox_run"]
    if runs:
        out.append(("sandbox", f"{len(runs)} runs, last: {runs[-1]}"))

    verdicts = Counter()
    for e in ev:
        if e["name"] == "verdicts":
            verdicts.update({k: v for k, v in json.loads(e["detail"]).items() if k != "pass"})
    if verdicts:
        llm = _count(ev, "critic", "classify_failure")
        out.append(("critic", f"test_bug ×{verdicts['test_bug']} · product_bug ×{verdicts['product_bug']}"
                              f" · LLM asked ×{llm}"))
    if n := _count(ev, "fix", "skeleton_swap"):
        out.append(("fix", f"repair loop stalled, skeleton swap ×{n}"))

    for e in ev:
        if e["name"] == "reflexion_trial":
            out.append(("reflexion", e["detail"].split("; lesson")[0]))
    for reason in trace.get("breaker_trips", []):
        out.append(("breaker", reason))
    return out


def report(path: Path) -> str:
    trace = json.loads(path.read_text())
    ev = trace["events"]
    outcome = next((e["name"] for e in reversed(ev) if e["kind"] == "outcome"), "no outcome")
    route = next((e["name"] for e in ev if e["kind"] == "route"), "none")
    m = trace.get("metrics", {})
    lines = [f"{trace['ticket']} · status: {outcome} · route: {route}",
             f"{m.get('llm_calls', '?')} LLM calls · {m.get('tool_calls', '?')} tool calls · "
             f"{m.get('tokens', '?')} tokens"]
    findings = diagnose(trace)
    lines += [f"  {c:<10} {f}" for c, f in findings] or ["  no component reported a problem"]
    return "\n".join(lines)
