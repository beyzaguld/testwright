"""Tool registry. The same functions are exposed to the agent in-process and over MCP.

Each tool declares a JSON schema (Lecture 4 function calling) and a blast-radius tier:
  tier 1 = read-only or sandbox-only, runs automatically
  tier 2 = leaves the sandbox, suspended in the approval queue
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import yaml

from .dsl import load_suite
from .hitl import ApprovalQueue
from .linter import lint
from .memory import EpisodicMemory, bm25_rank
from .sandbox import run_suite
from .spec import build_valid_payload, default_spec, mutations, setup_steps
from .trace import Event, Trace

ROOT = Path(__file__).resolve().parent.parent
EXISTING = ROOT / "data" / "existing_tests"


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    tier: int
    fn: Callable[..., Any]

    def declaration(self) -> dict:
        return {"name": self.name, "description": self.description, "parameters": self.parameters}


def _obj(props: dict, required: list[str]) -> dict:
    return {"type": "object", "properties": props, "required": required}


# ---- tier 1: read-only / sandbox -------------------------------------------------------------

def search_spec(query: str) -> str:
    eps = default_spec().search(query, k=4)
    return "\n".join(e.describe() for e in eps) or "no matching endpoints"


def get_endpoint(method: str, path: str) -> str:
    ep = default_spec().find(method, path)
    if ep is None:
        return f"{method} {path} is not in the spec. Use search_spec to find the right endpoint."
    out = ep.describe()
    setup = setup_steps(ep.key)
    if setup:
        out += ("\n  required setup (team fixture, same user, before the call): " + json.dumps(setup) +
                ("  -> then use /orders/${oid}/..." if any("save" in s for s in setup) else ""))
    if ep.body_schema:
        out += f"\n  valid body example: {build_valid_payload(ep.body_schema)}"
        muts = mutations(ep.body_schema)
        if muts:
            out += "\n  invalid bodies: " + "; ".join(f"{m['operator']}({m['field']}): {m['json']}" for m in muts[:6])
    return out


def _existing_tests() -> list[tuple[str, dict]]:
    out = []
    for f in sorted(EXISTING.glob("*.yaml")):
        data = yaml.safe_load(f.read_text())
        for t in data["tests"]:
            out.append((f.name, t))
    return out


def search_tests(query: str) -> str:
    tests = _existing_tests()
    docs = [f"{t['name']} " + " ".join(f"{s['method']} {s['path']}" for s in t["steps"]) for _, t in tests]
    hits = bm25_rank(query, docs, k=4)
    if not hits:
        return "no existing tests match"
    return "\n".join(f"{tests[i][0]} :: {tests[i][1]['name']} :: " +
                     "; ".join(f"{s['method']} {s['path']} -> {s.get('expect', {}).get('status')}" for s in tests[i][1]["steps"])
                     for i, _ in hits)


def get_test_file(file: str) -> str:
    path = (EXISTING / Path(file).name)
    return path.read_text() if path.exists() else f"no such file {file}"


def recall_lessons(query: str, memory: EpisodicMemory | None = None) -> str:
    memory = memory or EpisodicMemory(ROOT / "runs" / "memory" / "lessons.jsonl")
    hits = memory.recall(query, k=3)
    return "\n".join(f"- {l.text} (score {s})" for l, s in hits) or "no lessons yet"


def lint_suite(suite_yaml: str, criteria: list[str]) -> str:
    _, issues = lint(suite_yaml, set(criteria))
    return "\n".join(map(str, issues)) or "no lint issues"


def run_tests(suite_yaml: str, bugs: list[str] | None = None) -> str:
    results = run_suite(load_suite(suite_yaml), set(bugs or ()))
    return "\n".join(r.summary() for r in results)


# ---- tier 2: leave the sandbox -> approval queue -----------------------------------------------

def open_pull_request(ticket: str, suite_yaml: str, summary: str, queue: ApprovalQueue | None = None) -> str:
    item = (queue or ApprovalQueue()).submit("open_pull_request", ticket,
                                             {"suite_yaml": suite_yaml, "summary": summary},
                                             "adds a test file to the shared test repository")
    return f"AWAITING_APPROVAL {item}"


def create_bug_ticket(ticket: str, title: str, evidence: str, queue: ApprovalQueue | None = None) -> str:
    item = (queue or ApprovalQueue()).submit("create_bug_ticket", ticket, {"title": title, "evidence": evidence},
                                             "files a bug for the development team")
    return f"AWAITING_APPROVAL {item}"


TOOLS: dict[str, Tool] = {t.name: t for t in [
    Tool("search_spec", "Search the OpenAPI spec for endpoints related to a query.",
         _obj({"query": {"type": "string"}}, ["query"]), 1, search_spec),
    Tool("get_endpoint", "Get one endpoint's schema, valid example body and invalid bodies.",
         _obj({"method": {"type": "string"}, "path": {"type": "string"}}, ["method", "path"]), 1, get_endpoint),
    Tool("search_tests", "Search the existing test suite for tests related to a query.",
         _obj({"query": {"type": "string"}}, ["query"]), 1, search_tests),
    Tool("get_test_file", "Read one existing test file.",
         _obj({"file": {"type": "string"}}, ["file"]), 1, get_test_file),
    Tool("recall_lessons", "Recall lessons from past runs relevant to a query.",
         _obj({"query": {"type": "string"}}, ["query"]), 1, recall_lessons),
    Tool("lint_suite", "Lint a test suite (YAML) against the DSL rules and the spec.",
         _obj({"suite_yaml": {"type": "string"}, "criteria": {"type": "array", "items": {"type": "string"}}},
              ["suite_yaml", "criteria"]), 1, lint_suite),
    Tool("run_tests", "Run a test suite in the sandbox and return per-test results.",
         _obj({"suite_yaml": {"type": "string"}, "bugs": {"type": "array", "items": {"type": "string"}}},
              ["suite_yaml"]), 1, run_tests),
    Tool("open_pull_request", "Open a pull request with the test file. Requires human approval.",
         _obj({"ticket": {"type": "string"}, "suite_yaml": {"type": "string"}, "summary": {"type": "string"}},
              ["ticket", "suite_yaml", "summary"]), 2, open_pull_request),
    Tool("create_bug_ticket", "File a bug for the developers. Requires human approval.",
         _obj({"ticket": {"type": "string"}, "title": {"type": "string"}, "evidence": {"type": "string"}},
              ["ticket", "title", "evidence"]), 2, create_bug_ticket),
]}

PLANNER_TOOLS = ["search_spec", "get_endpoint", "search_tests", "recall_lessons"]


class ToolBox:
    """In-process tool dispatch with schema checks and tracing. See mcp_client.McpToolBox for MCP."""

    transport = "in-process"

    def __init__(self, trace: Trace | None = None, memory: EpisodicMemory | None = None,
                 queue: ApprovalQueue | None = None):
        self.trace = trace
        self.memory = memory
        self.queue = queue

    def validate(self, name: str, args: dict) -> str | None:
        """Pydantic-style middleware: reject phantom tools and missing keys before execution."""
        tool = TOOLS.get(name)
        if tool is None:
            return f"unknown tool {name!r}; available: {', '.join(TOOLS)}"
        if not isinstance(args, dict):
            return "arguments must be an object"
        missing = [k for k in tool.parameters["required"] if k not in args]
        if missing:
            return f"missing required arguments {missing} for {name}"
        extra = [k for k in args if k not in tool.parameters["properties"]]
        if extra:
            return f"unknown arguments {extra} for {name}"
        return None

    def _invoke(self, name: str, args: dict) -> str:
        tool = TOOLS[name]
        kwargs = dict(args)
        if name == "recall_lessons":
            kwargs["memory"] = self.memory
        if tool.tier == 2:
            kwargs["queue"] = self.queue
        return str(tool.fn(**kwargs))

    CACHEABLE = {"search_spec", "get_endpoint", "search_tests", "get_test_file"}

    def call(self, node: str, name: str, args: dict) -> str:
        start = time.time()
        short = ",".join(f"{k}={str(v)[:30]}" for k, v in (args or {}).items() if k != "suite_yaml")
        key = (name, json.dumps(args, sort_keys=True, default=str))
        cache = self.__dict__.setdefault("_cache", {})
        if name in self.CACHEABLE and key in cache:
            # Static read-only results are cached for the run, so repeats are not new tool invocations.
            if self.trace:
                self.trace.add(Event(node, "cache", name, detail=f"cache hit {short}"))
            return cache[key]
        error = self.validate(name, args)
        out = f"TOOL ERROR: {error}" if error else self._invoke(name, args)
        if name in self.CACHEABLE and not error:
            cache[key] = out
        if self.trace:
            self.trace.add(Event(node, "tool", name, ok=error is None, latency_s=round(time.time() - start, 3),
                                 detail=f"{self.transport} {short}"))
        return out
