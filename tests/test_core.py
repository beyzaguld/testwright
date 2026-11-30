"""Unit tests for the deterministic parts and for graph control flow (scripted LLM, no model needed)."""
import json
import time

import pytest

from demo_api.app import ALL_BUGS
from testwright.agent import Config, Runtime, alignment_problems, evidence_for, run_ticket
from testwright.dsl import load_suite
from testwright.hitl import ApprovalQueue
from testwright.linter import lint
from testwright.llm import ScriptedBackend, extract_json
from testwright.memory import EpisodicMemory, Lesson, bm25_rank
from testwright.sandbox import run_suite
from testwright.spec import default_spec, mutations
from testwright.tools import ToolBox
from testwright.trace import Trace

GOOD = """
ticket: T
tests:
  - name: expired code
    criterion: AC1
    category: negative
    steps:
      - {as: alice, method: POST, path: /cart/items, json: {product_id: 1, quantity: 1}, expect: {status: 201}}
      - {as: alice, method: POST, path: /orders, json: {discount_code: OLD20}, expect: {status: 400, detail_contains: expired}}
"""


def test_linter_accepts_good_suite():
    suite, issues = lint(GOOD, {"AC1"})
    assert suite is not None and issues == []


@pytest.mark.parametrize("bad, rule", [
    ("ticket: T\ntests: [{name: a, criterion: AC1, category: happy_path, steps: [{method: GET, path: /products}]}]", "L002"),
    ("ticket: T\ntests: [{name: a, criterion: AC9, category: happy_path, steps: [{method: GET, path: /products, expect: {status: 200}}]}]", "L003"),
    ("ticket: T\ntests: [{name: a, criterion: AC1, category: happy_path, steps: [{method: GET, path: /nope, expect: {status: 200}}]}]", "L004"),
    ("ticket: T\ntests: [{name: a, criterion: AC1, category: happy_path, steps: [{method: GET, path: /cart, headers: {Authorization: Bearer x}, expect: {status: 200}}]}]", "L005"),
    ("ticket: T\ntests: [{name: a, criterion: AC1, category: happy_path, steps: [{method: GET, path: '/orders/${x}', expect: {status: 200}}]}]", "L008"),
    ("not: [valid", "L001"),
])
def test_linter_rules(bad, rule):
    _, issues = lint(bad, {"AC1"})
    assert rule in {i.rule for i in issues}


def test_linter_flags_weakened_assertion_for_approval():
    prev = load_suite(GOOD)
    weaker = GOOD.replace("status: 400, detail_contains: expired", "status: 201")
    _, issues = lint(weaker, {"AC1"}, previous=prev)
    l009 = [i for i in issues if i.rule == "L009"]
    assert l009 and not l009[0].blocking


def test_sandbox_detects_planted_bug_and_is_isolated():
    suite = load_suite(GOOD)
    assert all(r.passed for r in run_suite(suite))
    assert not any(r.passed for r in run_suite(suite, {"B1_EXPIRED_DISCOUNT_ACCEPTED"}))
    assert all(r.passed for r in run_suite(suite))  # fresh state every run


def test_all_bugs_exist_and_spec_mutations():
    assert len(ALL_BUGS) == 11
    ep = default_spec().find("POST", "/cart/items")
    ops = {m["operator"] for m in mutations(ep.body_schema)}
    assert {"drop_required", "below_minimum", "above_maximum", "wrong_type"} <= ops


def test_episodic_memory_ranks_relevance_recency_importance(tmp_path):
    mem = EpisodicMemory(tmp_path / "l.jsonl")
    old = time.time() - 60 * 86400
    mem.add(Lesson("add an item to the cart before placing an order", "shopapi", "T1", "reflexion", 5, old))
    mem.add(Lesson("add an item to the cart before placing an order with a discount", "shopapi", "T2", "review", 9))
    hits = mem.recall("place order cart", k=2)
    assert hits[0][0].ticket == "T2"  # newer and more important wins


def test_bm25_and_json_extraction():
    assert bm25_rank("cancel order", ["list products", "cancel an order"])[0][0] == 1
    assert extract_json('noise ```json\n{"a": 1}\n``` more') == {"a": 1}
    assert extract_json('Here: {"route": "bug_fix", "x": "a}b"}') == {"route": "bug_fix", "x": "a}b"}


def test_critic_evidence_rules():
    ev, un = evidence_for(["status 200 != 409"], "Cancelling a shipped order returns 409.")
    assert ev and not un
    ev, un = evidence_for(["detail does not contain 'out of range'"], "quantity 11 is rejected with 422")
    assert un and not ev


def test_alignment_catches_copied_example():
    case = {"endpoint": "POST /cart/items", "expected_status": 201}
    copied = {"steps": [{"method": "POST", "path": "/orders", "expect": {"status": 201}}]}
    assert alignment_problems(copied, case, "Adding a product with quantity 10 succeeds with 201.")


def test_toolbox_rejects_phantom_tool_and_queues_tier2(tmp_path):
    q = ApprovalQueue(tmp_path)
    tb = ToolBox(trace=Trace("T"), queue=q)
    assert tb.call("n", "drop_database", {}).startswith("TOOL ERROR")
    out = tb.call("n", "create_bug_ticket", {"ticket": "T", "title": "x", "evidence": "y"})
    assert out.startswith("AWAITING_APPROVAL") and q.list("AWAITING_APPROVAL")


def scripted(system: str, user: str) -> str:
    if "route software change tickets" in system:
        return '{"route": "bug_fix", "confidence": 0.9, "reason": "bug report"}'
    if "test planner" in system:
        return json.dumps({"thought": "done", "action": "final", "plan": [
            {"id": "C1", "criterion": "AC1", "category": "regression", "endpoint": "GET /products/{product_id}",
             "goal": "unknown product returns 404", "expected_status": 404}]})
    if "write ONE API test" in system:
        return json.dumps({"name": "unknown product is 404", "criterion": "AC1", "category": "regression",
                           "steps": [{"method": "GET", "path": "/products/999", "expect": {"status": 404}}]})
    return "{}"


def test_graph_bug_fix_route_with_differential_check(tmp_path):
    trace = Trace("TW-107")
    b = ScriptedBackend(scripted)
    rt = Runtime(backends={"S": b, "M": b, "L": b}, trace=trace,
                 tools=ToolBox(trace=trace, queue=ApprovalQueue(tmp_path)),
                 memory=EpisodicMemory(tmp_path / "m.jsonl"), queue=ApprovalQueue(tmp_path), config=Config())
    ticket = {"id": "TW-107", "title": "Bug: unknown product returns 200", "description": "GET /products/999",
              "criteria": {"AC1": "GET /products/999 returns 404."}}
    final = run_ticket(ticket, rt, [], ["B8_UNKNOWN_PRODUCT_200"])
    assert final["route"] == "bug_fix"
    assert final["outcome"]["status"] == "tests_ready"
    assert final["results"][0]["passed"] and final["results"][0]["passed_before_fix"] is False


def test_graph_low_confidence_falls_back_to_human(tmp_path):
    trace = Trace("T")
    b = ScriptedBackend(lambda s, u: '{"route": "new_feature", "confidence": 0.3, "reason": "unsure"}')
    rt = Runtime(backends={"S": b, "M": b, "L": b}, trace=trace, tools=ToolBox(trace=trace),
                 memory=EpisodicMemory(tmp_path / "m.jsonl"), queue=ApprovalQueue(tmp_path))
    final = run_ticket({"id": "T", "title": "x", "criteria": {"AC1": "y"}}, rt)
    assert final["route"] == "human_review" and final["outcome"]["status"] == "escalated"


def test_criterion_endpoint_and_query():
    from testwright.agent import criterion_endpoint, criterion_query, missing_query
    assert criterion_endpoint("Cancelling a newly placed order returns 200.") == "POST /orders/{order_id}/cancel"
    assert criterion_endpoint("GET /products with max_price 30 returns the French press.") == "GET /products"
    assert criterion_query("GET /orders with status=active.", "GET /orders") == {"status": "active"}
    test = {"steps": [{"method": "GET", "path": "/products", "expect": {"status": 200}}]}
    assert missing_query(test, "GET /products with max_price 30 returns X") == {"max_price": 30}
    test["steps"][0]["query"] = {"max_price": 30.0}
    assert missing_query(test, "GET /products with max_price 30 returns X") == {}


def test_scenario_outcome_and_skeleton_runs():
    from testwright.agent import skeleton_test, stated_outcomes
    from testwright.dsl import Suite
    from testwright.sandbox import run_suite
    crit = "After alice places an order and cancels it, GET /orders with status=active does not contain that order."
    assert stated_outcomes(crit) == {"items_not_contain": {"id": "${oid}"}}
    sk = skeleton_test({"id": "C1", "criterion": "AC1", "endpoint": "GET /orders", "expected_status": 200}, crit)
    suite = Suite.model_validate({"ticket": "T", "tests": [sk]})
    assert run_suite(suite, set())[0].passed
    assert not run_suite(suite, {"B11_CANCELLED_LISTED_AS_ACTIVE"})[0].passed


def test_error_response_items_assertion_is_repaired():
    from testwright.agent import alignment_problems, auto_repair
    crit = 'An expired code (OLD20) is rejected with 400 and a message containing "expired".'
    test = {"name": "t", "criterion": "AC2", "steps": [
        {"as": "alice", "method": "POST", "path": "/orders", "json": {"discount_code": "OLD20"},
         "expect": {"status": 400, "items_contain": {"name": "expired"}}}]}
    probs = alignment_problems(test, {"endpoint": "POST /orders", "expected_status": 400}, crit)
    assert any("not items" in p for p in probs)
    fixed = auto_repair(test, {"source": "rule:alignment", "reason": "; ".join(probs)}, crit, "POST /orders")
    assert fixed["steps"][-1]["expect"] == {"status": 400, "detail_contains": "expired"}


def test_unquoted_message_is_not_evidence_and_unstated_success_status_is_repaired():
    from testwright.agent import auto_repair, evidence_for
    ev, un = evidence_for(["detail does not contain 'Unknown code'"], "An unknown code is rejected with 404.")
    assert not ev and un
    ev, _ = evidence_for(["detail does not contain 'expired'"], 'rejected with 400 and a message containing "expired".')
    assert ev
    test = {"name": "t", "steps": [{"method": "POST", "path": "/orders", "expect": {"status": 200}}]}
    fixed = auto_repair(test, {"source": "rule:unstated_assertion", "reason": "asserts values the criterion does not "
                               "state: expected status 200, got 201"}, "Placing an order reduces the total.", "POST /orders")
    assert fixed["steps"][-1]["expect"]["status"] == 201


def test_diagnose_attributes_failures_to_components(tmp_path):
    from testwright.diagnose import diagnose, report
    trace = {"ticket": "T", "breaker_trips": ["loop detected"], "metrics": {}, "events": [
        {"node": "router", "kind": "route", "name": "bug_fix", "ok": True, "detail": "conf=0.9"},
        {"node": "planner", "kind": "gate", "name": "plan_validation", "ok": False, "detail": "C1: bad | sent: {}"},
        {"node": "planner", "kind": "gate", "name": "endpoint_corrected", "ok": False, "detail": "C1: a -> b"},
        {"node": "planner", "kind": "gate", "name": "plan_ready", "ok": False, "detail": "1 cases (fallback plan)"},
        {"node": "planner", "kind": "tool", "name": "drop_table", "ok": False, "detail": ""},
        {"node": "worker", "kind": "gate", "name": "skeleton_fallback", "ok": False, "detail": "C1"},
        {"node": "critic", "kind": "gate", "name": "verdicts", "ok": False,
         "detail": '{"pass": 0, "test_bug": 1, "product_bug": 0}'},
        {"node": "outcome", "kind": "outcome", "name": "tests_ready", "ok": True, "detail": ""}]}
    comps = [c for c, _ in diagnose(trace)]
    assert comps == ["planner", "planner", "planner", "tool call", "worker", "critic", "breaker"]
    f = tmp_path / "t.json"
    f.write_text(json.dumps(trace))
    assert report(f).startswith("T · status: tests_ready · route: bug_fix")
