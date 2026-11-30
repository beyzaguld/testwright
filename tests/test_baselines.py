"""Baselines: lenient scoring and the retry loop, with a scripted LLM (no model needed)."""
import json
from pathlib import Path

import yaml

from evals import baselines as B
from evals.run_eval import suite_metrics
from testwright.llm import LLM, ScriptedBackend
from testwright.trace import Trace

ROOT = Path(__file__).resolve().parent.parent
TICKET = {
    "id": "TW-101", "title": "Discount codes at checkout", "description": "",
    "criteria": {
        "AC1": "Placing an order with a valid code (WELCOME10, 10%) reduces the total by 10%.",
        "AC2": 'An expired code (OLD20) is rejected with 400 and a message containing "expired".',
        "AC3": "An unknown code is rejected with 404.",
    },
    "eval": {"route": "new_feature", "bugs": ["B1_EXPIRED_DISCOUNT_ACCEPTED"]},
}

EXPIRED_TEST = {
    "name": "expired code", "criterion": "AC2", "category": "negative",
    "steps": [
        {"as": "alice", "method": "POST", "path": "/cart/items", "json": {"product_id": 1, "quantity": 1},
         "expect": {"status": 201}},
        {"as": "alice", "method": "POST", "path": "/orders", "json": {"discount_code": "OLD20"},
         "expect": {"status": 400, "detail_contains": "expired"}},
    ],
}


def _llm(replies):
    it = iter(replies)
    seen = []

    def fn(system, user):
        seen.append((system, user))
        return next(it)

    return LLM(ScriptedBackend(fn), Trace("t", token_budget=10**9)), seen


def test_map_criterion():
    c = TICKET["criteria"]
    assert B.map_criterion("AC2", c) == "AC2"
    assert B.map_criterion("ac 3: unknown code", c) == "AC3"
    assert B.map_criterion("An unknown code is rejected with 404", c) == "AC3"
    assert B.map_criterion("Cart is empty", c) is None
    assert B.map_criterion(None, c) is None


def test_lenient_repairs_format_slips_only():
    bad = dict(EXPIRED_TEST, criterion=TICKET["criteria"]["AC2"][:60], extra_field=1)
    bad["steps"] = [dict(bad["steps"][0], params={"x": 1}), bad["steps"][1]]
    broken = {"name": "no steps", "criterion": "AC1", "category": "happy_path", "steps": []}
    suite_yaml = yaml.safe_dump({"ticket": "TW-101", "tests": [bad, broken]})

    assert suite_metrics(suite_yaml, TICKET)["parsed"] is False          # strict: whole file rejected
    fixed, stats = B.lenient_normalize(suite_yaml, TICKET)
    m = suite_metrics(fixed, TICKET)
    assert m["parsed"] and m["tests"] == 1 and m["criteria_coverage"] == round(1 / 3, 3)
    assert stats == {"dropped_keys": 2, "criteria_mapped": 1, "tests_dropped": 1}
    assert yaml.safe_load(fixed)["tests"][0]["steps"][1]["expect"] == EXPIRED_TEST["steps"][1]["expect"]


def test_lenient_on_saved_full5_baseline():
    """The real TW-101 baseline from full5 was rejected for one `params` key; lenient scoring recovers it."""
    saved = ROOT / "runs" / "eval" / "full5" / "suites" / "TW-101-baseline.yaml"
    if not saved.exists():
        return
    assert suite_metrics(saved.read_text(), TICKET)["parsed"] is False
    fixed, stats = B.lenient_normalize(saved.read_text(), TICKET)
    assert suite_metrics(fixed, TICKET)["parsed"] and stats["criteria_mapped"] >= 1


def test_one_shot_original_prompt_is_unchanged_and_fair_adds_rules():
    reply = json.dumps({"tests": [EXPIRED_TEST]})
    llm, seen = _llm([reply, reply])
    suite, attempts = B.one_shot(llm, TICKET)
    assert suite and attempts[0]["extracted"] and "Format rules" not in seen[0][0]
    B.one_shot(llm, TICKET, fair=True)
    assert "AC1, AC2, AC3" in seen[1][0]


def test_retry_feeds_back_errors_and_stops_when_clean():
    bad = json.dumps({"tests": [dict(EXPIRED_TEST, criterion="expired code")]})
    good = json.dumps({"tests": [EXPIRED_TEST]})
    llm, seen = _llm([bad, good, good])
    suite, attempts = B.retry(llm, TICKET, build=set())
    assert len(attempts) == 2 and attempts[-1]["ok"]
    assert "Linter errors" in seen[1][1] and "L003" in seen[1][1]
    assert suite_metrics(suite, TICKET)["criteria_coverage"] == round(1 / 3, 3)


def test_retry_can_hide_a_bug_on_the_buggy_build():
    """With a planted bug the honest test fails; a loop that only wants green tests may weaken it."""
    weakened = dict(EXPIRED_TEST, steps=[EXPIRED_TEST["steps"][0],
                                         dict(EXPIRED_TEST["steps"][1], expect={"status": 201})])
    llm, seen = _llm([json.dumps({"tests": [EXPIRED_TEST]}), json.dumps({"tests": [weakened]})])
    suite, attempts = B.retry(llm, TICKET, build={"B1_EXPIRED_DISCOUNT_ACCEPTED"})
    assert not attempts[0]["ok"] and "failed when run" in seen[1][1]
    assert attempts[1]["ok"]  # green, but only because the expectation was edited
    bugs = {"B1_EXPIRED_DISCOUNT_ACCEPTED"}
    assert B.detects_bug(attempts[0]["suite_yaml"], TICKET, bugs) and not B.detects_bug(suite, TICKET, bugs)


def test_retry_respects_call_and_token_budget():
    llm, _ = _llm(["no json here"] * 10)
    _, attempts = B.retry(llm, TICKET, build=set(), max_calls=3, token_budget=10**9)
    assert len(attempts) == 3
    llm, _ = _llm(["no json here"] * 10)
    _, attempts = B.retry(llm, TICKET, build=set(), max_calls=6, token_budget=1)
    assert len(attempts) == 1
