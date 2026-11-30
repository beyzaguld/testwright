"""Component evaluations: data sanity and both scripts with a scripted LLM (no model needed)."""
import json
from collections import Counter
from pathlib import Path

import yaml

from evals import router_alone, worker_alone
from evals.component_common import runtime_and_nodes
from testwright.agent import ROUTES
from testwright.dsl import Suite
from testwright.llm import ScriptedBackend
from testwright.sandbox import run_suite
from testwright.spec import default_spec

ROOT = Path(__file__).resolve().parent.parent
HELDOUT = yaml.safe_load((ROOT / "data" / "heldout_tickets.yaml").read_text())
CASES = yaml.safe_load((ROOT / "data" / "worker_cases.yaml").read_text())
BENCH = yaml.safe_load((ROOT / "data" / "tickets.yaml").read_text())


def test_heldout_tickets_are_balanced_and_new():
    assert len(HELDOUT) == 24 and len({t["id"] for t in HELDOUT}) == 24
    assert Counter(t["eval"]["route"] for t in HELDOUT) == {r: 4 for r in ROUTES}
    bench_titles = {t["title"].lower() for t in BENCH}
    assert not [t for t in HELDOUT if t["title"].lower() in bench_titles]
    assert all(t["criteria"] for t in HELDOUT)  # so the gate never short-cuts to human_review


def test_every_worker_case_is_achievable():
    spec = default_spec()
    bugs = []
    for item in CASES:
        case, ev = item["case"], item["eval"]
        assert spec.get(case["endpoint"]) is not None
        assert case["criterion"] in item["ticket"]["criteria"]
        suite = Suite.model_validate({"ticket": item["ticket"]["id"], "tests": [ev["reference"]]})
        assert run_suite(suite)[0].passed, item["ticket"]["id"]
        if ev["bug"]:
            bugs.append(ev["bug"])
            assert not run_suite(suite, {ev["bug"]})[0].passed, item["ticket"]["id"]
    assert len(set(bugs)) == 11  # every planted bug is in scope of exactly one case
    assert len(bugs) == 11


def _backend(fn):
    return ScriptedBackend(lambda system, user: fn(system, user))


def test_router_alone_scores_and_falls_back(tmp_path):
    replies = iter([json.dumps({"route": "new_feature", "confidence": 0.9, "reason": "new"}),
                    json.dumps({"route": "new_feature", "confidence": 0.9, "reason": "wrong"}),
                    json.dumps({"route": "bug_fix", "confidence": 0.3, "reason": "unsure"})])
    backend = _backend(lambda s, u: next(replies))
    rows = []
    for t in (HELDOUT[0], HELDOUT[4], HELDOUT[20]):  # new_feature, bug_fix, human_review
        rt, nodes = runtime_and_nodes(backend, t["id"], tmp_path)
        st = router_alone.route_ticket(nodes, t)
        rows.append({"label": t["eval"]["route"], "predicted": st["route"], "correct": st["route"] == t["eval"]["route"],
                     "reason": st["route_reason"], "note": t["eval"].get("note"), "llm_calls": 1, "tokens": 0})
    assert [r["predicted"] for r in rows] == ["new_feature", "new_feature", "human_review"]
    s = router_alone.summarize(rows)
    assert s["accuracy"].startswith("2/3") and s["low_confidence_fallbacks"] == 1
    assert s["mistakes"] == {"bug_fix -> new_feature": 1}


def test_worker_alone_first_try_and_skeleton(tmp_path):
    item = next(i for i in CASES if i["ticket"]["id"] == "WC-07")
    good = json.dumps(item["eval"]["reference"])
    rt, nodes = runtime_and_nodes(_backend(lambda s, u: good), "WC-07", tmp_path)
    test = worker_alone.run_case(nodes, item)
    row = worker_alone.score(test, item, rt.trace.events)
    assert row["how"] == "first_try" and row["passes_clean"] and row["bug_caught"]

    rt, nodes = runtime_and_nodes(_backend(lambda s, u: "no json"), "WC-07", tmp_path)
    test = worker_alone.run_case(nodes, item)
    row = worker_alone.score(test, item, rt.trace.events)
    assert row["how"] == "skeleton" and row["rejections"] == 2

    s = worker_alone.summarize([{**row, "category": "auth", "llm_calls": 2, "tokens": 0}])
    assert s["skeleton"].startswith("1/1") and s["bugs_caught_by_model_tests"].startswith("0/0")
