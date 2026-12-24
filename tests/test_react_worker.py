"""The bounded ReAct worker (TW_WORKER=react)."""
import json
from pathlib import Path

import yaml

from evals.component_common import runtime_and_nodes
from testwright.agent import Config, missing_outcomes, unstated_failures
from testwright.llm import ScriptedBackend

CASES = {i["ticket"]["id"]: i for i in yaml.safe_load(
    (Path(__file__).parent.parent / "data" / "worker_cases.yaml").read_text(encoding="utf-8"))}


def _run(tmp_path, case_id, drafts, bugs=(), max_turns=5):
    """Each draft is (tool name, test dict)."""
    left = list(drafts)

    def fn(_system, _user):
        name, test = left.pop(0) if len(left) > 1 else left[0]
        return "<tool_call>" + json.dumps({"name": name, "arguments": {"test": test}}) + "</tool_call>"
    item = CASES[case_id]
    rt, nodes = runtime_and_nodes(ScriptedBackend(fn), case_id, tmp_path,
                                  Config(worker_mode="react", worker_max_turns=max_turns))
    test = nodes["worker"]({"case": dict(item["case"]), "ticket": item["ticket"], "model_tier": "M", "lessons": [],
                            "route": "new_feature", "build_bugs": list(bugs)})["cases"][0]
    return test, rt.trace.events


def _with(test, **expect):
    t = json.loads(json.dumps(test))
    t["steps"][-1]["expect"].update(expect)
    return t


def test_invented_message_is_corrected_after_a_run(tmp_path):
    good = CASES["WC-08"]["eval"]["reference"]
    test, ev = _run(tmp_path, "WC-08", [("run_test", _with(good, detail_contains="Caller is not an admin")),
                                        ("run_test", good)])
    assert "detail_contains" not in test["steps"][-1]["expect"]
    assert [e.detail for e in ev if e.name == "react_result"] == ["C1: passes"]
    assert sum(e.kind == "llm" for e in ev) == 2


def test_real_bug_is_kept_as_a_failing_test(tmp_path):
    good = CASES["WC-08"]["eval"]["reference"]
    hidden = _with(good, status=201)  # tries to make the bug disappear
    test, ev = _run(tmp_path, "WC-08", [("run_test", good), ("run_test", hidden), ("submit_test", good)],
                    bugs=["B7_CUSTOMER_CAN_CREATE_PRODUCT"])
    assert test["steps"][-1]["expect"]["status"] == 403
    assert any(e.name == "worker_output_check" for e in ev)  # the 201 draft was rejected
    assert [e.detail for e in ev if e.name == "react_result"] == ["C1: fails on a stated value"]


def test_unstated_failure_cannot_be_submitted_and_loop_is_bounded(tmp_path):
    bad = _with(CASES["WC-08"]["eval"]["reference"], detail_contains="Caller is not an admin")
    _, ev = _run(tmp_path, "WC-08", [("submit_test", bad)], max_turns=3)
    assert sum(e.kind == "llm" for e in ev) == 3
    assert [e.detail for e in ev if e.name == "react_result"] == ["C1: turn limit"]


def test_no_usable_draft_falls_back_to_the_skeleton(tmp_path):
    _, ev = _run(tmp_path, "WC-08", [("run_test", {})], max_turns=2)
    assert any(e.name == "skeleton_fallback" for e in ev)


def test_setup_step_failure_is_the_tests_own_mistake():
    text = ("test 'x' (AC1, auth): FAIL\n  step 1: POST /cart/items -> 201 (expected 201) cannot save cid: field 'id' "
            "not in response | body {}\n  step 2: GET /orders -> 200 (expected 403) status 200 != 403 | body {}")
    assert unstated_failures(text, "gets 403") == ["step 1: cannot save cid: field 'id' not in response"]


def test_value_cannot_be_copied_from_a_wrong_api(tmp_path):
    good = CASES["WC-01"]["eval"]["reference"]
    key, value = next(iter(good["steps"][-1]["expect"]["json"].items()))
    copied = _with(good, json={key: value - 2.25})
    dropped = json.loads(json.dumps(good))
    dropped["steps"][-1]["expect"].pop("json")
    test, ev = _run(tmp_path, "WC-01", [("run_test", good), ("run_test", copied), ("run_test", dropped),
                                        ("submit_test", good)], bugs=["B6_DISCOUNT_APPLIED_TWICE"])
    assert test["steps"][-1]["expect"]["json"][key] == value
    assert sum(e.name == "assertion_guard" for e in ev) + sum(e.name == "worker_output_check" for e in ev) >= 2
    assert [e.detail for e in ev if e.name == "react_result"] == ["C1: fails on a stated value"]


def test_test_written_as_the_tool_call_is_accepted(tmp_path):
    good = CASES["WC-08"]["eval"]["reference"]
    rt, nodes = runtime_and_nodes(ScriptedBackend(lambda s, u: "<tool_call>" + json.dumps(good) + "</tool_call>"),
                                  "WC-08", tmp_path, Config(worker_mode="react"))
    item = CASES["WC-08"]
    nodes["worker"]({"case": dict(item["case"]), "ticket": item["ticket"], "route": "new_feature"})
    assert [e.detail for e in rt.trace.events if e.name == "react_result"] == ["C1: passes"]


def test_miscalculated_stated_total_is_rejected_before_the_run(tmp_path):
    """TW-101: the model took 10% off the stated 22.5 and got 20.25, exactly what the double-discount bug returns."""
    crit = "A cart with 2 Coffee beans (12.5 each) gives total 22.5."
    test = {"steps": [{"method": "POST", "path": "/orders", "expect": {"status": 201, "json": {"total": 20.25}}}]}
    assert missing_outcomes(test, crit) == {"json": {"total": 22.5}}
    test["steps"][0]["expect"]["json"]["total"] = 22.50
    assert missing_outcomes(test, crit) == {}


def test_copied_items_list_is_dropped_not_protected(tmp_path):
    good = CASES["WC-05"]["eval"]["reference"]
    with_list = _with(good, json={"items": [{"id": 3, "name": "Grinder", "price": 80.0}]})
    test, ev = _run(tmp_path, "WC-05", [("run_test", with_list), ("submit_test", with_list), ("run_test", good)])
    assert "json" not in test["steps"][-1]["expect"]
    assert not any(e.name == "assertion_guard" for e in ev)
    assert [e.detail for e in ev if e.name == "react_result"] == ["C1: passes"]
