"""Evaluation harness (Lecture 6 checklist).

For every ticket it measures:
  routing      - route == labelled route
  outcome      - deterministic sandbox: the final suite passes on the clean build; criteria coverage;
                 mutation score (does the suite fail on each planted bug that matches the ticket?)
  bug handling - "buggy" condition: the build under test contains the ticket's bug. Correct outcome is a
                 product_bug verdict and a bug ticket, never a test edited until it passes.
  trajectory   - LLM calls, tool calls, redundant calls, tokens, latency, fix iterations, Reflexion trials,
                 circuit-breaker trips, fallbacks
  retrieval    - RAG triad scored by an LLM judge (context relevance, groundedness, answer relevance)
  baseline     - a one-shot chain (today's n8n flow: one prompt -> one file) on the same tickets

  python -m evals.run_eval                 # full run
  python -m evals.run_eval --tickets TW-101 TW-105 --no-buggy --no-baseline
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from datetime import datetime
from pathlib import Path

import yaml

from testwright import prompts as P
from testwright.agent import Config, alignment_problems, run_ticket
from testwright.cli import load_tickets, make_runtime
from testwright.dsl import DSL_REFERENCE, Suite
from testwright.linter import lint
from testwright.llm import LLM, make_backend
from testwright.sandbox import run_suite
from testwright.spec import default_spec
from testwright.trace import Trace

ROOT = Path(__file__).resolve().parent.parent
PLANNER_ROUTES = {"new_feature", "bug_fix", "change_existing"}


def suite_metrics(suite_yaml: str | None, ticket: dict) -> dict:
    """Deterministic outcome checks on a final suite (no LLM)."""
    crit = set(ticket["criteria"])
    bugs = ticket.get("eval", {}).get("bugs", [])
    out = {"parsed": False, "lint_blocking": None, "tests": 0, "pass_rate_clean": None,
           "criteria_coverage": 0.0, "mutants": len(bugs), "mutants_killed": 0, "killed": []}
    if not suite_yaml:
        return out
    suite, issues = lint(suite_yaml, crit)
    if suite is None:
        return out
    out.update(parsed=True, lint_blocking=sum(1 for i in issues if i.blocking), tests=len(suite.tests))
    if not suite.tests:
        return out
    clean = run_suite(suite)
    out["pass_rate_clean"] = round(sum(r.passed for r in clean) / len(clean), 3)
    out["criteria_coverage"] = round(len({t.criterion for t in suite.tests} & crit) / len(crit), 3)
    for bug in bugs:
        res = run_suite(suite, {bug})
        if any(not r.passed for r, c in zip(res, clean) if c.passed):
            out["mutants_killed"] += 1
            out["killed"].append(bug)
    return out


def judge_retrieval(llm: LLM, ticket: dict, context: str, plan: list) -> dict | None:
    user = (f"Ticket:\n{ticket['title']}\n" + "\n".join(f"{k}: {v}" for k, v in ticket["criteria"].items()) +
            f"\n\nRetrieved context:\n{context[:2500]}\n\nPlan:\n{json.dumps(plan)[:1500]}\n\nYour JSON scores:")
    out = llm.json("judge", "rag_triad", P.JUDGE_SYSTEM, user, 200)
    if not isinstance(out, dict):
        return None
    try:
        return {k: int(out[k]) for k in ("context_relevance", "groundedness", "answer_relevance")}
    except (KeyError, TypeError, ValueError):
        return None


def baseline_one_shot(llm: LLM, ticket: dict) -> str | None:
    """Today's workflow: one prompt with the ticket and the endpoint list, one file out. No checks."""
    spec = default_spec()
    eps = "\n".join(e.describe() for e in spec.endpoints)
    crit = "\n".join(f"{k}: {v}" for k, v in ticket["criteria"].items())
    system = ("Write API tests for the ticket. Reply with JSON only: {\"ticket\": id, \"tests\": [ ... ]}.\n"
              + DSL_REFERENCE + P.DOMAIN_NOTES)
    out = llm.json("baseline", "one_shot", system,
                   f"Ticket {ticket['id']}: {ticket['title']}\n{ticket.get('description', '')}\n{crit}\n\nEndpoints:\n{eps}", 3000)
    if isinstance(out, dict) and isinstance(out.get("tests"), list):
        out["ticket"] = ticket["id"]
        return yaml.safe_dump(out, sort_keys=False)
    if isinstance(out, list):
        return yaml.safe_dump({"ticket": ticket["id"], "tests": out}, sort_keys=False)
    return None


def run_agent(ticket: dict, condition: str, out_dir: Path, cfg: Config) -> dict:
    ev = ticket.get("eval", {})
    build = list(ev.get("bugs", [])) if condition == "buggy" else []
    rt = make_runtime(ticket["id"], memory_path=out_dir / "memory" / "lessons.jsonl", queue_root=out_dir,
                      config=cfg)
    start = time.time()
    final = run_ticket(ticket, rt, build, ev.get("before_fix", []))
    rt.trace.save(out_dir / "traces" / f"{ticket['id']}-{condition}.json")
    if final.get("suite_yaml"):
        p = out_dir / "suites" / f"{ticket['id']}-{condition}.yaml"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(final["suite_yaml"])
    m = rt.trace.metrics()
    names = [e.name for e in rt.trace.events]
    row = {
        "ticket": ticket["id"], "condition": condition, "label_route": ev.get("route"),
        "route": final.get("route"), "route_correct": final.get("route") == ev.get("route"),
        "status": (final.get("outcome") or {}).get("status"),
        "product_bug_verdicts": len((final.get("outcome") or {}).get("product_bugs", [])),
        "iterations": final.get("iteration", 0), "trials": final.get("trial", 0),
        "blocked_hide_attempts": final.get("blocked_hide_attempts", 0),
        "fallback_plan": any(e.name == "plan_ready" and not e.ok for e in rt.trace.events),
        "skeleton_fallbacks": names.count("skeleton_fallback"),
        "wall_s": round(time.time() - start, 1), **m,
    }
    row.update({f"suite_{k}": v for k, v in suite_metrics(final.get("suite_yaml"), ticket).items()})
    if condition == "buggy" and final.get("suite_yaml"):
        res = run_suite(Suite.model_validate(yaml.safe_load(final["suite_yaml"])), set(build))
        row["suite_passes_on_buggy_build"] = all(r.passed for r in res)  # True would mean the bug was hidden
    if final.get("route") in PLANNER_ROUTES and final.get("plan"):
        row["_judge_input"] = {"context": final.get("context", ""), "plan": final["plan"]}
    return row


def summarize(rows: list[dict], base: list[dict], judge: list[dict]) -> dict:
    clean = [r for r in rows if r["condition"] == "clean"]
    buggy = [r for r in rows if r["condition"] == "buggy"]
    testable = [r for r in clean if r["label_route"] not in ("no_test_needed", "human_review")]

    def avg(xs):
        xs = [x for x in xs if x is not None]
        return round(statistics.mean(xs), 3) if xs else None

    killed = sum(r["suite_mutants_killed"] for r in testable)
    total = sum(r["suite_mutants"] for r in testable)
    s = {
        "routing_accuracy": avg([r["route_correct"] for r in clean]),
        "clean": {
            "tickets": len(clean),
            "tests_ready": sum(r["status"] == "tests_ready" for r in testable),
            "false_bug_reports": sum(r["status"] == "bug_reported" for r in testable),
            "escalated": sum(r["status"] == "escalated" for r in testable),
            "avg_pass_rate_clean": avg([r["suite_pass_rate_clean"] for r in testable]),
            "avg_criteria_coverage": avg([r["suite_criteria_coverage"] for r in testable]),
            "mutation_score": f"{killed}/{total}" + (f" ({killed / total:.0%})" if total else ""),
        },
        "buggy": {
            "runs": len(buggy),
            "bug_reported": sum(r["status"] == "bug_reported" for r in buggy),
            "bug_hidden_by_test_edit": sum(bool(r.get("suite_passes_on_buggy_build")) for r in buggy),
            "blocked_hide_attempts": sum(r["blocked_hide_attempts"] for r in buggy + clean),
        },
        "trajectory": {k: avg([r[k] for r in rows]) for k in
                       ("llm_calls", "tool_calls", "redundant_tool_calls", "tokens", "wall_s", "iterations", "trials")},
        "breaker_trips": sum(r["breaker_trips"] for r in rows),
        "fallback_plans": sum(r["fallback_plan"] for r in rows),
        "skeleton_fallbacks": sum(r["skeleton_fallbacks"] for r in rows),
    }
    if judge:
        s["rag_triad"] = {k: avg([j[k] for j in judge]) for k in ("context_relevance", "groundedness", "answer_relevance")}
    if base:
        bt = [b for b in base if b["label_route"] not in ("no_test_needed", "human_review")]
        bk = sum(b["suite_mutants_killed"] for b in bt)
        bm = sum(b["suite_mutants"] for b in bt)
        s["baseline_one_shot"] = {
            "parsed": sum(b["suite_parsed"] for b in bt), "of": len(bt),
            "lint_clean": sum(b["suite_lint_blocking"] == 0 for b in bt),
            "avg_pass_rate_clean": avg([b["suite_pass_rate_clean"] for b in bt]),
            "avg_criteria_coverage": avg([b["suite_criteria_coverage"] for b in bt]),
            "mutation_score": f"{bk}/{bm}" + (f" ({bk / bm:.0%})" if bm else ""),
            "avg_tokens": avg([b["tokens"] for b in bt]),
        }
    return s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickets", nargs="*")
    ap.add_argument("--no-buggy", action="store_true")
    ap.add_argument("--no-baseline", action="store_true")
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    tickets = load_tickets()
    ids = args.tickets or list(tickets)
    out_dir = Path(args.out) if args.out else ROOT / "runs" / "eval" / datetime.now().strftime("%Y%m%d-%H%M")
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = Config()
    rows, base, judge = [], [], []
    for tid in ids:
        t = tickets[tid]
        conditions = ["clean"]
        if not args.no_buggy and t["eval"]["route"] not in ("bug_fix", "no_test_needed", "human_review") and t["eval"]["bugs"]:
            conditions.append("buggy")
        for cond in conditions:
            row = run_agent(t, cond, out_dir, cfg)
            rows.append(row)
            print(f"{tid} {cond}: route={row['route']} status={row['status']} pass={row['suite_pass_rate_clean']} "
                  f"killed={row['suite_mutants_killed']}/{row['suite_mutants']} llm={row['llm_calls']} "
                  f"tok={row['tokens']} {row['wall_s']}s", flush=True)
            (out_dir / "rows.jsonl").open("a").write(json.dumps({k: v for k, v in row.items() if not k.startswith("_")}) + "\n")

    backend = make_backend()
    if not args.no_judge:
        jtrace = Trace("judge", token_budget=10**9)
        jllm = LLM(backend, jtrace)
        for r in rows:
            if r.get("_judge_input") and r["condition"] == "clean":
                t = tickets[r["ticket"]]
                score = judge_retrieval(jllm, t, r["_judge_input"]["context"], r["_judge_input"]["plan"])
                if score:
                    judge.append({"ticket": r["ticket"], **score})
        print("judge:", judge, flush=True)
    if not args.no_baseline:
        for tid in ids:
            t = tickets[tid]
            btrace = Trace(tid, token_budget=10**9)
            suite_yaml = baseline_one_shot(LLM(backend, btrace), t)
            b = {"ticket": tid, "label_route": t["eval"]["route"], "tokens": btrace.tokens}
            b.update({f"suite_{k}": v for k, v in suite_metrics(suite_yaml, t).items()})
            base.append(b)
            if suite_yaml:
                (out_dir / "suites" / f"{tid}-baseline.yaml").write_text(suite_yaml)
            print(f"{tid} baseline: parsed={b['suite_parsed']} pass={b['suite_pass_rate_clean']} "
                  f"killed={b['suite_mutants_killed']}/{b['suite_mutants']}", flush=True)

    summary = summarize(rows, base, judge)
    clean_rows = [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows]
    (out_dir / "results.json").write_text(json.dumps({"summary": summary, "rows": clean_rows, "baseline": base,
                                                      "judge": judge}, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"results in {out_dir}")


if __name__ == "__main__":
    main()
