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
  baselines    - see evals/baselines.py:
                 one_shot       today's n8n flow (one prompt -> one file), unchanged
                 one_shot_fair  same single call, prompt states the criterion-id and key rules
                 retry          compute-matched generate -> lint -> run -> feedback loop
                 Each baseline suite is scored strictly (like the agent) and leniently (format slips repaired).

  python -m evals.run_eval                 # full run: agent + all baselines
  python -m evals.run_eval --tickets TW-101 TW-105 --no-buggy --no-baseline
  python -m evals.run_eval --baseline-only # baselines only (minutes instead of an hour)
  python -m evals.run_eval --baseline-only --baselines retry --retry-calls 6 --retry-tokens 7400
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
from evals import baselines as B
from testwright.dsl import Suite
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


BASELINES = ("one_shot", "one_shot_fair", "retry")


def run_baseline(variant: str, ticket: dict, condition: str, backend, out_dir: Path, args) -> dict:
    """Run one baseline on one ticket and score its suite strictly and leniently."""
    ev = ticket.get("eval", {})
    build = set(ev.get("bugs", [])) if condition == "buggy" else set()
    trace = Trace(f"{ticket['id']}-{variant}-{condition}", token_budget=10**9)
    llm = LLM(backend, trace)
    start = time.time()
    if variant == "retry":
        suite_yaml, attempts = B.retry(llm, ticket, build, args.retry_calls, args.retry_tokens)
    else:
        suite_yaml, attempts = B.one_shot(llm, ticket, fair=(variant == "one_shot_fair"))
    lenient_yaml, repairs = B.lenient_normalize(suite_yaml, ticket)

    d = out_dir / "baselines" / variant
    d.mkdir(parents=True, exist_ok=True)
    stem = f"{ticket['id']}-{condition}"
    (d / f"{stem}.attempts.json").write_text(B.attempts_json(attempts))
    trace.save(d / f"{stem}.trace.json")
    if suite_yaml:
        (d / f"{stem}.yaml").write_text(suite_yaml)
    if lenient_yaml:
        (d / f"{stem}.lenient.yaml").write_text(lenient_yaml)

    m = trace.metrics()
    row = {"variant": variant, "ticket": ticket["id"], "condition": condition, "label_route": ev.get("route"),
           "llm_calls": m["llm_calls"], "tokens": m["tokens"], "wall_s": round(time.time() - start, 1),
           "extracted": any(a["extracted"] for a in attempts),
           "converged": any(a.get("ok") for a in attempts) if variant == "retry" else None,
           **{f"repair_{k}": v for k, v in repairs.items()}}
    row.update({f"strict_{k}": v for k, v in suite_metrics(suite_yaml, ticket).items()})
    row.update({f"lenient_{k}": v for k, v in suite_metrics(lenient_yaml, ticket).items()})
    if condition == "buggy":
        # caught: the final suite fails on the buggy build where it passes on the clean one.
        # hidden_by_edit: an earlier attempt caught the bug, the final suite no longer does
        #                 (the loop "fixed" the test instead of reporting the product).
        caught = B.detects_bug(suite_yaml, ticket, build)
        caught_earlier = any(B.detects_bug(a.get("suite_yaml"), ticket, build) for a in attempts[:-1])
        row["bug_caught"] = caught
        row["bug_hidden_by_edit"] = caught_earlier and not caught
    return row


def summarize_baselines(base: list[dict]) -> dict:
    def avg(xs):
        xs = [x for x in xs if x is not None]
        return round(statistics.mean(xs), 3) if xs else None

    out = {}
    for variant in BASELINES:
        rows = [b for b in base if b["variant"] == variant]
        if not rows:
            continue
        clean = [b for b in rows if b["condition"] == "clean"
                 and b["label_route"] not in ("no_test_needed", "human_review")]
        v = {"testable_tickets": len(clean),
             "avg_llm_calls": avg([b["llm_calls"] for b in clean]),
             "avg_tokens": avg([b["tokens"] for b in clean])}
        if variant == "retry":
            v["converged"] = sum(bool(b["converged"]) for b in clean)
        for mode in ("strict", "lenient"):
            k = sum(b[f"{mode}_mutants_killed"] for b in clean)
            n = sum(b[f"{mode}_mutants"] for b in clean)
            v[mode] = {
                "parsed": sum(b[f"{mode}_parsed"] for b in clean),
                "lint_clean": sum(b[f"{mode}_lint_blocking"] == 0 for b in clean),
                "avg_pass_rate_clean": avg([b[f"{mode}_pass_rate_clean"] for b in clean]),
                "avg_criteria_coverage": avg([b[f"{mode}_criteria_coverage"] for b in clean]),
                "mutation_score": f"{k}/{n}" + (f" ({k / n:.0%})" if n else ""),
            }
        buggy = [b for b in rows if b["condition"] == "buggy"]
        if buggy:
            v["buggy"] = {"runs": len(buggy),
                          "bug_caught_by_final_suite": sum(b["bug_caught"] for b in buggy),
                          "bug_hidden_by_test_edit": sum(b["bug_hidden_by_edit"] for b in buggy),
                          "bug_never_caught": sum(not b["bug_caught"] and not b["bug_hidden_by_edit"] for b in buggy)}
        out[variant] = v
    return out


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
        "routing_accuracy": avg([r["route_correct"] for r in clean]) if clean else None,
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
        s["baselines"] = summarize_baselines(base)
    return s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickets", nargs="*")
    ap.add_argument("--no-buggy", action="store_true")
    ap.add_argument("--no-baseline", action="store_true")
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--baseline-only", action="store_true", help="skip the agent; run only the baselines")
    ap.add_argument("--baselines", nargs="+", choices=BASELINES, default=list(BASELINES))
    ap.add_argument("--retry-calls", type=int, default=6, help="max LLM calls per ticket for the retry baseline")
    ap.add_argument("--retry-tokens", type=int, default=7_400,
                    help="token budget per ticket for the retry baseline (Testwright's average in full5)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    tickets = load_tickets()
    ids = args.tickets or list(tickets)
    out_dir = Path(args.out) if args.out else ROOT / "runs" / "eval" / datetime.now().strftime("%Y%m%d-%H%M")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "args.json").write_text(json.dumps(vars(args), indent=2))
    cfg = Config()
    rows, base, judge = [], [], []

    def conditions_for(t: dict) -> list[str]:
        conds = ["clean"]
        if not args.no_buggy and t["eval"]["route"] not in ("bug_fix", "no_test_needed", "human_review") and t["eval"]["bugs"]:
            conds.append("buggy")
        return conds

    if not args.baseline_only:
        for tid in ids:
            t = tickets[tid]
            for cond in conditions_for(t):
                row = run_agent(t, cond, out_dir, cfg)
                rows.append(row)
                print(f"{tid} {cond}: route={row['route']} status={row['status']} pass={row['suite_pass_rate_clean']} "
                      f"killed={row['suite_mutants_killed']}/{row['suite_mutants']} llm={row['llm_calls']} "
                      f"tok={row['tokens']} {row['wall_s']}s", flush=True)
                (out_dir / "rows.jsonl").open("a").write(json.dumps({k: v for k, v in row.items() if not k.startswith("_")}) + "\n")

    backend = make_backend()
    if not args.no_judge and rows:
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
        for variant in args.baselines:
            for tid in ids:
                t = tickets[tid]
                # Only the retry loop runs tests, so only it can hide a bug: run it on the buggy build too.
                conds = conditions_for(t) if variant == "retry" else ["clean"]
                for cond in conds:
                    b = run_baseline(variant, t, cond, backend, out_dir, args)
                    base.append(b)
                    print(f"{tid} {variant} {cond}: strict parsed={b['strict_parsed']} cov={b['strict_criteria_coverage']} "
                          f"killed={b['strict_mutants_killed']}/{b['strict_mutants']} | lenient "
                          f"cov={b['lenient_criteria_coverage']} killed={b['lenient_mutants_killed']}/{b['lenient_mutants']} "
                          f"| llm={b['llm_calls']} tok={b['tokens']}"
                          + (f" caught={b['bug_caught']} hidden_by_edit={b['bug_hidden_by_edit']}" if cond == "buggy" else ""), flush=True)
                    (out_dir / "baseline_rows.jsonl").open("a").write(json.dumps(b) + "\n")

    summary = summarize(rows, base, judge)
    clean_rows = [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows]
    (out_dir / "results.json").write_text(json.dumps({"summary": summary, "rows": clean_rows, "baseline": base,
                                                      "judge": judge}, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"results in {out_dir}")


if __name__ == "__main__":
    main()
