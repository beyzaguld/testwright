"""Worker alone: one worker on hand-written planned cases, without the router, planner, critic or repair loop.

For every case in data/worker_cases.yaml the worker node writes one test exactly as it does in the
pipeline (one retry with the rejection reasons, then a deterministic skeleton). The test is then
linted and run on the clean build and on the case's planted bug.

  python -m evals.worker_alone
  python -m evals.worker_alone --cases WC-01 WC-07 --out runs/eval/worker_alone

Reported per case and in total:
  first_try      accepted by the worker's checks on the first reply
  after_retry    accepted after the one retry
  skeleton       both replies rejected, the deterministic skeleton was used
  passes_clean   the final test passes on the clean build
  bug_caught     the final test passes on the clean build and fails with the planted bug
Bugs caught are also reported for model-written tests only, so the skeletons do not get the credit.
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import yaml

from evals.component_common import ROOT, load_yaml, out_dir_for, runtime_and_nodes, write_jsonl
from testwright.linter import lint
from testwright.llm import make_backend
from testwright.sandbox import run_suite


def run_case(nodes: dict, item: dict) -> dict:
    t, case = item["ticket"], dict(item["case"])
    route = "bug_fix" if case["category"] == "regression" else "new_feature"
    out = nodes["worker"]({"case": case, "ticket": t, "model_tier": "M", "lessons": [], "route": route})
    return out["cases"][0]


def score(test: dict, item: dict, events: list) -> dict:
    t, ev = item["ticket"], item["eval"]
    rejected = sum(1 for e in events if e.name == "worker_output_check")
    skeleton = any(e.name == "skeleton_fallback" for e in events)
    how = "skeleton" if skeleton else ("first_try" if rejected == 0 else "after_retry")
    suite_yaml = yaml.safe_dump({"ticket": t["id"], "tests": [test]}, sort_keys=False, allow_unicode=True)
    suite, issues = lint(suite_yaml, set(t["criteria"]))
    row = {"how": how, "rejections": rejected, "lint_blocking": sum(i.blocking for i in issues),
           "passes_clean": False, "bug": ev.get("bug"), "bug_caught": None}
    if suite is not None and suite.tests:
        clean = run_suite(suite)[0]
        row["passes_clean"] = clean.passed
        if not clean.passed:
            row["clean_failure"] = clean.summary()[:300]
        if ev.get("bug"):
            buggy = run_suite(suite, {ev["bug"]})[0]
            row["bug_caught"] = clean.passed and not buggy.passed
    elif ev.get("bug"):
        row["bug_caught"] = False
    return row


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    with_bug = [r for r in rows if r["bug"]]
    model_with_bug = [r for r in with_bug if r["how"] != "skeleton"]

    def frac(k: int, m: int) -> str:
        return f"{k}/{m}" + (f" ({k / m:.0%})" if m else "")

    return {
        "cases": n,
        "first_try": frac(sum(r["how"] == "first_try" for r in rows), n),
        "after_retry": frac(sum(r["how"] == "after_retry" for r in rows), n),
        "skeleton": frac(sum(r["how"] == "skeleton" for r in rows), n),
        "lint_clean": frac(sum(r["lint_blocking"] == 0 for r in rows), n),
        "passes_clean": frac(sum(r["passes_clean"] for r in rows), n),
        "bugs_caught": frac(sum(bool(r["bug_caught"]) for r in with_bug), len(with_bug)),
        "bugs_caught_by_model_tests": frac(sum(bool(r["bug_caught"]) for r in model_with_bug), len(model_with_bug)),
        "by_category": {c: {"first_try": frac(sum(r["how"] == "first_try" for r in sub), len(sub)),
                            "bugs_caught": frac(sum(bool(r["bug_caught"]) for r in sub if r["bug"]),
                                                sum(1 for r in sub if r["bug"]))}
                        for c in sorted({r["category"] for r in rows})
                        for sub in [[r for r in rows if r["category"] == c]]},
        "avg_llm_calls": round(statistics.mean(r["llm_calls"] for r in rows), 2) if rows else None,
        "avg_tokens": round(statistics.mean(r["tokens"] for r in rows)) if rows else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases-file", default=str(ROOT / "data" / "worker_cases.yaml"))
    ap.add_argument("--cases", nargs="*", help="only these ticket ids")
    ap.add_argument("--backend", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    items = load_yaml(Path(args.cases_file))
    if args.cases:
        items = [i for i in items if i["ticket"]["id"] in args.cases]
    out = out_dir_for(args.out, "worker_alone")
    for sub in ("traces", "tests"):
        (out / sub).mkdir(exist_ok=True)
    backend = make_backend(args.backend)

    rows = []
    for item in items:
        tid = item["ticket"]["id"]
        rt, nodes = runtime_and_nodes(backend, tid, out)
        test = run_case(nodes, item)
        m = rt.trace.metrics()
        row = {"case": tid, "category": item["case"]["category"], **score(test, item, rt.trace.events),
               "llm_calls": m["llm_calls"], "tokens": m["tokens"]}
        rows.append(row)
        write_jsonl(out / "rows.jsonl", row)
        rt.trace.save(out / "traces" / f"{tid}.json")
        (out / "tests" / f"{tid}.yaml").write_text(yaml.safe_dump(test, sort_keys=False, allow_unicode=True))
        print(f"{tid} {row['category']:10s} {row['how']:11s} clean={row['passes_clean']} "
              f"bug={row['bug'] or '-'} caught={row['bug_caught']} llm={row['llm_calls']}", flush=True)

    summary = summarize(rows)
    (out / "results.json").write_text(json.dumps({"cases_file": args.cases_file, "summary": summary, "rows": rows},
                                                 indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2))
    print(f"results in {out}")


if __name__ == "__main__":
    main()
