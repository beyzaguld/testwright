"""Reliability: pass@k vs pass^k (Lecture 6).

Runs each ticket k times with sampling (temperature > 0). A run succeeds when the agent ends in the
outcome the label expects and, for testable tickets, the final suite passes on the clean build and
covers every criterion.

  python -m evals.consistency --tickets TW-101 TW-105 TW-109 --k 3 --temperature 0.7
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from evals.run_eval import ROOT, run_agent
from testwright.agent import Config
from testwright.cli import load_tickets

EXPECTED = {"no_test_needed": "no_tests_needed", "human_review": "escalated"}


def success(row: dict) -> bool:
    want = EXPECTED.get(row["label_route"], "tests_ready")
    if row["status"] != want:
        return False
    if want != "tests_ready":
        return True
    return row["suite_pass_rate_clean"] == 1.0 and row["suite_criteria_coverage"] == 1.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickets", nargs="+", required=True)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--temperature", type=float, default=0.7)
    args = ap.parse_args()
    tickets = load_tickets()
    out = ROOT / "runs" / "eval" / ("consistency-" + datetime.now().strftime("%Y%m%d-%H%M"))
    cfg = Config(temperature=args.temperature)
    table = {}
    for tid in args.tickets:
        outcomes = []
        for i in range(args.k):
            row = run_agent(tickets[tid], "clean", out / f"run{i}", cfg)
            outcomes.append(success(row))
            print(f"{tid} run {i}: status={row['status']} pass={row['suite_pass_rate_clean']} ok={outcomes[-1]}", flush=True)
        table[tid] = {"runs": outcomes, "pass@k": any(outcomes), "pass^k": all(outcomes),
                      "single_run_rate": sum(outcomes) / len(outcomes)}
    summary = {"k": args.k, "temperature": args.temperature, "tickets": table,
               "pass@k": sum(v["pass@k"] for v in table.values()) / len(table),
               "pass^k": sum(v["pass^k"] for v in table.values()) / len(table),
               "single_run_rate": sum(v["single_run_rate"] for v in table.values()) / len(table)}
    out.mkdir(parents=True, exist_ok=True)
    (out / "consistency.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
