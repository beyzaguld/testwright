"""Router alone: route accuracy on held-out tickets that were never used for tuning.

Only the gate and the router node run (one LLM call per ticket). Nothing downstream is executed.

  python -m evals.router_alone                                   # data/heldout_tickets.yaml
  python -m evals.router_alone --tickets-file data/tickets.yaml  # the 12 benchmark tickets, for comparison
  python -m evals.router_alone --out runs/eval/router_alone

Writes rows.jsonl, results.json and a trace per ticket to the output folder.
"""
from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

from evals.component_common import ROOT, load_yaml, out_dir_for, public_ticket, runtime_and_nodes, write_jsonl
from testwright.agent import ROUTES
from testwright.llm import make_backend


def route_ticket(nodes: dict, ticket: dict) -> dict:
    state = {"ticket": public_ticket(ticket)}
    state.update(nodes["gate"](state))
    if state.get("route") != "human_review":  # the gate already escalates tickets without criteria
        state.update(nodes["router"](state))
    return state


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    per_route = {}
    for r in ROUTES:
        sub = [x for x in rows if x["label"] == r]
        if sub:
            per_route[r] = f"{sum(x['correct'] for x in sub)}/{len(sub)}"
    confusion = Counter(f"{x['label']} -> {x['predicted']}" for x in rows if not x["correct"])
    tricky = [x for x in rows if x.get("note")]
    return {
        "tickets": n,
        "accuracy": f"{sum(x['correct'] for x in rows)}/{n}" + (f" ({sum(x['correct'] for x in rows) / n:.0%})" if n else ""),
        "per_route": per_route,
        "tricky_tickets": f"{sum(x['correct'] for x in tricky)}/{len(tricky)}" if tricky else None,
        "low_confidence_fallbacks": sum("default fallback" in x["reason"] for x in rows),
        "mistakes": dict(confusion),
        "avg_llm_calls": round(statistics.mean(x["llm_calls"] for x in rows), 2) if rows else None,
        "avg_tokens": round(statistics.mean(x["tokens"] for x in rows)) if rows else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickets-file", default=str(ROOT / "data" / "heldout_tickets.yaml"))
    ap.add_argument("--tickets", nargs="*", help="only these ticket ids")
    ap.add_argument("--backend", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    tickets = load_yaml(Path(args.tickets_file))
    if args.tickets:
        tickets = [t for t in tickets if t["id"] in args.tickets]
    out = out_dir_for(args.out, "router_alone")
    (out / "traces").mkdir(exist_ok=True)
    backend = make_backend(args.backend)

    rows = []
    for t in tickets:
        rt, nodes = runtime_and_nodes(backend, t["id"], out)
        state = route_ticket(nodes, t)
        m = rt.trace.metrics()
        label = t["eval"]["route"]
        row = {"ticket": t["id"], "label": label, "predicted": state["route"], "correct": state["route"] == label,
               "confidence": state.get("route_confidence"), "reason": state.get("route_reason", ""),
               "note": t["eval"].get("note"), "llm_calls": m["llm_calls"], "tokens": m["tokens"]}
        rows.append(row)
        write_jsonl(out / "rows.jsonl", row)
        rt.trace.save(out / "traces" / f"{t['id']}.json")
        print(f"{t['id']}: {label:15s} -> {state['route']:15s} {'ok' if row['correct'] else 'WRONG'} "
              f"conf={row['confidence']} {row['reason'][:70]}", flush=True)

    summary = summarize(rows)
    (out / "results.json").write_text(json.dumps({"tickets_file": args.tickets_file, "summary": summary,
                                                  "rows": rows}, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2))
    print(f"results in {out}")


if __name__ == "__main__":
    main()
