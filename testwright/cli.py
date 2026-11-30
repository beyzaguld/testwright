"""Command line entry point.

  python -m testwright.cli run TW-101                 # run the agent on one ticket (clean build)
  python -m testwright.cli run TW-101 --bugs B1_EXPIRED_DISCOUNT_ACCEPTED
  python -m testwright.cli run TW-101 --tools mcp     # tool calls go through the MCP server
  python -m testwright.cli queue                      # list items awaiting approval
  python -m testwright.cli approve <id> | reject <id>
  python -m testwright.cli review TW-101 "Always assert the total, not only the status"   # QA lesson
  python -m testwright.cli diagnose TW-101            # which component failed, from the saved trace
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from .agent import Config, Runtime, run_ticket
from .hitl import ApprovalQueue
from .llm import make_backend
from .memory import EpisodicMemory, Lesson
from .tools import ToolBox
from .trace import Trace

ROOT = Path(__file__).resolve().parent.parent
TICKETS = ROOT / "data" / "tickets.yaml"
RUNS = ROOT / "runs"


def load_tickets() -> dict[str, dict]:
    return {t["id"]: t for t in yaml.safe_load(TICKETS.read_text())}


def make_runtime(ticket_id: str, tools: str = "local", backend: str | None = None,
                 memory_path: Path | None = None, queue_root: Path | None = None,
                 config: Config | None = None) -> Runtime:
    trace = Trace(ticket_id, token_budget=(config or Config()).token_budget)
    memory = EpisodicMemory(memory_path or RUNS / "memory" / "lessons.jsonl")
    queue = ApprovalQueue(queue_root or RUNS)
    if tools == "mcp":
        from .mcp_client import McpToolBox
        toolbox = McpToolBox(trace=trace, memory=memory, queue=queue)
    else:
        toolbox = ToolBox(trace=trace, memory=memory, queue=queue)
    b = make_backend(backend)
    # One local model serves every tier here; with Ollama/vLLM each tier can point at a different model.
    return Runtime(backends={"S": b, "M": b, "L": b}, trace=trace, tools=toolbox, memory=memory,
                   queue=queue, config=config or Config())


def main() -> None:
    ap = argparse.ArgumentParser(prog="testwright")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("ticket")
    r.add_argument("--bugs", nargs="*", default=[])
    r.add_argument("--tools", choices=["local", "mcp"], default="local")
    r.add_argument("--backend", default=None)
    sub.add_parser("queue")
    for name in ("approve", "reject"):
        p = sub.add_parser(name)
        p.add_argument("item")
        p.add_argument("--note", default="")
    rv = sub.add_parser("review")
    rv.add_argument("ticket")
    rv.add_argument("feedback")
    dg = sub.add_parser("diagnose")
    dg.add_argument("trace", help="a trace file, or a ticket id for runs/traces/<id>.json")
    args = ap.parse_args()

    if args.cmd == "run":
        ticket = load_tickets()[args.ticket]
        rt = make_runtime(args.ticket, tools=args.tools, backend=args.backend)
        before = ticket.get("eval", {}).get("before_fix", [])
        final = run_ticket(ticket, rt, args.bugs, before)
        print("\n".join(final.get("log", [])))
        print("\nOUTCOME:", json.dumps(final.get("outcome"), indent=2))
        print("\nTRACE\n" + rt.trace.waterfall())
        print("\nMETRICS", json.dumps(rt.trace.metrics()))
        if final.get("suite_yaml"):
            out = RUNS / "suites" / f"{args.ticket}.yaml"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(final["suite_yaml"])
            print(f"\nsuite written to {out}")
        rt.trace.save(RUNS / "traces" / f"{args.ticket}.json")
    elif args.cmd == "queue":
        for item in ApprovalQueue(RUNS).list("AWAITING_APPROVAL"):
            print(f"{item['id']}  {item['action']}  ({item['reason']})")
    elif args.cmd in ("approve", "reject"):
        item = ApprovalQueue(RUNS).decide(args.item, args.cmd == "approve", args.note)
        print(item["id"], item["status"])
    elif args.cmd == "review":
        EpisodicMemory(RUNS / "memory" / "lessons.jsonl").add(
            Lesson(text=args.feedback, project="shopapi", ticket=args.ticket, source="review", importance=8))
        print("lesson stored")
    elif args.cmd == "diagnose":
        from .diagnose import report
        path = Path(args.trace)
        print(report(path if path.exists() else RUNS / "traces" / f"{args.trace}.json"))


if __name__ == "__main__":
    main()
