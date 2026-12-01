"""Shared helpers for the component evaluations (router_alone.py, worker_alone.py)."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import yaml

from testwright.agent import Config, Runtime, build_graph
from testwright.hitl import ApprovalQueue
from testwright.llm import Backend
from testwright.memory import EpisodicMemory
from testwright.tools import ToolBox
from testwright.trace import Trace

ROOT = Path(__file__).resolve().parent.parent


def out_dir_for(arg: str | None, name: str) -> Path:
    d = Path(arg) if arg else ROOT / "runs" / "eval" / f"{name}-{datetime.now():%Y%m%d-%H%M}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def runtime_and_nodes(backend: Backend, item_id: str, out_dir: Path, config: Config | None = None):
    """A fresh runtime per item (own trace, empty memory, its own queue) sharing one loaded model."""
    config = config or Config()
    trace = Trace(item_id, token_budget=config.token_budget)
    memory = EpisodicMemory(out_dir / "memory" / "lessons.jsonl")
    queue = ApprovalQueue(out_dir)
    tools = ToolBox(trace=trace, memory=memory, queue=queue)
    rt = Runtime(backends={"S": backend, "M": backend, "L": backend}, trace=trace, tools=tools,
                 memory=memory, queue=queue, config=config)
    nodes: dict = {}
    build_graph(rt, nodes)
    return rt, nodes


def load_yaml(path: Path) -> list:
    return yaml.safe_load(Path(path).read_text())


def public_ticket(t: dict) -> dict:
    return {k: t[k] for k in ("id", "title", "description", "criteria") if k in t}


def write_jsonl(path: Path, row: dict) -> None:
    with path.open("a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
