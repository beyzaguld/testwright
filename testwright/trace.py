"""Trajectory recorder and circuit breakers (Lecture 6: trajectory + efficiency metrics)."""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path


class BudgetExceeded(RuntimeError):
    """Raised when a run passes its token budget. The graph degrades gracefully to a human."""


@dataclass
class Event:
    node: str
    kind: str  # llm | tool | gate | route | outcome
    name: str
    ok: bool = True
    tokens_in: int = 0
    tokens_out: int = 0
    latency_s: float = 0.0
    detail: str = ""


@dataclass
class Trace:
    ticket: str
    token_budget: int = 40_000
    events: list[Event] = field(default_factory=list)
    started: float = field(default_factory=time.time)
    breaker_trips: list[str] = field(default_factory=list)

    def add(self, event: Event) -> None:
        self.events.append(event)

    @property
    def tokens(self) -> int:
        return sum(e.tokens_in + e.tokens_out for e in self.events)

    def check_budget(self) -> None:
        if self.tokens > self.token_budget:
            self.trip(f"token budget {self.token_budget} exceeded ({self.tokens})")
            raise BudgetExceeded(self.breaker_trips[-1])

    def trip(self, reason: str) -> None:
        self.breaker_trips.append(reason)
        self.add(Event("breaker", "gate", "circuit_breaker", ok=False, detail=reason))

    def metrics(self) -> dict:
        tool_calls = [e for e in self.events if e.kind == "tool"]
        signatures = [(e.name, e.detail) for e in tool_calls]
        redundant = len(signatures) - len(set(signatures))
        return {
            "llm_calls": sum(1 for e in self.events if e.kind == "llm"),
            "tool_calls": len(tool_calls),
            "redundant_tool_calls": redundant,
            "tokens": self.tokens,
            "latency_s": round(time.time() - self.started, 1),
            "breaker_trips": len(self.breaker_trips),
            "failed_llm_parses": sum(1 for e in self.events if e.kind == "llm" and not e.ok),
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {"ticket": self.ticket, "metrics": self.metrics(), "breaker_trips": self.breaker_trips,
                "events": [asdict(e) for e in self.events]}
        path.write_text(json.dumps(data, indent=2))

    def waterfall(self) -> str:
        """Compact LangSmith-style trace view for the report and demo."""
        lines = []
        for e in self.events:
            mark = "+" if e.ok else "!"
            tok = f"{e.tokens_in + e.tokens_out:>5} tk" if e.kind == "llm" else "        "
            lines.append(f"[{mark}] {e.node:<11} {e.kind:<7} {e.name:<26} {e.latency_s:>5.1f}s {tok}  {e.detail[:70]}")
        return "\n".join(lines)
