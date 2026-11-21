"""Memory tiers from Lecture 5 (CoALA): working, semantic, episodic, procedural.

- Working memory: the typed graph state plus a small Scratchpad (current_objective,
  known_facts, pending_todos) that is injected into prompts instead of chat history.
- Semantic memory: the OpenAPI spec and the existing test suite, searched with BM25.
- Episodic memory: short lessons from past runs (Reflexion and QA review), ranked by
  relevance + recency + importance, partitioned by project.
- Procedural memory: prompts/*.md and the linter rules (static, changed by developers).
"""
from __future__ import annotations

import json
import math
import re
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

from pydantic import BaseModel, Field

_TOKEN = re.compile(r"[a-z0-9_]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower().replace("/", " "))


def bm25_rank(query: str, docs: list[str], k: int = 5, k1: float = 1.5, b: float = 0.75) -> list[tuple[int, float]]:
    """Lexical ranking. Returns (doc_index, score) for the top k docs with score > 0."""
    tokenized = [tokenize(d) for d in docs]
    if not tokenized:
        return []
    avgdl = sum(len(t) for t in tokenized) / len(tokenized) or 1.0
    df = Counter(term for t in tokenized for term in set(t))
    n = len(tokenized)
    q = tokenize(query)
    scores = []
    for i, toks in enumerate(tokenized):
        tf = Counter(toks)
        s = 0.0
        for term in q:
            if term not in tf:
                continue
            idf = math.log(1 + (n - df[term] + 0.5) / (df[term] + 0.5))
            s += idf * tf[term] * (k1 + 1) / (tf[term] + k1 * (1 - b + b * len(toks) / avgdl))
        scores.append((i, s))
    scores.sort(key=lambda x: -x[1])
    return [(i, s) for i, s in scores[:k] if s > 0]


class Scratchpad(BaseModel):
    """Typed working memory (Lecture 5): kept separate from any chat log."""
    current_objective: str = ""
    known_facts: list[str] = Field(default_factory=list)
    pending_todos: list[str] = Field(default_factory=list)

    def render(self) -> str:
        facts = "\n".join(f"- {f}" for f in self.known_facts[-8:]) or "- (none)"
        todos = "\n".join(f"- {t}" for t in self.pending_todos) or "- (none)"
        return f"Objective: {self.current_objective}\nKnown facts:\n{facts}\nPending:\n{todos}"


@dataclass
class Lesson:
    text: str
    project: str
    ticket: str
    source: str  # "reflexion" | "review" | "seed"
    importance: int = 5  # 1-10
    created_at: float = field(default_factory=time.time)


class EpisodicMemory:
    """JSONL-backed lesson store. Score = relevance + recency + importance (Lecture 5)."""

    def __init__(self, path: Path, project: str = "shopapi", half_life_days: float = 14.0, capacity: int = 200):
        self.path = Path(path)
        self.project = project
        self.half_life = half_life_days * 86400
        self.capacity = capacity
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _load(self) -> list[Lesson]:
        if not self.path.exists():
            return []
        out = []
        for line in self.path.read_text().splitlines():
            if line.strip():
                out.append(Lesson(**json.loads(line)))
        return [l for l in out if l.project == self.project]

    def add(self, lesson: Lesson) -> None:
        lessons = self._load()
        if any(l.text.strip().lower() == lesson.text.strip().lower() for l in lessons):
            return  # dedupe identical lessons
        lessons.append(lesson)
        # Eviction: keep the most important and most recent lessons within capacity.
        lessons.sort(key=lambda l: (l.importance, l.created_at), reverse=True)
        lessons = lessons[: self.capacity]
        self.path.write_text("\n".join(json.dumps(asdict(l)) for l in lessons) + "\n")

    def recall(self, query: str, k: int = 3, now: float | None = None) -> list[tuple[Lesson, float]]:
        lessons = self._load()
        if not lessons:
            return []
        now = now or time.time()
        rel = dict(bm25_rank(query, [l.text + " " + l.ticket for l in lessons], k=len(lessons)))
        max_rel = max(rel.values(), default=1.0) or 1.0
        scored = []
        for i, l in enumerate(lessons):
            relevance = rel.get(i, 0.0) / max_rel
            recency = 0.5 ** ((now - l.created_at) / self.half_life)
            importance = l.importance / 10
            if relevance == 0:
                continue
            scored.append((l, round(relevance + recency + importance, 3)))
        scored.sort(key=lambda x: -x[1])
        return scored[:k]

    def clear(self) -> None:
        if self.path.exists():
            self.path.unlink()
