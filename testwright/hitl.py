"""Human-in-the-loop approval queue (Lecture 4 blast radius, Lecture 6 escalation).

Tier 1 tools run immediately. Tier 2 tools (they leave the sandbox: open a PR, file a
bug, change an existing assertion) are suspended here as AWAITING_APPROVAL with the
full payload, and only run after a person approves them.
"""
from __future__ import annotations

import json
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "runs"


class ApprovalQueue:
    def __init__(self, root: Path = ROOT):
        self.dir = Path(root) / "approval_queue"
        self.outbox = Path(root) / "outbox"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.outbox.mkdir(parents=True, exist_ok=True)

    def submit(self, action: str, ticket: str, payload: dict, reason: str) -> str:
        item_id = f"{ticket}-{action}-{uuid.uuid4().hex[:6]}"
        item = {"id": item_id, "action": action, "ticket": ticket, "status": "AWAITING_APPROVAL",
                "reason": reason, "payload": payload, "created_at": time.time()}
        (self.dir / f"{item_id}.json").write_text(json.dumps(item, indent=2))
        return item_id

    def list(self, status: str | None = None) -> list[dict]:
        items = [json.loads(p.read_text()) for p in sorted(self.dir.glob("*.json"))]
        return [i for i in items if status is None or i["status"] == status]

    def decide(self, item_id: str, approve: bool, note: str = "") -> dict:
        path = self.dir / f"{item_id}.json"
        item = json.loads(path.read_text())
        item["status"] = "APPROVED" if approve else "REJECTED"
        item["note"] = note
        if approve:
            # The demo has no real Jira/GitHub credentials: approved actions land in runs/outbox/,
            # which is where a real adapter would call the external API.
            (self.outbox / f"{item_id}.json").write_text(json.dumps(item, indent=2))
        path.write_text(json.dumps(item, indent=2))
        return item
