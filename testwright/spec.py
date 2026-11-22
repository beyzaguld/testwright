"""OpenAPI helpers: endpoint lookup, path matching, payload building, mutation operators."""
from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from .memory import bm25_rank

SPEC_PATH = Path(__file__).resolve().parent.parent / "demo_api" / "openapi.yaml"


@dataclass
class Endpoint:
    method: str
    path: str
    summary: str
    auth: bool
    body_schema: dict | None
    params: list[dict] = field(default_factory=list)
    responses: dict[str, str] = field(default_factory=dict)

    @property
    def key(self) -> str:
        return f"{self.method} {self.path}"

    def describe(self) -> str:
        lines = [f"{self.key}: {self.summary}", f"  auth required: {self.auth}"]
        if self.params:
            lines.append("  params: " + ", ".join(f"{p['name']} ({p['in']})" for p in self.params))
        if self.body_schema:
            lines.append(f"  body schema: {compact_schema(self.body_schema)}")
        lines.append("  responses: " + "; ".join(f"{c} {d}" for c, d in self.responses.items()))
        return "\n".join(lines)


class Spec:
    def __init__(self, path: Path = SPEC_PATH):
        self.raw = yaml.safe_load(Path(path).read_text())
        self.endpoints: list[Endpoint] = []
        for p, ops in self.raw["paths"].items():
            for method, op in ops.items():
                schema = None
                rb = op.get("requestBody")
                if rb:
                    schema = self.resolve(rb["content"]["application/json"]["schema"])
                self.endpoints.append(Endpoint(
                    method=method.upper(), path=p, summary=op.get("summary", ""),
                    auth=bool(op.get("security")), body_schema=schema,
                    params=op.get("parameters", []),
                    responses={c: r.get("description", "") for c, r in op.get("responses", {}).items()},
                ))

    def resolve(self, schema: dict) -> dict:
        if "$ref" in schema:
            name = schema["$ref"].split("/")[-1]
            return self.resolve(self.raw["components"]["schemas"][name])
        out = copy.deepcopy(schema)
        if "properties" in out:
            out["properties"] = {k: self.resolve(v) for k, v in out["properties"].items()}
        if "items" in out:
            out["items"] = self.resolve(out["items"])
        return out

    def find(self, method: str, path: str) -> Endpoint | None:
        """Match a concrete or templated path (e.g. /orders/${id}/cancel) to a spec endpoint."""
        method = method.upper()
        concrete = re.sub(r"\$\{[^}]+\}", "X", path.split("?")[0])
        for ep in self.endpoints:
            if ep.method != method:
                continue
            pattern = "^" + re.sub(r"\{[^}]+\}", "[^/]+", ep.path) + "$"
            if re.match(pattern, concrete) or ep.path == path:
                return ep
        return None

    def get(self, key: str) -> Endpoint | None:
        method, _, path = key.partition(" ")
        return self.find(method, path)

    def search(self, query: str, k: int = 4) -> list[Endpoint]:
        docs = [f"{e.method} {e.path} {e.summary} {compact_schema(e.body_schema or {})} "
                f"{' '.join(e.responses.values())}" for e in self.endpoints]
        return [self.endpoints[i] for i, _ in bm25_rank(query, docs, k)]


@lru_cache(maxsize=1)
def default_spec() -> Spec:
    return Spec()


def compact_schema(schema: dict) -> str:
    if not schema or "properties" not in schema:
        return "{}"
    req = set(schema.get("required", []))
    parts = []
    for name, s in schema["properties"].items():
        bits = [s.get("type", "any")]
        for key in ("minimum", "maximum", "exclusiveMinimum", "minLength", "enum"):
            if key in s:
                bits.append(f"{key}={s[key]}")
        parts.append(f"{name}{'*' if name in req else ''}:{'/'.join(map(str, bits))}")
    return "{" + ", ".join(parts) + "}  (* = required)"


# Error messages that mean "the test skipped a precondition", not "the product is wrong".
PRECONDITION_ERRORS = {
    "cart is empty": "POST /orders needs an item in the cart first (team fixture: POST /cart/items as the same user)",
    "authentication required": "the endpoint needs a logged-in user; set 'as'",
}


def setup_steps(endpoint_key: str, user: str = "alice") -> list[dict]:
    """Team fixture library (procedural memory in code): steps an endpoint needs before it can succeed."""
    if endpoint_key == "POST /orders":
        return [{"as": user, "method": "POST", "path": "/cart/items", "json": {"product_id": 1, "quantity": 2},
                 "expect": {"status": 201}}]
    if endpoint_key in ("POST /orders/{order_id}/cancel", "GET /orders/{order_id}"):
        return [{"as": user, "method": "POST", "path": "/cart/items", "json": {"product_id": 1, "quantity": 2},
                 "expect": {"status": 201}},
                {"as": user, "method": "POST", "path": "/orders", "expect": {"status": 201}, "save": {"oid": "id"}}]
    return []


# Step library, like Gherkin step definitions: phrases in a criterion -> DSL steps.
STEP_LIBRARY = [
    (r"\b(places?|placed|placing) (an |a |the )?order", lambda u: [
        {"as": u, "method": "POST", "path": "/cart/items", "json": {"product_id": 1, "quantity": 2}, "expect": {"status": 201}},
        {"as": u, "method": "POST", "path": "/orders", "expect": {"status": 201}, "save": {"oid": "id"}}]),
    (r"\b(cancels?|cancelled|cancelling) (it|the order|that order|this order)", lambda u: [
        {"as": u, "method": "POST", "path": "/orders/${oid}/cancel", "expect": {"status": 200}}]),
]


def compose_steps(criterion_text: str, user: str = "alice") -> list[dict]:
    """Steps for the actions a criterion describes, in the order they appear."""
    found = []
    for pattern, make in STEP_LIBRARY:
        m = re.search(pattern, criterion_text, re.I)
        if m:
            found.append((m.start(), make(user)))
    return [s for _, steps in sorted(found, key=lambda x: x[0]) for s in steps]


def build_valid_payload(schema: dict | None) -> dict:
    """Deterministic valid body from schema examples and constraints."""
    if not schema or "properties" not in schema:
        return {}
    out: dict[str, Any] = {}
    for name, s in schema["properties"].items():
        if "example" in s:
            out[name] = s["example"]
        elif s.get("type") == "integer":
            out[name] = s.get("minimum", 1)
        elif s.get("type") == "number":
            out[name] = 1.0
        elif s.get("type") == "string":
            out[name] = s.get("enum", ["text"])[0]
    return out


def mutations(schema: dict | None) -> list[dict]:
    """Negative-test mutation operators: each returns a body that violates the schema in one way."""
    base = build_valid_payload(schema)
    if not base:
        return []
    found = []
    for name in schema.get("required", []):
        body = dict(base)
        body.pop(name, None)
        found.append({"operator": "drop_required", "field": name, "json": body})
    for name, s in schema["properties"].items():
        if s.get("type") in ("integer", "number"):
            found.append({"operator": "wrong_type", "field": name, "json": {**base, name: "abc"}})
            if "minimum" in s:
                found.append({"operator": "below_minimum", "field": name, "json": {**base, name: s["minimum"] - 1}})
            if "maximum" in s:
                found.append({"operator": "above_maximum", "field": name, "json": {**base, name: s["maximum"] + 1}})
            if "exclusiveMinimum" in s:
                found.append({"operator": "at_exclusive_minimum", "field": name,
                              "json": {**base, name: s["exclusiveMinimum"]}})
    return found
