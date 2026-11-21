"""The test DSL Testwright writes.

Tests are data (YAML/JSON), not code. A deterministic runner interprets them,
so nothing the LLM writes is ever executed on the host (Lecture 4 golden rule).
"""
from __future__ import annotations

from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

Category = Literal["happy_path", "negative", "auth", "boundary", "scenario", "regression"]
Fixture = Literal["anonymous", "alice", "bob", "admin"]
METHODS = ("GET", "POST", "PUT", "PATCH", "DELETE")


class Expect(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: int
    json_: dict[str, Any] | None = Field(default=None, alias="json")
    detail_contains: str | None = None
    items_contain: dict[str, Any] | None = None
    items_not_contain: dict[str, Any] | None = None


class Step(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)
    as_: Fixture = Field(default="anonymous", alias="as")
    method: str
    path: str
    json_: dict[str, Any] | None = Field(default=None, alias="json")
    query: dict[str, Any] | None = None
    headers: dict[str, str] | None = None
    expect: Expect | None = None
    save: dict[str, str] | None = None


class TestCase(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    criterion: str
    category: Category
    steps: list[Step] = Field(min_length=1)


class Suite(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ticket: str
    tests: list[TestCase]


def to_yaml(suite: Suite | dict) -> str:
    data = suite.model_dump(by_alias=True, exclude_none=True) if isinstance(suite, Suite) else suite
    return yaml.safe_dump(data, sort_keys=False, allow_unicode=True)


def load_suite(text_or_data: str | dict) -> Suite:
    data = yaml.safe_load(text_or_data) if isinstance(text_or_data, str) else text_or_data
    return Suite.model_validate(data)


DSL_REFERENCE = """\
A test is JSON with keys: name, criterion, category, steps.
category is one of: happy_path, negative, auth, boundary, scenario, regression.
Each step has:
  as: anonymous | alice | bob | admin   (the runner logs in for you; never write tokens)
  method: GET | POST | PATCH | DELETE
  path: e.g. /orders/${order_id}/cancel  (use ${var} for values saved earlier)
  json: request body object (optional)
  query: query parameters object (optional)
  expect: {status: int, json: {subset of response fields}, detail_contains: text,
           items_contain: {fields of one element in response "items"},
           items_not_contain: {fields no element in "items" may have}}
  save: {var_name: response_field}   (to reuse a value in later steps)
Users: alice and bob are customers, admin is an admin. Every test runs on fresh seed data.
"""
