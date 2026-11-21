"""Testwright MCP server (Lecture 4).

Exposes the three MCP primitives over stdio:
  resources  - read-only context: the OpenAPI spec, existing test files, stored lessons
  tools      - model-triggered actions (tier 1 run directly, tier 2 go to the approval queue)
  prompts    - reusable workflow templates (the test-writing instructions)

Run:  python -m testwright.mcp_server
"""
from __future__ import annotations

from mcp.server.mcpserver import MCPServer

from . import tools as T
from .dsl import DSL_REFERENCE
from .spec import SPEC_PATH

server = MCPServer("testwright")


@server.resource("spec://openapi")
def openapi_spec() -> str:
    """The ShopAPI OpenAPI contract."""
    return SPEC_PATH.read_text()


@server.resource("tests://existing/{file}")
def existing_test(file: str) -> str:
    """One file of the existing test suite."""
    return T.get_test_file(file)


@server.resource("memory://lessons")
def lessons() -> str:
    """Lessons stored in episodic memory."""
    return T.recall_lessons("test api order cart product login discount")


@server.prompt()
def write_tests(ticket: str, criteria: str) -> str:
    """Instructions for writing DSL tests for a ticket."""
    return f"Write API tests for ticket {ticket}.\nCriteria:\n{criteria}\n\nDSL:\n{DSL_REFERENCE}"


@server.tool()
def search_spec(query: str) -> str:
    """Search the OpenAPI spec for endpoints related to a query."""
    return T.search_spec(query)


@server.tool()
def get_endpoint(method: str, path: str) -> str:
    """Get one endpoint's schema, valid example body and invalid bodies."""
    return T.get_endpoint(method, path)


@server.tool()
def search_tests(query: str) -> str:
    """Search the existing test suite for tests related to a query."""
    return T.search_tests(query)


@server.tool()
def get_test_file(file: str) -> str:
    """Read one existing test file."""
    return T.get_test_file(file)


@server.tool()
def recall_lessons(query: str) -> str:
    """Recall lessons from past runs relevant to a query."""
    return T.recall_lessons(query)


@server.tool()
def lint_suite(suite_yaml: str, criteria: list[str]) -> str:
    """Lint a test suite (YAML) against the DSL rules and the spec."""
    return T.lint_suite(suite_yaml, criteria)


@server.tool()
def run_tests(suite_yaml: str, bugs: list[str] | None = None) -> str:
    """Run a test suite in the sandbox and return per-test results."""
    return T.run_tests(suite_yaml, bugs)


@server.tool()
def open_pull_request(ticket: str, suite_yaml: str, summary: str) -> str:
    """Open a pull request with the test file. Tier 2: suspended until a human approves."""
    return T.open_pull_request(ticket, suite_yaml, summary)


@server.tool()
def create_bug_ticket(ticket: str, title: str, evidence: str) -> str:
    """File a bug for the developers. Tier 2: suspended until a human approves."""
    return T.create_bug_ticket(ticket, title, evidence)


if __name__ == "__main__":
    server.run("stdio")
