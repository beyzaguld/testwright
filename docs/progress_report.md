# Testwright: Progress Report

CS 48012 / 58012 Agentic AI Systems · Group 5 · Abdullah Heval Çelik, Beyzagül Demir, Ayşe Nil Özdemir · 1 December 2026

## 1. Problem

When a backend team ships an API change, a QA engineer turns the ticket's acceptance criteria into executable API regression tests, runs them, and decides for each failure whether the test or the product is wrong. One of us does this at work with a one-shot n8n flow. A button sends the ticket and a prompt to an LLM and stores the file it returns. That flow has four gaps:

- nobody checks the file before a person runs it;
- every kind of change gets the same prompt;
- a failing test is never classified;
- reviewer corrections are lost, so the next file repeats the same mistakes.

**Task definition.**

- **Input:** a change ticket (title, description, acceptance criteria), plus:
  - the OpenAPI spec,
  - the existing test suite,
  - a sandboxed build of the API.
- **Output:**
  - a test file that parses, follows the team rules, covers every criterion and runs in the sandbox,
  - a verdict (`test_bug` or `product_bug`) for every failure,
  - a pull request and bug tickets that wait for human approval.

To make this measurable we built ShopAPI, a FastAPI service with an OpenAPI contract and 11 planted bugs that can be switched on per build. We also wrote 12 labelled change tickets and a small existing test suite.

## 2. Response to the proposal feedback

| Feedback | Change |
|---|---|
| Problem not defined | Section 1: concrete inputs, outputs and a benchmark with planted bugs. |
| "Router" was model selection | The router now classifies the **kind of change** (new feature, bug fix, change to existing behaviour, access control, no test needed, human review). Each route has its own subgraph with different tools, prompts and success checks (Table 1). Model size is only a per-route setting. |
| Planner mechanism unclear | The planner is a bounded ReAct loop with native function calling. It sees tool declarations (`search_spec`, `get_endpoint`, `search_tests`, `recall_lessons`) and a `submit_plan` tool whose JSON schema is the plan format. Deterministic code then checks the plan: every criterion covered, every endpoint in the spec. A rejected plan goes back to the model with the reasons (max 2 rounds). If both rounds fail, a deterministic fallback plan is used. |
| Block 05 unclear | One worker per planned case (LangGraph `Send`, orchestrator–workers). It calls `get_endpoint` to get the schema, a valid example body built from the schema, and invalid bodies from mutation operators. It then writes one test using its category's strategy. Before a test is accepted, it must pass the linter and an alignment check: the last step calls the planned endpoint with the planned status, and the test uses the criterion's literal values. |

**Table 1: routes.**

| Route | Subgraph | Success check |
|---|---|---|
| new_feature | ReAct planner → workers | suite passes and covers every criterion |
| bug_fix | planner writes a `regression` case | **differential:** fails on the old build, passes on the fixed build |
| change_existing | planner retrieves affected tests, workers update them | changed existing assertions need human approval (linter L009) |
| access_control | LLM extracts rules, code builds the role × endpoint matrix | every rule has a test |
| no_test_needed | close with a note | none |
| human_review | escalation queue (also the default fallback) | none |

## 3. What is implemented

**Graph (LangGraph).**

1. Gate, then router, then the route's subgraph.
2. Assemble the suite, then the zero-token linter, then the sandbox run, then the grounded critic.
3. The critic sends the run to one of three places:
   - Tier 1 fix loop (max 3 iterations),
   - Tier 2 Reflexion (max 3 trials),
   - outcome.
4. The state is typed. Worker results are merged with a reducer that supports a reset between trials.
5. Circuit breakers stop the run on iteration limits, trial limits and a token budget.

**Reflection (Lecture 3).** The critic always sees evidence the generator did not have: the runner output and the ticket text.

- **Setup step fails:** a rule marks it `test_bug`, with no LLM call.
- **Unstated assertion fails:** an assertion the criterion does not state fails, so the verdict is `test_bug`.
- **Stated value comes back different:** this is product-bug evidence. It becomes `product_bug` only if the LLM critic agrees, or if one repair attempt leaves the result unchanged.
- **Bug-fix route:** a differential check: the test must fail on the build that still has the bug.
- **Assertion guard:** a fix may never change an expected status the ticket states. This protects against "editing the test until it passes".
- **Tier 2 Reflexion:** when Tier 1 cannot fix a test, a self-reflection call writes one lesson to episodic memory. The suite is reset, the model tier goes up one level, and the planner starts a new trial.

**Tools and MCP (Lecture 4).**

- Every tool has a JSON schema and a blast-radius tier.
- Phantom tools and missing arguments are rejected before execution.
- `mcp_server.py` (MCPServer, the FastMCP successor in mcp 2.x) exposes the three primitives:
  - tools,
  - resources (the spec, existing tests, lessons),
  - prompts.
- `mcp_client.py` runs the same agent with all tool calls over stdio (`--tools mcp`).
- Generated tests are data in a YAML DSL. A deterministic runner interprets them in an in-process sandbox with fresh seed data, so agent output is never executed as code.
- Tier 2 actions wait in an approval queue: opening a pull request, filing a bug, and changing an existing assertion.

**Memory (Lecture 5).**

| Memory | Implementation |
|---|---|
| Working | the typed graph state and a scratchpad (objective, facts, todos) |
| Semantic | BM25 search over the spec and existing tests |
| Episodic | JSONL lessons ranked by relevance + recency (exponential decay) + importance, with deduplication and capacity eviction |
| Procedural | prompts and linter rules in code |

Tool results are truncated before they re-enter the context (observation masking).

**Evaluation (Lecture 6).** See Section 4. The harness also covers the course checklist: a RAG-triad judge, trajectory metrics with circuit breakers, deterministic sandbox assertions, and HITL for high-blast-radius tools.

**LLM.** The model is Qwen2.5-3B-Instruct (4-bit), running locally through mlx-lm, so no data leaves the machine. An OpenAI-compatible backend (Ollama or vLLM) is a drop-in replacement and also sends native tool calls.

## 4. Evaluation

{{RESULTS}}

## 5. What we learned and what is next

{{LEARNED}}

## 6. Contributions

To be filled in by the team for peer grading.
