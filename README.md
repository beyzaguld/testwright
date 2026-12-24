# Testwright

An agent that turns a change ticket into a verified API regression test, and tells a broken test apart from a broken product.

CS 48012 / 58012 Agentic AI Systems, Group 5: Abdullah Heval Çelik, Beyzagül Demir, Ayşe Nil Özdemir.

## The problem

When a backend team ships an API change, a QA engineer has to:

1. read the ticket's acceptance criteria,
2. write executable API tests for them in the team's test format,
3. run the tests, and
4. decide, for every failure, whether the test is wrong or the product is wrong.

One of us does this at work today with a one-shot n8n flow: a button sends the ticket and a prompt to an LLM and saves the file it returns. Nobody checks that file before a person runs it. The same prompt is used for every kind of change, and when a test fails the decision of "test bug or product bug?" is still made by hand.

**Testwright's job.** Inputs and outputs for one ticket:

- **Input:** one change ticket (title, description, acceptance criteria), plus:
  - the OpenAPI spec,
  - the existing test suite,
  - a sandboxed build of the API.
- **Output:**
  - a test file that parses, follows the team rules, covers every criterion and runs in the sandbox,
  - a verdict for every failure (`test_bug` or `product_bug`),
  - a pull request and bug tickets that wait for human approval.

## What changed after the proposal feedback

| Feedback | What we changed |
|---|---|
| "Problem definition does not define the problem." | The problem above, with concrete inputs and outputs. A demo API (ShopAPI) with 12 tickets and 11 planted bugs makes it measurable. |
| "It is not actually routing. It is model selection." | The router now classifies the **kind of change** and sends it to a **different subgraph with different tools, prompts and success checks** (table below). Model size is just a per-route setting. |
| "What is the underlying mechanism for the planner?" | A bounded ReAct loop with native function calling. It looks things up with tools (spec search, endpoint schema, existing tests, lessons) and submits the plan through a `submit_plan` tool. Deterministic code then validates the plan: every criterion covered, every endpoint present in the spec. A rejected plan goes back to the model with the reasons. |
| "Better explain the functionalities for block 05." | Workers are spawned per planned case (LangGraph `Send`). Each worker has a category strategy plus deterministic helpers: a valid example body from the schema, mutation operators for negative tests, fixtures for roles. The worker's output must pass the linter and an alignment check before it is accepted. Details below. |

## Routing: one router, six workflows

| Route | When | Subgraph | Success check |
|---|---|---|---|
| `new_feature` | new behaviour | ReAct planner → workers → suite | suite passes on the build and covers every criterion |
| `bug_fix` | bug report with reproduction steps | planner writes a `regression` case | **differential:** the test must fail on the old build and pass on the fixed build |
| `change_existing` | an existing rule changes | planner retrieves affected tests, workers update them | changed assertions on existing tests go to human approval (linter rule L009) |
| `access_control` | who may do what | LLM extracts rules; **code** builds the role × endpoint matrix | every rule has a test |
| `no_test_needed` | docs or refactoring | close with a note | none |
| `human_review` | too vague, low confidence or unmapped | escalation queue | none |

## Architecture

```mermaid
flowchart TD
  T[Ticket] --> G[gate: criteria present]
  G --> R{LLM router}
  R -->|new_feature / bug_fix / change_existing| PL[ReAct planner<br/>tools + submit_plan]
  R -->|access_control| RU[extract rules -> matrix in code]
  R -->|no_test_needed| C[close]
  R -->|human_review| H[escalate]
  PL -->|Send per case| W[workers: happy/negative/auth/boundary/scenario/regression]
  W --> A[assemble]
  RU --> A
  A --> L[linter, zero tokens]
  L -->|blocking issue| F[fix: Tier 1 patch]
  F --> L
  L --> S[sandbox run]
  S --> CR[grounded critic]
  CR -->|test_bug, iter<3| F
  CR -->|still failing| RF[Tier 2 Reflexion: lesson -> memory, reset]
  RF --> PL
  CR -->|pass / product_bug| O[outcome: PR + bug tickets -> approval queue]
```

### Course topics in the code

| Lecture | Where |
|---|---|
| 2 Patterns | `agent.py`: routing (6 routes, default fallback), orchestrator–workers (`Send`), evaluator–optimizer (critic → fix), typed state with reducers, circuit breakers |
| 3 Reflection | `agent.py`:<br>- Tier 1 grounded critic (runner output and evidence rules, plus an LLM)<br>- Tier 2 Reflexion (`reflect` writes a lesson, resets, replans; max 3 trials)<br>- assertion guard: a fix may never weaken an expectation the ticket states |
| 4 Tools / MCP | `tools.py`: JSON-schema tools with blast-radius tiers<br>`mcp_server.py`: MCPServer (FastMCP) with tools, resources and prompts<br>`mcp_client.py`: the agent over stdio (`--tools mcp`)<br>`llm.py`: native function calling<br>`sandbox.py`: tests are data, never executed code |
| 5 Memory | `memory.py`:<br>- typed scratchpad (working)<br>- BM25 over spec and tests (semantic)<br>- lessons scored by relevance + recency + importance (episodic)<br>- prompts and linter rules (procedural)<br>- observation masking in `sandbox.TestResult.summary` |
| 6 Evaluation | `evals/run_eval.py`:<br>- routing accuracy<br>- deterministic sandbox outcome (pass rate, coverage, mutation score)<br>- product-bug handling on buggy builds<br>- trajectory metrics<br>- RAG-triad LLM judge<br>- one-shot baseline<br>`trace.py`: waterfall<br>`hitl.py`: escalation queue |

### Block 05: what a worker does

1. Gets the case from the plan (criterion, category, endpoint, expected status).
2. Calls `get_endpoint` for the schema, a valid example body built from the schema, and invalid bodies from mutation operators (`drop_required`, `wrong_type`, `below_minimum`, `above_maximum`).
3. Writes one test in the DSL, guided by its category:

   | Category | How the worker builds the test |
   |---|---|
   | negative | picks the matching invalid body |
   | auth | picks the caller fixture |
   | scenario | chains calls with `save` and `${var}` |
   | regression | follows the reproduction steps |

4. Its test is checked deterministically before it is accepted:
   - the linter rules,
   - the last step must call the planned endpoint with the planned status,
   - the test must use the criterion's literal values. This catches copied examples.

   A rejected test goes back to the model once with the reasons. After that, a deterministic skeleton is used.

## Current results

Final benchmark run `runs/eval/full5` (Qwen2.5-3B local, 12 tickets, 8 buggy builds). The details and the threats to validity are in `docs/progress_report.md`, Section 4.

| Metric | Testwright | One-shot baseline |
|---|---|---|
| Routing accuracy | 12/12 | — |
| Testable tickets with tests ready, no false bug report | 10/10 | — |
| Mutation score (planted bugs killed) | 11/11 | 1/11 |
| Buggy builds: bug reported · hidden | 8/8 · 0 | — |
| LLM calls per ticket | 5.9 | 1 |

These numbers come from the same tickets we debugged on, so they are optimistic. Evaluation on unseen tickets (EvoMaster Benchmark) is the next step.

## Quick start

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q                         # unit tests, no model needed
.venv/bin/python -m testwright.cli run TW-105         # one ticket (downloads a 3B model on first run)
.venv/bin/python -m testwright.cli run TW-101 --bugs B1_EXPIRED_DISCOUNT_ACCEPTED   # a buggy build
.venv/bin/python -m testwright.cli run TW-102 --tools mcp                           # tools over MCP
.venv/bin/python -m testwright.cli queue              # items awaiting human approval
.venv/bin/python -m evals.run_eval                    # full evaluation (agent + baselines)
.venv/bin/python -m evals.run_eval --baseline-only    # baselines only
.venv/bin/python -m evals.router_alone                 # router alone on 24 held-out tickets
.venv/bin/python -m evals.worker_alone                 # worker alone on 15 hand-written cases
```

### Baselines (`evals/baselines.py`)

| Baseline | What it is |
|---|---|
| `one_shot` | Today's n8n flow, unchanged: one prompt, one file, no checks. |
| `one_shot_fair` | The same single call, but the prompt states the format rules the scorer relies on (`criterion` is the AC id, no unknown keys). |
| `retry` | Compute-matched loop: generate, lint, run in the sandbox, feed the errors back, regenerate. It stops when the suite is clean and passes, or at `--retry-calls` (default 6) / `--retry-tokens` (default 7,400, Testwright's average). It also runs on the buggy builds, to measure how often it edits a test that caught the bug until the bug is hidden. |

Every baseline suite is scored **strictly** (the same schema and linter as the agent's suites) and **leniently** (unknown keys dropped, criterion text mapped to its id, invalid tests dropped one at a time). Raw replies, traces and suites are saved under `runs/eval/<run>/baselines/<variant>/`.

The default LLM is `mlx-community/Qwen2.5-3B-Instruct-4bit`, run locally on Apple Silicon with mlx-lm. To use Ollama or vLLM instead:

```bash
TW_LLM_BACKEND=openai TW_LLM_BASE_URL=http://localhost:11434/v1 TW_LLM_MODEL=qwen2.5:7b \
  .venv/bin/python -m testwright.cli run TW-101
```

A llama.cpp or vLLM server works too. With `TW_LLM_PROMPT_TOOLS=1` the tools are written in the prompt and the tool
calls are parsed on our side. `TW_WORKER=react` switches on the bounded ReAct worker, which runs its draft in the
sandbox before handing it in (at most 5 turns):

```bash
llama-server -m Qwen2.5-14B-Instruct-Q4_K_M.gguf -ngl 99 -c 8192 -np 1 -fa --port 8080
TW_LLM_BACKEND=openai TW_LLM_BASE_URL=http://127.0.0.1:8080/v1 TW_LLM_MODEL=qwen2.5-14b \
TW_LLM_PROMPT_TOOLS=1 TW_WORKER=react python -m evals.run_eval --no-baseline --no-judge --out runs/eval/lab_react_14b
```

### Component evaluations

| Script | What it runs | Data |
|---|---|---|
| `evals/router_alone.py` | gate + router only (one LLM call per ticket); accuracy per route, mistakes, low-confidence fallbacks | `data/heldout_tickets.yaml`: 24 held-out tickets, 4 per route, never used for tuning |
| `evals/worker_alone.py` | one worker per planned case, no planner/critic/repair; first try, after retry, skeleton, passes on clean build, planted bug caught (also for model-written tests only) | `data/worker_cases.yaml`: 15 hand-written cases covering all 6 categories and all 11 planted bugs, each with a reference test that is checked in `tests/test_component_evals.py` |

Do not tune prompts or rules on these files, or they stop being held out.

## Repository map

```
demo_api/       ShopAPI (FastAPI), its OpenAPI contract, 11 switchable planted bugs
data/           12 tickets with labels, and the existing test suite
testwright/     agent.py (graph), llm.py, tools.py, mcp_server.py, mcp_client.py, memory.py,
                linter.py, sandbox.py, spec.py, dsl.py, hitl.py, trace.py, prompts.py, cli.py
evals/          run_eval.py (Lecture 6 checklist), baselines.py (one-shot, fair one-shot, retry loop),
                router_alone.py, worker_alone.py (component evaluations)
tests/          unit tests (scripted LLM)
docs/           progress report
```
