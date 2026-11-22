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

**Setup.**

- 12 labelled tickets: 4 new feature, 1 bug fix, 3 changes to existing behaviour, 2 access control, 1 no test needed, 1 vague ("make checkout faster", must go to a human).
- Every ticket runs on the **clean** build. The 8 testable tickets with a planted bug in scope also run on a **buggy** build, where the agent must report the bug and must not edit the test until it passes.
- **Baseline:** one LLM call with the ticket, spec and DSL reference. This is today's n8n flow.
- **Model:** Qwen2.5-3B-Instruct (4-bit), local, temperature 0. One run takes about one hour on an 8 GB M1.
- `python -m evals.run_eval` writes every suite, trace and metric to `runs/eval/<run>/`.

**Table 2: results (final run `full5`, same numbers as `full4`).**

| Metric | Testwright | One-shot baseline |
|---|---|---|
| Routing accuracy (12 tickets) | 12/12 | no routing |
| Testable tickets finished with tests ready (clean build) | 10/10 | — |
| False bug reports on the clean build | 0 | — |
| Suite pass rate on clean build (avg) | 100% | 50% (only 4/10 suites parsed) |
| Criteria coverage (avg) | 100% | 0% |
| Mutation score (planted bugs killed by the final suites) | 11/11 | 1/11 |
| Buggy builds: bug reported / hidden by editing a test | 8/8 · 0 | never runs the tests |
| Avg LLM calls · tokens · wall time per ticket | 5.9 · 7,404 · 95 s | 1 · 1,820 · — |
| Circuit-breaker trips (all 20 runs) | 4 | — |
| RAG triad, LLM judge 1–5 (context relevance / groundedness / answer relevance) | 2.9 / 2.9 / 2.6 | — |

**How we got there.** We ran the full benchmark six times. After each run we read the traces and fixed the main cause of failure.

| Run | Tests ready (clean) | False bug reports | Mutation score | Buggy: bug reported · hidden | LLM calls / ticket |
|---|---|---|---|---|---|
| dev1 (clean only) | 8 | 2 | 7/11 | — | 8.2 |
| full1 | 8 | 0 | 8/11 | 5/8 · 1 | 8.5 |
| full2 | 7 | 1 | 9/11 | 6/8 · 0 | 9.9 |
| full3 | 10 | 0 | 11/11 | 8/8 · 0 | 6.5 |
| full4 | 10 | 0 | 11/11 | 8/8 · 0 | 5.9 |
| full5 (final code) | 10 | 0 | 11/11 | 8/8 · 0 | 5.9 |

Failures we saw, and what fixed each one:

- **Test without a query parameter.** On TW-109 the model called `GET /products` without `max_price`. The alignment check now requires the query parameters the criterion names, and a deterministic repair adds them.
- **Wrong endpoint.** On TW-104 AC2 ("Cancelling a newly placed order") the planner chose `POST /orders`. The plan validator now trusts the endpoint the criterion names or describes.
- **Vacuous scenario test.** On TW-111 a test placed and cancelled an order but asserted nothing about the list. Scenario criteria now state an outcome on "that order" (`items_not_contain {id: ${oid}}`).
- **Bug hidden by vacuous tests (full1, TW-109).** The suite passed on the buggy build because its tests asserted nothing the criterion states. The stated-outcome check now rejects such tests.
- **Repair loop that does not converge.** When the LLM fixer repeats the same failure, the stuck tests are replaced once by a skeleton built from the fixture and step libraries, and the runner and critic judge the skeleton again.
- **Two rules undoing each other (between full3 and full4).** On the TW-101 buggy build, the alignment rule added the stated message check and the no-detail rule removed it again, until the circuit breaker stopped the run (38 calls). A missing message under an already wrong status is now product-bug evidence, not a test bug. full4 shows no such loop.
- **First TW-101 run:** 60 LLM calls and an escalation. Now: 8 calls, tests ready.

**Threats to validity (honest reading of Table 2).**

- **Same tickets for tuning and testing.** We fixed failures on the same 12 tickets we report on, so the final numbers overestimate how the agent would do on unseen tickets. This is the main reason we plan an external benchmark (Section 5).
- **Deterministic code does much of the work.** Skeleton fallbacks were used 14 times and the fallback plan twice in 20 runs (full4). The 3B model alone does not produce these numbers. The agent's value is in the graph, the evidence rules and the fixture library around the model.
- **Weak judge.** The RAG-triad judge is the same 3B model and gives almost the same score to everything (2–3). We report it but do not trust it yet. It needs calibration against human labels or a stronger judge model.
- **Weak baseline.** The baseline fails mostly because a 3B model cannot write a long, valid YAML file in one shot. With a larger model the gap would be smaller.
- **Error responses.** In full3 one TW-101 test asserted `items_contain` on an error response, so it also failed on the clean build. A rule now requires `detail_contains` for error responses. In full4 every final suite, including the buggy-build suites, passes on the clean build.
- **Consistency (pass@k vs pass^k).** We ran TW-101, TW-104 and TW-111 three times each at temperature 0.7. pass@3 was 3/3 and pass^3 was 2/3; 7 of 9 single runs succeeded. TW-104 and TW-111 succeeded every time, while TW-101 failed twice. In one run the critic accepted an invented message ("Unknown code") as evidence because those words appear unquoted in the criterion, which led to a false bug report. In the other, a test expected 200 where the criterion states no status and the API returns 201, and the repair loop could not fix it. Both rules are now stricter: only quoted messages count as evidence, and an unstated success code may be corrected within the 2xx class. These fixes came after full4. With them, TW-101 and TW-109 succeeded in 3/3 runs each at temperature 0.7, and full5 (temperature 0, final code) reproduced the full4 numbers. Nine runs per ticket is still a small sample, so pass^k on more tickets with larger k remains on our list.

## 5. What we learned and what is next

**What we learned.**

- A local 3B model makes many small mistakes:
  - it copies prompt examples,
  - it forgets setup steps such as filling the cart,
  - it invents error messages and then calls the API buggy,
  - it writes tests that pass without testing anything.
- A bigger prompt did not fix these. Deterministic code around the model did: the linter, alignment and stated-outcome checks, evidence rules in the critic, the fixture and step libraries, loop detection, and the tool cache.
- **"Evidence beats opinion."** The critic decides from the runner output and the ticket text first, and asks the LLM only when that evidence is ambiguous. This removed every false bug report in our benchmark.
- Routing by **kind of change** (the feedback point) pays off. The bug-fix route can apply a differential check, access control can use a code-built matrix, and the no-test and vague tickets end with almost no LLM calls.
- Tracing every LLM call, tool call and gate was what made debugging possible. Every fix above started from a trace.

**Next steps (until the final presentation).**

1. **External evaluation:** port the harness to REST APIs from the EvoMaster Benchmark (EMB) and write new tickets we have not tuned on. Keep SWT-bench's fail-to-pass criterion for the bug-fix route.
2. **Consistency:** run pass@k / pass^k at k = 3–5.
3. **Larger model per route** through Ollama or vLLM (the backend is already OpenAI-compatible). Compare quality, calls and cost, and calibrate the RAG judge against our own labels.
4. **ReAct inside workers** (Lecture 7), so workers can inspect the endpoint or a previous run before writing.
5. **Integration:** export suites to the team's real test language, and connect the approval queue to GitHub pull requests and Jira.

## 6. Contributions

To be filled in by the team for peer grading.
