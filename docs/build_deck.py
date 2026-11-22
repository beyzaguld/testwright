"""Build the progress presentation (PowerPoint) with speaker scripts in the notes.

  .venv/bin/python docs/build_deck.py runs/eval/<run>/results.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

DARK = RGBColor(0x17, 0x22, 0x2B)
LIGHT = RGBColor(0xF5, 0xF7, 0xF6)
CARD = RGBColor(0xFB, 0xFC, 0xFB)
MUTED = RGBColor(0x4A, 0x57, 0x63)
LINE = RGBColor(0xD4, 0xDC, 0xD9)
ACCENT = RGBColor(0xB0, 0x47, 0x22)
ACCENT_SOFT = RGBColor(0xFB, 0xE9, 0xE1)
ACCENT_DARK_BG = RGBColor(0xF0, 0x8A, 0x62)
KIND = {
    "code": (RGBColor(0x2F, 0x6F, 0x8F), RGBColor(0xE3, 0xF0, 0xF6)),
    "llm": (RGBColor(0x6B, 0x46, 0xA3), RGBColor(0xEF, 0xE8, 0xF8)),
    "tool": (RGBColor(0x2E, 0x7D, 0x55), RGBColor(0xE2, 0xF3, 0xEA)),
    "human": (RGBColor(0x9A, 0x5F, 0x0C), RGBColor(0xFB, 0xEF, 0xDC)),
}
SANS, MONO = "Arial", "Courier New"
W, H = Inches(13.333), Inches(7.5)
M = Inches(0.6)


class Deck:
    def __init__(self):
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = W, H
        self.n = 0

    def slide(self, dark: bool = False, notes: str = ""):
        s = self.prs.slides.add_slide(self.prs.slide_layouts[6])
        s.background.fill.solid()
        s.background.fill.fore_color.rgb = DARK if dark else LIGHT
        self.n += 1
        if notes:
            s.notes_slide.notes_text_frame.text = notes
        if self.n > 1:
            self.text(s, f"Testwright · {self.n}", Inches(0.6), H - Inches(0.45), Inches(4), Inches(0.3),
                      10, MUTED if not dark else RGBColor(0xC9, 0xD3, 0xD9))
        return s

    def text(self, s, txt, x, y, w, h, size=16, color=DARK, bold=False, font=SANS, align=PP_ALIGN.LEFT,
             anchor=MSO_ANCHOR.TOP):
        tb = s.shapes.add_textbox(x, y, w, h)
        tf = tb.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = anchor
        tf.margin_left = tf.margin_right = Inches(0.02)
        lines = txt if isinstance(txt, list) else [txt]
        for i, line in enumerate(lines):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.alignment = align
            runs = line if isinstance(line, list) else [(line, bold)]
            for chunk, b in runs:
                r = p.add_run()
                r.text = chunk
                r.font.size = Pt(size)
                r.font.bold = b
                r.font.name = font
                r.font.color.rgb = color
            p.space_after = Pt(size * 0.35)
        return tb

    def header(self, s, eyebrow, title, dark=False):
        self.text(s, eyebrow.upper(), M, Inches(0.45), Inches(12), Inches(0.35), 12,
                  ACCENT_DARK_BG if dark else ACCENT, True, MONO)
        self.text(s, title, M, Inches(0.8), Inches(12.1), Inches(0.9), 30, LIGHT if dark else DARK, True)

    def box(self, s, x, y, w, h, title="", body="", kind=None, fill=CARD, border=LINE, title_size=14,
            body_size=12, title_color=DARK, body_color=MUTED, shape=MSO_SHAPE.ROUNDED_RECTANGLE, center=False):
        if kind:
            border, fill = KIND[kind]
        shp = s.shapes.add_shape(shape, x, y, w, h)
        shp.fill.solid()
        shp.fill.fore_color.rgb = fill
        shp.line.color.rgb = border
        shp.line.width = Pt(1.25)
        if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
            shp.adjustments[0] = 0.08
        tf = shp.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = Inches(0.1)
        tf.margin_top = tf.margin_bottom = Inches(0.05)
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE if center else MSO_ANCHOR.TOP
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER if center else PP_ALIGN.LEFT
        if title:
            r = p.add_run()
            r.text = title
            r.font.size, r.font.bold, r.font.name = Pt(title_size), True, SANS
            r.font.color.rgb = title_color
        for line in ([body] if isinstance(body, str) else body):
            if not line:
                continue
            q = tf.add_paragraph() if (title or p.runs) else p
            q.alignment = p.alignment
            r = q.add_run()
            r.text = line
            r.font.size, r.font.name = Pt(body_size), SANS
            r.font.color.rgb = body_color
        return shp

    def arrow(self, s, x1, y1, x2, y2, color=MUTED, dashed=False):
        c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, x1, y1, x2, y2)
        c.line.color.rgb = color
        c.line.width = Pt(1.5)
        if dashed:
            c.line.dash_style = 4
        ln = c.line._get_or_add_ln()
        tail = ln.makeelement("{http://schemas.openxmlformats.org/drawingml/2006/main}tailEnd", {"type": "triangle"})
        ln.append(tail)
        return c

    def table(self, s, rows, x, y, w, col_w, size=12, row_h=Inches(0.42), header_fill=DARK):
        shape = s.shapes.add_table(len(rows), len(rows[0]), x, y, w, row_h * len(rows))
        tbl = shape.table
        for j, cw in enumerate(col_w):
            tbl.columns[j].width = Emu(int(w * cw))
        for i, row in enumerate(rows):
            for j, val in enumerate(row):
                cell = tbl.cell(i, j)
                cell.text = ""
                p = cell.text_frame.paragraphs[0]
                r = p.add_run()
                r.text = str(val)
                r.font.size = Pt(size)
                r.font.name = SANS
                r.font.bold = i == 0
                r.font.color.rgb = LIGHT if i == 0 else DARK
                cell.fill.solid()
                cell.fill.fore_color.rgb = header_fill if i == 0 else (CARD if i % 2 else RGBColor(0xEE, 0xF2, 0xF0))
                cell.margin_left = cell.margin_right = Inches(0.08)
        return tbl


def fmt(v, pct=False):
    if v is None:
        return "–"
    if pct:
        return f"{v:.0%}"
    return str(v)


def build(results_path: Path | None, out: Path):
    res = json.loads(results_path.read_text()) if results_path and results_path.exists() else None
    S = res["summary"] if res else {}
    d = Deck()

    # 1 ── title
    s = d.slide(dark=True, notes=(
        "BEYZAGÜL · about 0:20\n"
        "Hi, we are group five: Abdullah, Ayşe and Beyzagül. This is our progress presentation for Testwright, "
        "an agent that turns a change ticket into a verified API test, and tells a broken test apart from a broken product. "
        "We will first show how we changed the design after your feedback, then what we built, and then our first evaluation results."))
    d.text(s, "CS 48012 / 58012 · PROGRESS PRESENTATION · DECEMBER 2026", M, Inches(0.6), Inches(12), Inches(0.4),
           13, ACCENT_DARK_BG, True, MONO)
    d.text(s, "Testwright", M, Inches(2.2), Inches(12), Inches(1.4), 66, LIGHT, True)
    d.text(s, "An agent that turns a change ticket into a verified API test,\nand tells a broken test from a broken product",
           M, Inches(3.6), Inches(11), Inches(1.2), 24, RGBColor(0xC9, 0xD3, 0xD9))
    d.text(s, "Group 5 · Abdullah Heval Çelik · Beyzagül Demir · Ayşe Nil Özdemir", M, Inches(6.2), Inches(12),
           Inches(0.4), 16, LIGHT)

    # 2 ── problem
    s = d.slide(notes=(
        "BEYZAGÜL · about 1:00\n"
        "Your first comment was that our problem definition did not define the problem. So here it is concretely. "
        "When a backend team ships an API change, a QA engineer reads the ticket's acceptance criteria, writes API tests, "
        "runs them, and decides for every failure whether the test or the product is wrong. I do this at work with an n8n flow: "
        "one button, one prompt, one file. Nobody checks the file, every change gets the same prompt, a failure is never classified, "
        "and reviewer fixes are lost. Testwright takes the ticket, the OpenAPI spec, the existing tests and a sandboxed build, "
        "and returns a test file that is linted, run and covers every criterion, plus a verdict for each failure, "
        "and a pull request and bug tickets that wait for a human."))
    d.header(s, "Feedback 1 · the problem, concretely", "Ticket in, verified tests and verdicts out")
    y = Inches(2.0)
    d.box(s, M, y, Inches(3.6), Inches(2.6), "Input", ["Change ticket with acceptance criteria", "OpenAPI spec",
          "Existing test suite", "Sandboxed build of the API"], kind="tool", body_size=14)
    d.arrow(s, M + Inches(3.6), y + Inches(1.3), M + Inches(4.3), y + Inches(1.3))
    d.box(s, M + Inches(4.3), y + Inches(0.55), Inches(3.4), Inches(1.5), "Testwright", "route · plan · write · lint · run · critique",
          kind="llm", title_size=20, body_size=13, center=True)
    d.arrow(s, M + Inches(7.7), y + Inches(1.3), M + Inches(8.4), y + Inches(1.3))
    d.box(s, M + Inches(8.4), y, Inches(3.7), Inches(2.6), "Output", ["Test file: parses, follows team rules, covers every criterion, runs",
          "Verdict per failure: test_bug or product_bug", "Pull request + bug tickets, waiting for human approval"],
          kind="human", body_size=14)
    d.text(s, "Today (one-shot n8n flow at work): one button → one prompt → one file.", M, Inches(5.0), Inches(12), Inches(0.4), 15, DARK, True)
    d.text(s, "No check before a person runs it  ·  same prompt for every change  ·  failures never classified  ·  reviewer fixes lost",
           M, Inches(5.45), Inches(12.2), Inches(0.5), 14, MUTED)
    d.text(s, "Benchmark we built to measure it: ShopAPI (FastAPI + OpenAPI), 12 labelled tickets, 11 switchable planted bugs.",
           M, Inches(6.05), Inches(12.2), Inches(0.5), 14, ACCENT, True)

    # 3 ── feedback table
    s = d.slide(notes=(
        "BEYZAGÜL · about 0:50\n"
        "These are your four comments and what we changed. The problem is now defined with inputs, outputs and a benchmark. "
        "The router no longer picks a model; it picks a workflow, which I will show next. The planner is now a ReAct loop with "
        "native function calling, and the workers in block five each have a clear job and are checked before their output is accepted. "
        "Abdullah will explain those two in detail."))
    d.header(s, "What we changed after your feedback", "Four comments, four changes")
    rows = [["Your feedback", "What we changed"],
            ["Problem definition does not define the problem", "Concrete inputs and outputs, plus a measurable benchmark with planted bugs"],
            ["“Router” is model selection, not routing", "The router classifies the kind of change and sends it to one of six subgraphs with different tools, prompts and success checks"],
            ["What is the mechanism of the planner?", "Bounded ReAct loop with native function calling; the plan is submitted through a submit_plan tool and validated by code"],
            ["Explain block 05 better", "One worker per planned case (LangGraph Send), with category strategies, schema helpers and acceptance checks"]]
    d.table(s, rows, M, Inches(1.9), Inches(12.1), [0.36, 0.64], size=15, row_h=Inches(0.85))

    # 4 ── routing
    s = d.slide(notes=(
        "BEYZAGÜL · about 1:00\n"
        "This is the routing. A small LLM classifies the kind of change, with confidence. Each route is a different workflow. "
        "A new feature goes to the planner and workers. A bug report needs a regression test, and its success check is differential: "
        "the test must fail on the old build and pass on the fixed one. A change to existing behaviour retrieves the affected tests "
        "and updates them, and changed assertions need human approval. Access control is extracted by the LLM, but the role and endpoint "
        "matrix is built by code. Documentation changes are closed, and anything vague or low-confidence falls back to a human. "
        "Model size is now just a setting per route. Over to Abdullah."))
    d.header(s, "Feedback 2 · real routing", "One router, six different workflows")
    rows = [["Route", "When", "Subgraph", "Success check"],
            ["new_feature", "new behaviour", "ReAct planner → workers", "passes and covers every criterion"],
            ["bug_fix", "bug report with repro steps", "planner writes a regression case", "fails on old build, passes on fixed build"],
            ["change_existing", "an existing rule changes", "retrieve affected tests → update them", "changed assertions need human approval"],
            ["access_control", "who may do what", "LLM extracts rules → code builds the matrix", "every rule has a test"],
            ["no_test_needed", "docs or refactoring", "close with a note", "none"],
            ["human_review", "vague, low confidence, unmapped", "escalation queue (default fallback)", "none"]]
    d.table(s, rows, M, Inches(1.9), Inches(12.1), [0.17, 0.24, 0.31, 0.28], size=14, row_h=Inches(0.62))
    d.text(s, "Model size is a per-route setting now, not the routing decision.", M, Inches(6.5), Inches(12), Inches(0.4), 14, ACCENT, True)

    # 5 ── architecture
    s = d.slide(notes=(
        "ABDULLAH · about 0:50\n"
        "This is the whole graph in LangGraph. After routing, the planner creates cases, workers write one test each, "
        "and the file goes through a linter that costs zero tokens. Then it runs in the sandbox, and the critic decides. "
        "A test bug goes to a fast patch, at most three times. If that does not help, Reflexion writes a lesson and starts a new trial, "
        "at most three. When everything passes, or only product bugs remain, the outcome goes to the approval queue. "
        "The colours show which steps are code, LLM, tools and humans."))
    d.header(s, "Architecture (LangGraph)", "Route, plan, write, lint, run, critique")
    nodes = [("Gate", "criteria present?", "code"), ("Router", "6 routes", "llm"), ("Planner", "ReAct + tools", "llm"),
             ("Workers", "one per case", "llm"), ("Linter", "zero tokens", "code"), ("Sandbox", "fresh build per test", "tool"),
             ("Critic", "evidence + LLM", "llm"), ("Outcome", "PR + bugs → approval", "human")]
    bw, gap = Inches(1.38), Inches(0.17)
    for i, (t, b, k) in enumerate(nodes):
        x = M + (bw + gap) * i
        d.box(s, x, Inches(2.3), bw, Inches(1.1), t, b, kind=k, title_size=14, body_size=11, center=True)
        if i < len(nodes) - 1:
            d.arrow(s, x + bw, Inches(2.85), x + bw + gap, Inches(2.85))
    d.box(s, M + (bw + gap) * 4, Inches(4.1), bw * 2 + gap, Inches(1.0), "Tier 1 · fix", "test_bug → deterministic repair, then LLM fixer (≤ 3)",
          fill=ACCENT_SOFT, border=ACCENT, title_size=13, body_size=11, center=True)
    d.box(s, M + (bw + gap) * 2, Inches(5.4), bw * 2 + gap, Inches(1.0), "Tier 2 · Reflexion", "lesson → memory, reset, new trial (≤ 3)",
          fill=ACCENT_SOFT, border=ACCENT, title_size=13, body_size=11, center=True)
    d.arrow(s, M + (bw + gap) * 6 + bw / 2, Inches(3.4), M + (bw + gap) * 6 - gap, Inches(4.6), ACCENT, True)
    d.arrow(s, M + (bw + gap) * 4, Inches(4.6), M + (bw + gap) * 4 + bw / 2, Inches(3.4), ACCENT, True)
    d.arrow(s, M + (bw + gap) * 6, Inches(3.4), M + (bw + gap) * 4 + gap, Inches(5.9), ACCENT, True)
    d.arrow(s, M + (bw + gap) * 2 + bw / 2, Inches(5.4), M + (bw + gap) * 2 + bw / 2, Inches(3.4), ACCENT, True)
    legend = [("code", "deterministic code"), ("llm", "LLM"), ("tool", "tool / sandbox"), ("human", "human in the loop")]
    for i, (k, label) in enumerate(legend):
        d.box(s, M + Inches(2.6) * i, Inches(6.6), Inches(0.3), Inches(0.25), kind=k)
        d.text(s, label, M + Inches(2.6) * i + Inches(0.4), Inches(6.55), Inches(2.1), Inches(0.35), 12, MUTED)

    # 6 ── planner
    s = d.slide(notes=(
        "ABDULLAH · about 1:10\n"
        "Your question was what the planner's mechanism is. It is a ReAct loop with native function calling, as in lecture four. "
        "We send the model the tool declarations as JSON schemas: search the spec, get an endpoint, search existing tests, recall lessons, "
        "and submit plan. The model answers with tool calls, our code executes them and returns the observation. Read-only calls in one step "
        "run together. When it is ready, it calls submit plan, whose schema is the plan format, so the plan arrives structured. "
        "Then deterministic code validates it: every criterion has a case and every endpoint exists in the spec. A rejected plan goes back "
        "with the reasons, at most twice; after that a deterministic plan is used. On the right is a real trace from our run."))
    d.header(s, "Feedback 3 · the planner's mechanism", "ReAct with native function calling")
    steps = [("1. Tool declarations", "search_spec · get_endpoint · search_tests · recall_lessons · submit_plan (JSON schemas)", "code"),
             ("2. Model emits tool calls", "<tool_call> name + arguments (Qwen2.5 / OpenAI format)", "llm"),
             ("3. Host executes, returns observation", "validated args, phantom tools rejected, results truncated", "tool"),
             ("4. submit_plan → validator", "every criterion covered? every endpoint in the spec? reject with reasons (≤ 2)", "code")]
    for i, (t, b, k) in enumerate(steps):
        d.box(s, M, Inches(1.9) + Inches(1.15) * i, Inches(6.6), Inches(0.95), t, b, kind=k, title_size=14, body_size=12)
    trace = ["planner  react_step   tool_calls=[search_spec, get_endpoint]",
             "planner  tool         get_endpoint POST /cart/items",
             "planner  react_step   tool_calls=[submit_plan]",
             "planner  gate         plan_validation  ok",
             "planner  gate         plan_ready       3 cases",
             "worker   tool         get_endpoint (cache hit)",
             "worker   llm          write_negative",
             "lint     gate         0 blocking issues",
             "run      tool         3/3 pass on clean build"]
    d.box(s, Inches(7.6), Inches(1.9), Inches(5.1), Inches(4.5), "Real trace (TW-102)", "", fill=DARK, border=DARK,
          title_color=LIGHT, title_size=13)
    d.text(s, trace, Inches(7.75), Inches(2.4), Inches(4.9), Inches(3.9), 11, RGBColor(0xC9, 0xD3, 0xD9), font=MONO)

    # 7 ── workers
    s = d.slide(notes=(
        "ABDULLAH · about 1:00\n"
        "Block five are the workers. The planner's cases are fanned out with LangGraph's Send, one worker per case. "
        "Every worker first calls get endpoint, which returns the schema, a valid body built from the schema, invalid bodies from mutation "
        "operators, and the setup fixture the endpoint needs. Then it writes one test following its category strategy. "
        "Before we accept the test, code checks it: the linter rules, the last step must call the planned endpoint with the planned status, "
        "and it must use the values from the criterion. This last check caught the model copying our prompt example instead of testing the ticket. "
        "A rejected test gets one retry, then a deterministic skeleton."))
    d.header(s, "Feedback 4 · block 05, the workers", "One worker per planned case, checked before it is accepted")
    rows = [["Category", "Strategy"],
            ["happy_path", "valid body from the schema + fixture setup; assert status and stated fields"],
            ["negative", "pick the matching invalid body (drop_required, wrong_type, below/above limit)"],
            ["auth", "choose the caller: anonymous, alice, bob, admin"],
            ["boundary", "value exactly at the limit stated in the criterion"],
            ["scenario", "several calls; save ids and reuse them with ${var}"],
            ["regression", "follow the bug report's reproduction steps; assert the fixed behaviour"]]
    d.table(s, rows, M, Inches(1.9), Inches(7.4), [0.25, 0.75], size=13, row_h=Inches(0.55))
    d.box(s, Inches(8.3), Inches(1.9), Inches(4.4), Inches(3.9), "Acceptance checks (code)", [
        "1. Linter rules (parse, assertions, spec paths, no secrets, variables saved before use)",
        "2. Last step calls the planned endpoint with the planned status",
        "3. Uses the criterion's literal values (catches copied examples)",
        "Rejected → one retry with reasons → deterministic skeleton"], kind="code", body_size=13)

    # 8 ── reflection
    s = d.slide(notes=(
        "ABDULLAH · about 1:10\n"
        "Reflection follows lecture three: the critic never judges without new evidence. A failing setup step is a test bug, without an LLM. "
        "A known precondition error, like 'cart is empty', is also a test bug. An assertion the ticket never states is a test bug. "
        "Only when the ticket states the value and the API returned something else do we suspect a product bug, and we confirm it either with "
        "the LLM critic or with one repair that does not change the result. For bug fixes, the test must fail on the old build. "
        "A fix may never change an expected status the ticket states, so the agent cannot edit a test until it passes. "
        "If fast patches stop making progress, we detect the loop and go to Reflexion. Over to Ayşe."))
    d.header(s, "Reflection (Lecture 3)", "The critic only judges with evidence")
    rows = [["Evidence", "Verdict"],
            ["A setup step failed / cannot save a value", "test_bug (rule, no LLM)"],
            ["API returned a known precondition error (“cart is empty”)", "test_bug (fixture missing)"],
            ["Failing assertion is not stated in the criterion", "test_bug (remove it)"],
            ["Criterion states the value, API returned another", "product_bug, confirmed by LLM or a repair that changes nothing"],
            ["bug_fix: test also passes on the old build", "test_bug (does not reproduce)"]]
    d.table(s, rows, M, Inches(1.9), Inches(7.6), [0.55, 0.45], size=13, row_h=Inches(0.62))
    d.box(s, Inches(8.5), Inches(1.9), Inches(4.2), Inches(1.45), "Assertion guard", "A fix may never change an expected status the ticket states.",
          fill=ACCENT_SOFT, border=ACCENT, body_size=13)
    d.box(s, Inches(8.5), Inches(3.5), Inches(4.2), Inches(1.3), "Loop detection", "Same failures after a fix → stop patching, go to Reflexion.",
          kind="code", body_size=13)
    d.box(s, Inches(8.5), Inches(4.95), Inches(4.2), Inches(1.45), "Tier 2 · Reflexion", "One-line lesson → episodic memory; reset; model tier up; new trial (≤ 3).",
          kind="llm", body_size=13)

    # 9 ── tools, MCP, sandbox, HITL
    s = d.slide(notes=(
        "AYŞE · about 0:55\n"
        "For lecture four: every tool has a JSON schema and a blast-radius tier. Our MCP server, built with MCPServer, which is FastMCP in the "
        "new SDK, exposes tools, resources and prompts, and the agent can run all its tool calls over MCP with one flag. "
        "The tests the agent writes are data, not code, and a deterministic runner executes them against a fresh in-process build, so agent "
        "output never runs on the host. Opening a pull request, filing a bug, or changing an existing assertion leaves the sandbox, so those "
        "wait in an approval queue until a person approves them."))
    d.header(s, "Tools, MCP and safety (Lecture 4)", "Schemas, MCP primitives, sandbox, approval queue")
    cols = [("MCP server (stdio)", ["Tools: search_spec, get_endpoint, search_tests, lint_suite, run_tests, …",
                                    "Resources: spec://openapi, tests://existing/{file}, memory://lessons",
                                    "Prompts: write_tests", "Agent runs over MCP with --tools mcp"], "tool"),
            ("Sandbox", ["Tests are YAML data, never executed code",
                         "Fresh in-process build with seed data per test",
                         "11 planted bugs switchable per build"], "code"),
            ("Blast radius", ["Tier 1 (auto): read-only + sandbox tools",
                              "Tier 2 (approval queue): open_pull_request, create_bug_ticket, changed existing assertions",
                              "Phantom tools and missing arguments rejected before execution"], "human")]
    for i, (t, body, k) in enumerate(cols):
        d.box(s, M + Inches(4.1) * i, Inches(1.95), Inches(3.9), Inches(4.4), t, body, kind=k, title_size=16, body_size=14)

    # 10 ── memory
    s = d.slide(notes=(
        "AYŞE · about 0:45\n"
        "Memory follows the CoALA tiers from lecture five. Working memory is the typed graph state and a small scratchpad. "
        "Semantic memory is the spec and the existing tests, searched with BM25. Episodic memory stores the lessons from Reflexion and from QA "
        "reviews, ranked by relevance plus recency with exponential decay plus importance. Procedural memory is our prompts and the linter rules. "
        "Tool results are truncated before they go back into the context."))
    d.header(s, "Memory (Lecture 5)", "Four tiers, each with a job")
    tiers = [("Working", "Typed graph state + scratchpad (objective, facts, todos). No chat history in prompts.", "code"),
             ("Semantic", "OpenAPI spec and existing tests, BM25 search (search_spec, search_tests).", "tool"),
             ("Episodic", "Lessons from Reflexion and QA review; score = relevance + recency (decay) + importance; dedupe, capacity eviction.", "llm"),
             ("Procedural", "Prompts, fixture library, linter rules: versioned with the code.", "human")]
    for i, (t, b, k) in enumerate(tiers):
        d.box(s, M + Inches(3.05) * i, Inches(2.0), Inches(2.85), Inches(3.4), t, b, kind=k, title_size=18, body_size=14)
    d.text(s, "Observation masking: raw tool and sandbox payloads are truncated to their conclusions before re-entering the context.",
           M, Inches(5.8), Inches(12), Inches(0.6), 14, ACCENT, True)

    # 11 ── evaluation setup
    s = d.slide(notes=(
        "AYŞE · about 0:50\n"
        "Evaluation follows the lecture six checklist. Each ticket runs on a clean build and, where it has a planted bug, on a buggy build too. "
        "We measure routing accuracy; the final outcome in the deterministic sandbox, so pass rate, criteria coverage and mutation score, "
        "which means whether the suite fails on the planted bug; whether bugs are reported or hidden; trajectory metrics; and the retrieval with "
        "an LLM judge on the RAG triad. We compare against today's one-shot flow. You told us to prefer existing benchmarks: our bug-fix check is "
        "the same fail-to-pass criterion SWT-bench uses, mutation score is a standard test-adequacy metric, and the next step is the EvoMaster "
        "benchmark of real REST APIs."))
    d.header(s, "Evaluation (Lecture 6)", "What we measure, and against what")
    rows = [["Checklist item", "Our metric"],
            ["Deterministic sandbox", "pass rate on the clean build · criteria coverage · mutation score (planted bugs caught)"],
            ["Outcome on buggy builds", "bug reported vs. bug hidden by editing the test"],
            ["Trajectory metrics", "LLM calls · tool calls · redundant calls · tokens · latency · loops · breaker trips"],
            ["LLM judge", "RAG triad on the planner's retrieval: context relevance, groundedness, answer relevance"],
            ["Human in the loop", "PRs, bug tickets and changed assertions wait in the approval queue"],
            ["Baseline", "today's one-shot flow: one prompt → one file, no checks"]]
    d.table(s, rows, M, Inches(1.85), Inches(12.1), [0.27, 0.73], size=14, row_h=Inches(0.56))
    d.text(s, "Toward public benchmarks: bug_fix uses SWT-bench's fail-to-pass criterion; next: EvoMaster Benchmark (EMB) REST APIs.",
           M, Inches(6.0), Inches(12.2), Inches(0.6), 14, ACCENT, True)

    # 12 ── results
    c, b, bl = S.get("clean", {}), S.get("buggy", {}), S.get("baseline_one_shot", {})
    tr, rag = S.get("trajectory", {}), S.get("rag_triad", {})
    s = d.slide(notes=(
        "AYŞE · about 1:00\n" + results_script(S)))
    d.header(s, "First results · Qwen2.5-3B, local, 12 tickets", "Testwright vs. today's one-shot flow")
    testable = (c.get("tests_ready", 0) + c.get("false_bug_reports", 0) + c.get("escalated", 0)) or "–"
    rows = [["Metric", "Testwright", "One-shot baseline"],
            ["Routing accuracy (12 tickets)", fmt(S.get("routing_accuracy"), True) if S else "–", "no routing"],
            ["Suite passes on clean build (avg)", fmt(c.get("avg_pass_rate_clean"), True) if c.get("avg_pass_rate_clean") is not None else "–",
             fmt(bl.get("avg_pass_rate_clean"), True) if bl.get("avg_pass_rate_clean") is not None else "–"],
            ["Criteria coverage (avg)", fmt(c.get("avg_criteria_coverage"), True) if c.get("avg_criteria_coverage") is not None else "–",
             fmt(bl.get("avg_criteria_coverage"), True) if bl.get("avg_criteria_coverage") is not None else "–"],
            ["Mutation score (planted bugs caught)", c.get("mutation_score", "–"), bl.get("mutation_score", "–")],
            ["Tickets finished without a human (testable)", f"{c.get('tests_ready', '–')}/{testable}", f"{bl.get('lint_clean', '–')}/{bl.get('of', '–')} lint-clean"],
            ["Buggy builds: bug reported / hidden", f"{b.get('bug_reported', '–')}/{b.get('runs', '–')} · {b.get('bug_hidden_by_test_edit', '–')} hidden", "never runs the tests"],
            ["Avg LLM calls · tokens per ticket", f"{tr.get('llm_calls', '–')} · {round(tr['tokens']) if tr.get('tokens') else '–'}", f"1 · {round(bl['avg_tokens']) if bl.get('avg_tokens') else '–'}"]]
    if rag:
        rows.append(["RAG triad (1–5): relevance / grounded / answer",
                     " / ".join(f"{rag.get(k, 0):.1f}" for k in ("context_relevance", "groundedness", "answer_relevance")), "–"])
    d.table(s, rows, M, Inches(1.85), Inches(12.1), [0.46, 0.3, 0.24], size=14, row_h=Inches(0.5))

    # 13 ── learned + next
    s = d.slide(notes=(
        "AYŞE · about 0:50\n"
        "What we learned: a three-billion-parameter local model makes many small mistakes. It copies examples, forgets setup steps and invents "
        "error messages. What made the system reliable was not a bigger prompt but deterministic code around the model: the linter, the fixture "
        "library, the evidence rules, the alignment check and loop detection. Next we will add ReAct reasoning from this week's lecture to the "
        "workers, run a larger model through Ollama, port the evaluation to the EvoMaster benchmark, export to our real test language, and connect "
        "the approval queue to Jira and GitHub. Thank you. We are happy to answer your questions on December eighth."))
    d.header(s, "What we learned · next steps", "Code around the model made it reliable")
    d.box(s, M, Inches(1.9), Inches(5.9), Inches(4.4), "Learned", [
        "A local 3B model copies examples, forgets setup steps and invents error messages.",
        "Fixes that worked were deterministic: linter, fixture library, evidence rules, alignment check, loop detection, tool cache.",
        "In our first TW-101 run: 60 LLM calls and an escalation. After the fixes: 8 calls, tests ready. Benchmark: 11/11 planted bugs caught, 0 false bug reports (tuned on the same tickets)."], kind="code", body_size=15, title_size=17)
    d.box(s, Inches(6.8), Inches(1.9), Inches(5.9), Inches(4.4), "Next", [
        "ReAct reasoning inside workers (Lecture 7)",
        "Larger model per route via Ollama / vLLM; compare cost and quality",
        "Evaluate on the EvoMaster Benchmark (real REST APIs); pass^k for consistency",
        "Export to our team's real test language; Jira and GitHub adapters behind the approval queue"],
        kind="llm", body_size=15, title_size=17)

    out.parent.mkdir(parents=True, exist_ok=True)
    d.prs.save(out)
    return out


def results_script(S: dict) -> str:
    if not S:
        return "Results will be filled in after the evaluation run."
    c, b, bl, tr = S.get("clean", {}), S.get("buggy", {}), S.get("baseline_one_shot", {}), S.get("trajectory", {})
    parts = [f"These are our first results with a three-billion-parameter model running locally. "
             f"Routing was correct for {S.get('routing_accuracy', 0):.0%} of the tickets."]
    if c.get("avg_pass_rate_clean") is not None:
        parts.append(f"On the clean build, the final suites passed {c['avg_pass_rate_clean']:.0%} of their tests on average and covered "
                     f"{c['avg_criteria_coverage']:.0%} of the criteria. They caught {c['mutation_score']} of the planted bugs.")
    if bl:
        parts.append(f"The one-shot baseline, today's flow, produced suites with {bl.get('avg_pass_rate_clean') or 0:.0%} average pass rate "
                     f"and caught {bl.get('mutation_score')} planted bugs, because nobody runs or fixes its tests.")
    if b.get("runs"):
        parts.append(f"On buggy builds the agent reported the bug in {b['bug_reported']} of {b['runs']} runs, and hid it by editing a test "
                     f"in {b['bug_hidden_by_test_edit']}.")
    parts.append(f"The price is about {tr.get('llm_calls')} LLM calls per ticket instead of one. "
                 "One honest note: we debugged on these same twelve tickets, so the numbers are optimistic. "
                 "Our next step is new tickets on an external benchmark.")
    return " ".join(parts)


if __name__ == "__main__":
    rp = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    out = Path(__file__).resolve().parent / "Testwright_Progress_Presentation.pptx"
    print(build(rp, out))
