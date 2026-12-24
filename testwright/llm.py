"""Pluggable LLM backends.

- mlx: a local model on Apple Silicon via mlx-lm (default; no API key, data stays local).
- openai: any OpenAI-compatible server, e.g. Ollama or vLLM (TW_LLM_BASE_URL, TW_LLM_MODEL).
- scripted: canned responses for unit tests.

Every call goes through `LLM.json()`, which records tokens and latency in the trace
and returns parsed JSON (or None). Model tier per route is chosen in config.py.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
from typing import Any, Callable

import yaml

from .trace import Event, Trace

DEFAULT_MLX_MODEL = os.environ.get("TW_MLX_MODEL", "mlx-community/Qwen2.5-3B-Instruct-4bit")


def extract_json(text: str) -> Any:
    """Find the first JSON object/array in a model reply (tolerates ```json fences and prose)."""
    fenced = re.search(r"```(?:json|yaml)?\s*(.*?)```", text, re.S)
    candidates = [fenced.group(1)] if fenced else []
    candidates.append(text)
    for cand in candidates:
        for opener, closer in (("{", "}"), ("[", "]")):
            start = cand.find(opener)
            while start != -1:
                depth, in_str, esc = 0, False, False
                for i in range(start, len(cand)):
                    ch = cand[i]
                    if in_str:
                        esc = (ch == "\\") and not esc
                        if ch == '"' and not esc:
                            in_str = False
                        continue
                    if ch == '"':
                        in_str = True
                    elif ch == opener:
                        depth += 1
                    elif ch == closer:
                        depth -= 1
                        if depth == 0:
                            chunk = cand[start:i + 1]
                            for loader in (json.loads, yaml.safe_load):
                                try:
                                    return loader(chunk)
                                except Exception:
                                    pass
                            break
                start = cand.find(opener, start + 1)
    return None


_TOOL_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)


def parse_tool_calls(text: str) -> tuple[str, list[dict]]:
    """Parse Hermes/Qwen-style <tool_call>{"name":..., "arguments":...}</tool_call> blocks."""
    calls = []
    for i, m in enumerate(_TOOL_CALL.finditer(text)):
        data = extract_json(m.group(1))
        if isinstance(data, dict) and "name" in data:
            args = data.get("arguments", {k: v for k, v in data.items() if k != "name"})
            if isinstance(args, str):
                args = extract_json(args) or {}
            calls.append({"id": f"call_{i}", "name": data["name"], "arguments": args if isinstance(args, dict) else {}})
    return _TOOL_CALL.sub("", text).strip(), calls


class Backend:
    name = "base"

    def complete(self, system: str, user: str, max_tokens: int, temperature: float) -> tuple[str, int, int]:
        raise NotImplementedError

    def chat(self, messages: list[dict], tools: list[dict], max_tokens: int,
             temperature: float) -> tuple[str, list[dict], int, int]:
        """Native function calling: messages + tool declarations in, (text, tool_calls, tokens) out."""
        raise NotImplementedError


class MLXBackend(Backend):
    name = "mlx"
    _lock = threading.Lock()
    _cache: dict[str, tuple[Any, Any]] = {}

    def __init__(self, model: str = DEFAULT_MLX_MODEL):
        self.model_id = model

    def _load(self):
        if self.model_id not in self._cache:
            from mlx_lm import load
            self._cache[self.model_id] = load(self.model_id)
        return self._cache[self.model_id]

    def complete(self, system, user, max_tokens, temperature):
        from mlx_lm import generate
        from mlx_lm.sample_utils import make_sampler
        with self._lock:
            model, tok = self._load()
            prompt = tok.apply_chat_template(
                [{"role": "system", "content": system}, {"role": "user", "content": user}],
                add_generation_prompt=True, tokenize=False)
            out = generate(model, tok, prompt=prompt, max_tokens=max_tokens,
                           sampler=make_sampler(temp=temperature), verbose=False)
            return out, len(tok.encode(prompt)), len(tok.encode(out))

    def chat(self, messages, tools, max_tokens, temperature):
        """The model's chat template renders the tool declarations; the model emits <tool_call> blocks."""
        from mlx_lm import generate
        from mlx_lm.sample_utils import make_sampler
        with self._lock:
            model, tok = self._load()
            prompt = tok.apply_chat_template(messages, tools=[{"type": "function", "function": t} for t in tools],
                                             add_generation_prompt=True, tokenize=False)
            out = generate(model, tok, prompt=prompt, max_tokens=max_tokens,
                           sampler=make_sampler(temp=temperature), verbose=False)
            text, calls = parse_tool_calls(out)
            return text, calls, len(tok.encode(prompt)), len(tok.encode(out))


def tools_in_prompt(messages: list[dict], tools: list[dict]) -> list[dict]:
    """Write the tools and tool results as plain text, in the format of Qwen2.5's chat template.

    For servers whose own tool-call parser is unreliable: they only see normal messages, and
    parse_tool_calls() reads the <tool_call> blocks on our side.
    """
    block = ("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
             "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
             + "\n".join(json.dumps({"type": "function", "function": t}) for t in tools)
             + "\n</tools>\n\nFor each function call, return a json object with function name and arguments "
             "within <tool_call></tool_call> XML tags:\n<tool_call>\n"
             '{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call>')
    out: list[dict] = []
    after_tool = False
    for m in messages:
        text = m.get("content") or ""
        if m["role"] == "tool":
            text = f"<tool_response>\n{text}\n</tool_response>"
            if after_tool:
                out[-1]["content"] += "\n" + text
            else:
                out.append({"role": "user", "content": text})
            after_tool = True
            continue
        after_tool = False
        for c in m.get("tool_calls") or []:
            call = json.dumps({"name": c["name"], "arguments": c["arguments"]})
            text += ("\n" if text else "") + f"<tool_call>\n{call}\n</tool_call>"
        out.append({"role": m["role"], "content": text})
    if out and out[0]["role"] == "system":
        out[0]["content"] += block
    else:
        out.insert(0, {"role": "system", "content": block.strip()})
    return out


class OpenAICompatBackend(Backend):
    """Ollama / vLLM / any /v1/chat/completions server."""
    name = "openai"

    def __init__(self, model: str | None = None, base_url: str | None = None):
        self.model_id = model or os.environ.get("TW_LLM_MODEL", "qwen2.5:3b")
        self.base_url = (base_url or os.environ.get("TW_LLM_BASE_URL", "http://localhost:11434/v1")).rstrip("/")

    def complete(self, system, user, max_tokens, temperature):
        import httpx
        r = httpx.post(f"{self.base_url}/chat/completions", timeout=120, json={
            "model": self.model_id, "temperature": temperature, "max_tokens": max_tokens,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
        r.raise_for_status()
        data = r.json()
        usage = data.get("usage", {})
        return data["choices"][0]["message"]["content"], usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)

    def chat(self, messages, tools, max_tokens, temperature):
        import httpx
        if os.environ.get("TW_LLM_PROMPT_TOOLS") == "1":
            r = httpx.post(f"{self.base_url}/chat/completions", timeout=120, json={
                "model": self.model_id, "temperature": temperature, "max_tokens": max_tokens,
                "messages": tools_in_prompt(messages, tools)})
            r.raise_for_status()
            data = r.json()
            usage = data.get("usage", {})
            text, calls = parse_tool_calls(data["choices"][0]["message"]["content"] or "")
            return text, calls, usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)
        wire = []
        for m in messages:  # OpenAI wants arguments as a JSON string
            m = dict(m)
            if m.get("tool_calls"):
                m["tool_calls"] = [{"id": c["id"], "type": "function",
                                    "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])}}
                                   for c in m["tool_calls"]]
            wire.append(m)
        r = httpx.post(f"{self.base_url}/chat/completions", timeout=120, json={
            "model": self.model_id, "temperature": temperature, "max_tokens": max_tokens, "messages": wire,
            "tools": [{"type": "function", "function": t} for t in tools], "tool_choice": "auto"})
        r.raise_for_status()
        data = r.json()
        msg = data["choices"][0]["message"]
        calls = []
        for c in msg.get("tool_calls") or []:
            args = c["function"].get("arguments") or "{}"
            calls.append({"id": c.get("id", "call"), "name": c["function"]["name"],
                          "arguments": json.loads(args) if isinstance(args, str) else args})
        usage = data.get("usage", {})
        text, parsed = parse_tool_calls(msg.get("content") or "")
        return text, calls or parsed, usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)


class ScriptedBackend(Backend):
    """Returns responses from a function of (system, user). Used by unit tests."""
    name = "scripted"

    def __init__(self, fn: Callable[[str, str], str]):
        self.fn = fn
        self.model_id = "scripted"

    def complete(self, system, user, max_tokens, temperature):
        out = self.fn(system, user)
        return out, len(user) // 4, len(out) // 4

    def chat(self, messages, tools, max_tokens, temperature):
        system = next((m["content"] for m in messages if m["role"] == "system"), "")
        rest = "\n".join(str(m.get("content", "")) for m in messages if m["role"] != "system")
        out = self.fn(system, rest)
        text, calls = parse_tool_calls(out)
        return text, calls, len(rest) // 4, len(out) // 4


def make_backend(kind: str | None = None, model: str | None = None) -> Backend:
    kind = kind or os.environ.get("TW_LLM_BACKEND", "mlx")
    if kind == "mlx":
        return MLXBackend(model or DEFAULT_MLX_MODEL)
    if kind == "openai":
        return OpenAICompatBackend(model)
    raise ValueError(f"unknown backend {kind}")


class LLM:
    def __init__(self, backend: Backend, trace: Trace | None = None, temperature: float = 0.0):
        self.backend = backend
        self.trace = trace
        self.temperature = temperature

    def text(self, node: str, name: str, system: str, user: str, max_tokens: int = 600) -> str:
        start = time.time()
        out, tin, tout = self.backend.complete(system, user, max_tokens, self.temperature)
        if self.trace:
            self.trace.add(Event(node, "llm", name, True, tin, tout, round(time.time() - start, 2),
                                 detail=f"{self.backend.name}:{getattr(self.backend, 'model_id', '')}"))
            self.trace.check_budget()
        return out

    def chat(self, node: str, name: str, messages: list[dict], tools: list[dict],
             max_tokens: int = 700) -> tuple[str, list[dict]]:
        start = time.time()
        text, calls, tin, tout = self.backend.chat(messages, tools, max_tokens, self.temperature)
        if self.trace:
            self.trace.add(Event(node, "llm", name, True, tin, tout, round(time.time() - start, 2),
                                 detail=f"{self.backend.name} tool_calls={[c['name'] for c in calls]}"))
            self.trace.check_budget()
        return text, calls

    def json(self, node: str, name: str, system: str, user: str, max_tokens: int = 600) -> Any:
        out = self.text(node, name, system, user, max_tokens)
        parsed = extract_json(out)
        if parsed is None and self.trace:
            self.trace.events[-1].ok = False
            self.trace.events[-1].detail += " | unparseable: " + out[:80].replace("\n", " ")
        return parsed
