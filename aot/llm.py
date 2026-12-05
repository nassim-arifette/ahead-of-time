"""One way to call Mistral: every call is a Langfuse generation with tokens and dollars,
and is mirrored as a row in ClickHouse `agent_steps` so cost per run is a SQL query too."""
from __future__ import annotations

import json
import threading
import time
from datetime import datetime, timezone
from typing import Any

from langfuse import get_client
from mistralai.client import Mistral

from . import config, db

# USD per 1M tokens (docs.mistral.ai pricing). Medium is deprecated and not used.
PRICES = {
    "mistral-large-4-0": (0.70, 2.10),
    "mistral-large": (0.70, 2.10),
    "mistral-small-latest": (0.15, 0.60),
    "mistral-small-2603": (0.15, 0.60),
}

_mistral: Mistral | None = None
langfuse = get_client()


def mistral() -> Mistral:
    global _mistral
    if _mistral is None:
        _mistral = Mistral(api_key=config.MISTRAL_API_KEY, timeout_ms=120_000)
    return _mistral


def cost_usd(model: str, inp: int, out: int) -> tuple[float, float]:
    pin, pout = PRICES.get(model, (0.70, 2.10))
    return inp * pin / 1e6, out * pout / 1e6


class RunLog:
    """Collects the steps of one agent run: shown live in the UI, written to ClickHouse."""

    def __init__(self, run_id: str):
        self.run_id = run_id
        self.steps: list[dict] = []
        self.lock = threading.Lock()
        self.cost = 0.0
        self.tokens_in = 0
        self.tokens_out = 0
        self.n = 0

    def add(self, agent: str, kind: str, name: str, input: Any = "", output: Any = "",
            model: str = "", tin: int = 0, tout: int = 0, cost: float = 0.0, latency: float = 0.0) -> dict:
        def s(x):
            return x if isinstance(x, str) else json.dumps(x, default=str, ensure_ascii=False)
        with self.lock:
            self.n += 1
            step = {"run_id": self.run_id, "step": self.n, "ts": datetime.now(timezone.utc),
                    "agent": agent, "kind": kind, "name": name, "input": s(input)[:20000],
                    "output": s(output)[:20000], "model": model, "input_tokens": tin,
                    "output_tokens": tout, "cost_usd": cost, "latency_s": latency}
            self.steps.append(step)
            self.cost += cost
            self.tokens_in += tin
            self.tokens_out += tout
        return step

    def flush(self) -> None:
        if not self.steps:
            return
        import pandas as pd
        try:
            db.client().insert_df("agent_steps", pd.DataFrame(self.steps))
        except Exception as e:  # observability must never break the run
            print("agent_steps insert failed:", e)


def _text(msg) -> str:
    c = msg.content
    if c is None:
        return ""
    if isinstance(c, str):
        return c
    return "".join(getattr(ch, "text", "") or "" for ch in c)


def _thinking(msg) -> str:
    c = msg.content
    if not isinstance(c, list):
        return ""
    out = []
    for ch in c:
        for t in getattr(ch, "thinking", None) or []:
            out.append(getattr(t, "text", "") or "")
    return "".join(out)


def chat(agent: str, model: str, messages: list, log: RunLog, tools: list | None = None,
         tool_choice: str = "auto", response_format: dict | None = None,
         temperature: float = 0.2, max_tokens: int = 4096, reasoning_effort: str | None = None):
    """One Mistral call, traced as a Langfuse generation nested under the current agent span."""
    def plain(m):
        if isinstance(m, dict):
            return m
        return {"role": "assistant", "content": _text(m),
                "tool_calls": [{"name": t.function.name, "arguments": t.function.arguments}
                               for t in (m.tool_calls or [])]}

    with langfuse.start_as_current_observation(
        name=f"{agent}.llm", as_type="generation", model=model,
        input=[plain(m) for m in messages][-12:],
        model_parameters={"temperature": temperature, "max_tokens": max_tokens},
    ) as gen:
        t = time.time()
        kw = dict(model=model, messages=messages, temperature=temperature, max_tokens=max_tokens)
        if tools:
            kw.update(tools=tools, tool_choice=tool_choice)
        if response_format:
            kw["response_format"] = response_format
        if "large-4" in model:
            # Large 4 always reasons (ThinkChunk + TextChunk); 'low' keeps the demo fast.
            # It does not accept 'none'.
            kw["reasoning_effort"] = reasoning_effort or "low"
        resp = mistral().chat.complete(**kw)
        latency = time.time() - t
        msg = resp.choices[0].message
        u = resp.usage
        cin, cout = cost_usd(model, u.prompt_tokens, u.completion_tokens)
        out_view = plain(msg)
        thinking = _thinking(msg)
        if thinking:
            out_view["reasoning"] = thinking[:4000]
        gen.update(output=out_view,
                   usage_details={"input": u.prompt_tokens, "output": u.completion_tokens},
                   cost_details={"input": cin, "output": cout})
    log.add(agent, "llm", model, input=messages[-1] if messages else "", output=out_view, model=model,
            tin=u.prompt_tokens, tout=u.completion_tokens, cost=cin + cout, latency=latency)
    return msg


def parse_args(tc) -> dict:
    a = tc.function.arguments
    if isinstance(a, str):
        try:
            return json.loads(a) if a.strip() else {}
        except json.JSONDecodeError:
            return {}
    return a or {}


def json_reply(msg) -> dict:
    txt = _text(msg).strip()
    if txt.startswith("```"):
        txt = txt.strip("`")
        txt = txt[txt.find("{"):]
    try:
        return json.loads(txt)
    except json.JSONDecodeError:
        start, end = txt.find("{"), txt.rfind("}")
        if start >= 0 and end > start:
            try:
                return json.loads(txt[start:end + 1])
            except json.JSONDecodeError:
                pass
    return {"raw": txt}


text = _text
