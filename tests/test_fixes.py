"""Offline tests for the review fixes: run_sql's LIMIT, cost posted once, latency without the human wait,
and the critic's relative escalation rule.

    uv run --with pytest pytest -q tests/test_fixes.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from aot import agents, evals, tools


# ------------------------------------------------------------------ (3) run_sql LIMIT
def _run_sql_capture(monkeypatch, query: str) -> str:
    seen = {}

    class C:
        def query_df(self, q, settings=None):
            seen["q"] = q
            return pd.DataFrame({"x": [1]})
    monkeypatch.setattr(tools, "ast_check", lambda q: None)
    monkeypatch.setattr(tools.db, "client", lambda: C())
    out = tools.run_sql(query)
    assert "error" not in out, out
    return seen["q"]


def test_limit_is_appended_when_missing(monkeypatch):
    assert _run_sql_capture(monkeypatch, "SELECT 1").endswith("LIMIT 201")


def test_existing_final_limits_are_kept(monkeypatch):
    for q in ["SELECT 1 LIMIT 5", "SELECT 1 LIMIT 5 OFFSET 10", "SELECT 1 LIMIT 10, 5",
              "SELECT x FROM t ORDER BY x LIMIT 3 WITH TIES", "select 1 limit 5 offset 2;"]:
        sent = _run_sql_capture(monkeypatch, q)
        assert sent.upper().count("LIMIT") == 1, sent


def test_limit_by_still_gets_a_final_limit(monkeypatch):
    sent = _run_sql_capture(monkeypatch, "SELECT store_id, item_id FROM m5_sales ORDER BY units DESC LIMIT 1 BY store_id")
    assert sent.endswith("LIMIT 201")


# ------------------------------------------------------------------ (4) active time
def test_clock_pauses_while_waiting_for_the_human():
    st = {"active_s": 0.0, "segment_t0": time.time() - 5}
    evals.pause_clock(st)
    worked = evals.active_seconds(st)
    assert 4.9 < worked < 6 and st["segment_t0"] is None
    st_wait = dict(st)
    time.sleep(0.05)
    assert evals.active_seconds(st_wait) == worked           # paused: no time passes
    evals.resume_clock(st)
    st["segment_t0"] -= 2
    assert 6.9 < evals.active_seconds(st) < 8
    evals.pause_clock(st)
    evals.pause_clock(st)                                     # idempotent
    assert 6.9 < evals.active_seconds(st) < 8


def test_old_states_fall_back_to_wall_clock():
    assert 2.9 < evals.active_seconds({"t0": time.time() - 3}) < 4
    assert evals.active_seconds({}) == 0.0


def _fake(monkeypatch, outcomes: list[str]):
    posted = []

    def fake_loop(state):
        time.sleep(0.02)
        return outcomes.pop(0)
    monkeypatch.setattr(agents, "_loop", fake_loop)
    monkeypatch.setattr(agents, "_persist_run", lambda state, status: None)
    monkeypatch.setattr(evals, "score_run", lambda state: posted.append("score_run") or {"cost_usd": 0.0})
    return posted


def test_latency_excludes_the_human_wait(monkeypatch):
    _fake(monkeypatch, ["awaiting_human", "done"])
    st = agents.start("q", background=False)
    assert st["status"] == "awaiting_human"
    before = agents.public_state(st)["elapsed_s"]
    st["t0"] -= 3600   # the human took an hour to answer: wall clock says 3600 s, active time does not
    st["pending_tool_call"] = {"id": "c1", "name": "ask_human"}
    agents.reply(st["run_id"], "ok", background=False)
    after = agents.public_state(st)["elapsed_s"]
    assert st["status"] == "done" and after < 5 and after >= before


# ------------------------------------------------------------------ (2) cost posted once
def test_cost_is_scored_once_per_outcome(monkeypatch):
    calls = []

    class Root:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def update(self, **kw): pass
        def score_trace(self, name, value): calls.append(name)
    monkeypatch.setattr(agents.langfuse, "start_as_current_observation", lambda **kw: Root())
    for outcome, expect_root in (("done", 0), ("awaiting_human", 0), ("error", 1)):
        calls.clear()
        posted = _fake(monkeypatch, [outcome])
        agents.start("q", background=False)
        assert calls.count("cost_usd") == expect_root, outcome
        assert posted == (["score_run"] if outcome == "done" else []), outcome


# ------------------------------------------------------------------ (1) critic rule
def test_critic_escalates_on_relative_rules_not_on_size():
    p = agents.SUBAGENTS["critic"]["system"]
    assert "$25,000" not in p
    assert "1.3 times" in p and "1.5 times" in p and "last_period_units" in p
