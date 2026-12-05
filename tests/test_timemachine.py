"""Offline tests for the time machine: no ClickHouse, Langfuse or Mistral needed.

    uv run --with pytest pytest tests/test_timemachine.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from aot import agents, server, timemachine, tools
from aot.llm import RunLog

client = TestClient(server.app)


# ------------------------------------------------------------------ SQL rewrite
def test_rewrite_is_a_noop_outside_the_time_machine():
    sql = "SELECT sum(units) FROM m5_sales"
    assert timemachine.rewrite(sql) == sql


def test_rewrite_points_sales_and_forecasts_at_the_asof_views():
    out = timemachine.rewrite("SELECT * FROM m5_sales AS s JOIN forecasts f USING (item_id)", as_of="2016-02-03")
    assert "m5_sales_asof(as_of='2016-02-03')" in out
    assert "forecasts_asof(as_of='2016-02-03')" in out


def test_rewrite_refuses_tables_that_summarise_the_future():
    for table in ("m5_sales_wide", "backtest_results", "prescriptions", "orders"):
        with pytest.raises(PermissionError):
            timemachine.rewrite(f"SELECT * FROM {table}", as_of="2016-02-03")


def test_rewrite_refuses_the_holdout_always():
    with pytest.raises(PermissionError):
        timemachine.rewrite("SELECT * FROM m5_holdout")


# ------------------------------------------------------------------ the as-of date reaches the agent thread
def _fake_run(monkeypatch, seen: dict):
    def fake_loop(state):
        seen["as_of"] = timemachine.AS_OF.get()
        state["answer"] = "ok"
        return "awaiting_human" if seen.get("ask") else "done"
    monkeypatch.setattr(agents, "_loop", fake_loop)
    monkeypatch.setattr(agents, "_persist_run", lambda state, status: None)
    from aot import evals
    monkeypatch.setattr(evals, "score_run", lambda state: {})


def test_as_of_is_set_inside_a_background_run_and_not_leaked(monkeypatch):
    seen: dict = {}
    _fake_run(monkeypatch, seen)
    st = agents.start("q", background=True, as_of="2016-02-03")
    for _ in range(200):
        if st["status"] != "running":
            break
        import time
        time.sleep(0.05)
    assert st["status"] == "done"
    assert seen["as_of"] == "2016-02-03"
    assert timemachine.AS_OF.get() is None            # the caller's context is untouched
    assert agents.public_state(st)["as_of"] == "2016-02-03"


def test_as_of_is_reset_after_an_inline_run_and_kept_on_reply(monkeypatch):
    seen: dict = {"ask": True}
    _fake_run(monkeypatch, seen)
    st = agents.start("q", background=False, as_of="2016-02-03")
    assert st["status"] == "awaiting_human" and timemachine.AS_OF.get() is None
    st["pending_tool_call"] = {"id": "c1", "name": "ask_human"}
    seen.clear()
    agents.reply(st["run_id"], "go ahead", background=False)
    assert seen["as_of"] == "2016-02-03" and timemachine.AS_OF.get() is None


def test_a_normal_run_has_no_as_of(monkeypatch):
    seen: dict = {}
    _fake_run(monkeypatch, seen)
    st = agents.start("q", background=False)
    assert seen["as_of"] is None and st["as_of"] is None


def test_start_rejects_a_bad_as_of():
    with pytest.raises(ValueError):
        agents.start("q", background=False, as_of="2016-02-03'; DROP")


# ------------------------------------------------------------------ tool guard
def test_guard_lets_everything_through_outside_the_time_machine():
    assert tools.asof_guard("run_backtest", {}, None) is None
    assert tools.asof_guard("forecast", {"cutoff": "2016-05-22"}, None) is None


def test_guard_refuses_backtests_and_late_cutoffs():
    assert "backtest" in tools.asof_guard("run_backtest", {"forecast_run_id": "fc-x"}, "2016-02-03")
    assert tools.asof_guard("latest_backtest", {}, "2016-02-03")
    assert tools.asof_guard("forecast", {"cutoff": "2016-02-04"}, "2016-02-03")
    assert tools.asof_guard("forecast", {"cutoff": "2016-02-03"}, "2016-02-03") is None
    assert tools.asof_guard("calendar_events", {"start": "2016-02-04", "end": "2016-02-14"}, "2016-02-03") is None


def test_guard_checks_the_cutoff_behind_a_run_id(monkeypatch):
    cutoffs = {"fc-late": "2016-04-24", "fc-early": "2016-02-03", "rx-late": "2016-04-24"}
    monkeypatch.setattr(tools.db, "q", lambda sql, **p: pd.DataFrame({"c": [pd.Timestamp(cutoffs[p["rid"]])]})
                        if p["rid"] in cutoffs else pd.DataFrame({"c": [None]}))
    assert tools.asof_guard("prescribe", {"forecast_run_id": "fc-late"}, "2016-02-03")
    assert tools.asof_guard("prescribe", {"forecast_run_id": "fc-early"}, "2016-02-03") is None
    assert tools.asof_guard("prescribe", {"forecast_run_id": "fc-unknown"}, "2016-02-03") is None  # prescribe reports it
    assert tools.asof_guard("draft_order", {"prescription_run_id": "rx-late"}, "2016-02-03")


def test_call_turns_a_refusal_into_a_tool_error(monkeypatch):
    ran = []
    monkeypatch.setitem(tools.IMPLS, "latest_backtest", lambda: ran.append(1) or {"rows": 0})
    token = timemachine.AS_OF.set("2016-02-03")
    try:
        out = tools.call("latest_backtest", {}, "forecast_agent", RunLog("run-test"))
    finally:
        timemachine.AS_OF.reset(token)
    assert "error" in out and "time machine" in out["error"] and not ran
    assert tools.call("latest_backtest", {}, "forecast_agent", RunLog("run-test")) == {"rows": 0}


# ------------------------------------------------------------------ API
def test_meta_lists_decision_points():
    dps = client.get("/api/meta").json()["decision_points"]
    sb = next(p for p in dps if p["event"] == "SuperBowl")
    assert sb["date"] == "2016-02-07" and sb["as_of"] == "2016-02-03"


def test_replay_starts_a_run_as_of_the_decision_point(monkeypatch):
    started = {}
    monkeypatch.setattr(server.timemachine, "create_views", lambda: started.setdefault("views", True))
    monkeypatch.setattr(server.agents, "weekly_trigger", lambda store, dept, cutoff: f"WEEKLY {store} {dept} {cutoff}")

    def fake_start(question, trigger="question", background=True, as_of=None):
        started.update(question=question, trigger=trigger, as_of=as_of)
        return {"run_id": "run-00000001", "question": question, "status": "running", "plan": None,
                "trigger": trigger, "as_of": as_of, "log": RunLog("run-00000001"), "t0": 0.0}
    monkeypatch.setattr(server.agents, "start", fake_start)
    r = client.post("/api/replay", json={"event": "SuperBowl", "store": "CA_3", "dept": "FOODS_3"})
    assert r.status_code == 200, r.text
    assert started["as_of"] == "2016-02-03" and started["trigger"] == "replay" and started["views"]
    assert "WEEKLY CA_3 FOODS_3 2016-02-03" in started["question"] and "cutoff 2016-02-03" in started["question"]
    assert r.json()["as_of"] == "2016-02-03"


def test_replay_validates_its_input():
    assert client.post("/api/replay", json={"event": "NotAnEvent"}).status_code == 422
    assert client.post("/api/replay", json={"event": "SuperBowl", "store": "CA_9"}).status_code == 422


def test_reveal_summary_compares_ours_with_the_best_baseline():
    scored = {"prescription_run_id": "rx-1", "order_date": "2016-02-03", "protection_days": 10, "policy_costs": [
        {"segment": "all", "policy": "naive_last_period", "total_cost_usd": 1500.0, "fill_rate": 0.9},
        {"segment": "all", "policy": "timestral_newsvendor", "total_cost_usd": 900.0, "fill_rate": 0.97},
        {"segment": "all", "policy": "timestral_median", "total_cost_usd": 800.0, "fill_rate": 0.9},
        {"segment": "all", "policy": "moving_avg_safety_stock", "total_cost_usd": 1200.0, "fill_rate": 0.95},
        {"segment": "cat:FOODS", "policy": "timestral_newsvendor", "total_cost_usd": 900.0, "fill_rate": 0.97},
    ]}
    out = server.reveal_summary(scored)
    h = out["headline"]
    assert h["best_baseline"] == "moving_avg_safety_stock"      # the Timestral median is not a baseline
    assert h["saving_usd"] == 300.0 and abs(h["saving_pct"] - 0.25) < 1e-9
    assert [r["policy"] for r in out["policy_costs"]][0] == "timestral_median" and len(out["policy_costs"]) == 4


def test_reveal_needs_a_finished_live_run_with_a_prescription(monkeypatch):
    assert client.post("/api/runs/run-missing1/reveal").status_code == 404
    log = RunLog("run-00000002")
    state = {"run_id": "run-00000002", "question": "q", "status": "running", "as_of": "2016-02-03",
             "log": log, "t0": 0.0}
    monkeypatch.setitem(agents.RUNS, "run-00000002", state)
    assert client.post("/api/runs/run-00000002/reveal").status_code == 409        # still running
    state["status"] = "done"
    assert client.post("/api/runs/run-00000002/reveal").status_code == 409        # no prescription
    log.add("planner", "tool", "prescribe", output={"prescription_run_id": "rx-0a1b2c3d"})
    seen = {}

    def fake_score(rx):
        seen["rx"] = rx
        return {"prescription_run_id": rx, "order_date": "2016-02-03", "protection_days": 10, "policy_costs": [
            {"segment": "all", "policy": "timestral_newsvendor", "total_cost_usd": 10.0, "fill_rate": 1.0},
            {"segment": "all", "policy": "naive_last_period", "total_cost_usd": 30.0, "fill_rate": 0.8}]}
    monkeypatch.setattr(server, "score_past_decision", fake_score)
    r = client.post("/api/runs/run-00000002/reveal")
    assert r.status_code == 200, r.text
    body = r.json()
    assert seen["rx"] == "rx-0a1b2c3d" and body["as_of"] == "2016-02-03" and body["headline"]["saving_usd"] == 20.0
    monkeypatch.setattr(server, "score_past_decision", lambda rx: 1 / 0)          # cached: not called again
    assert client.post("/api/runs/run-00000002/reveal").json() == body
