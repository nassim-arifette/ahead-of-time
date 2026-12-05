"""Unit tests for the pure parts of aot.budget. No network, no ClickHouse, no Langfuse.

    uv run python tests/test_budget.py
"""
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aot import budget  # noqa: E402
from aot.llm import PRICES  # noqa: E402

LARGE, SMALL = "mistral-large-4-0", "mistral-small-latest"


def observed(rows):
    return pd.DataFrame(rows, columns=["agent", "model", "cost_usd", "input_tokens", "output_tokens",
                                       "calls", "traces"])


def flat_forecast(per_bucket: dict, horizon: int = 36, spread: float = 0.5):
    """A fake Timestral batch: constant q50 per bucket, q10/q90 at +-spread."""
    rows = []
    for agent, v in per_bucket.items():
        for h in range(1, horizon + 1):
            rows.append({"agent": agent, "horizon": h, "q10": v * (1 - spread), "q50": v, "q90": v * (1 + spread)})
    return pd.DataFrame(rows)


def test_agent_from_name():
    assert budget.agent_from_name("critic.llm") == "critic"
    assert budget.agent_from_name("data_agent.llm") == "data_agent"
    assert budget.agent_from_name("tool.forecast") == "tool.forecast"
    assert budget.agent_from_name(None) == ""


def test_obs_to_row():
    o = SimpleNamespace(id="o1", trace_id="t1", trace_name="inventory-desk", name="planner.llm",
                        type="GENERATION", model=SMALL, start_time=datetime(2026, 12, 5, 10, 0),
                        latency=1.5, usage_details={"input": 100, "output": 20}, total_cost=None,
                        cost_details={"input": 0.001, "output": 0.002, "total": 0.003},
                        parent_observation_id="a1")
    r = dict(zip(budget.OBS_COLUMNS, budget.obs_to_row(o)))
    assert r["agent"] == "planner" and r["input_tokens"] == 100 and r["output_tokens"] == 20
    assert abs(r["cost_usd"] - 0.003) < 1e-12          # "total" key not double counted
    assert r["start_time"].tzinfo is not None
    tool = SimpleNamespace(**{**o.__dict__, "id": "o2", "name": "tool.forecast", "type": "TOOL",
                              "usage_details": None, "cost_details": None, "total_cost": None})
    r2 = dict(zip(budget.OBS_COLUMNS, budget.obs_to_row(tool, {"a1": "forecast_agent"})))
    assert r2["agent"] == "forecast_agent" and r2["cost_usd"] == 0.0


def test_regularize_and_context():
    step = 600
    t0 = 1_800_000_000 - (1_800_000_000 % step)
    df = pd.DataFrame({"agent": ["critic", "critic", "planner"], "ts": [t0, t0 + 3 * step, t0 + 2 * step],
                       "cost_usd": [0.01, 0.02, 0.005], "input_tokens": [1, 2, 3], "output_tokens": [1, 1, 1],
                       "calls": [1, 1, 1]})
    full = budget.regularize(df, t0, t0 + 4 * step)
    assert len(full) == 2 * 5                          # every agent gets every bucket
    grid, ctx = budget.to_context(full)
    assert len(grid) == 5
    assert np.allclose(ctx["critic"], [0.01, 0, 0, 0.02, 0])
    assert np.isnan(ctx["planner"][:2]).all() and np.allclose(ctx["planner"][2:], [0.005, 0, 0])
    assert np.allclose(ctx[budget.TOTAL], [0.01, 0, 0.005, 0.02, 0])


def test_switch_mechanical_agent_on_large():
    obs = observed([["data_agent", LARGE, 6.0, 4_000_000, 1_000_000, 50, 10],
                    ["critic", LARGE, 2.0, 1_000_000, 500_000, 10, 10],
                    ["planner", SMALL, 2.0, 5_000_000, 1_000_000, 20, 10]])
    out = budget.recommend(obs, flat_forecast({budget.TOTAL: 0.05, "data_agent": 0.03}), {},
                           daily_budget_usd=100.0, window_hours=24)
    recs = out["recommendations"]
    assert [r["action"] for r in recs] == ["switch_model_to_small"]
    r = recs[0]
    assert r["agent"] == "data_agent" and r["requires_approval"] is True
    ratio = (4e6 * 0.15 + 1e6 * 0.60) / (4e6 * 0.70 + 1e6 * 2.10)
    proj = 0.03 * 144                                   # 144 ten-minute buckets per day
    assert abs(r["range"]["q50"] - round(proj * (1 - ratio), 4)) < 1e-9
    assert r["range"]["q90"] > r["range"]["q50"]
    assert abs(out["shares"]["data_agent"] - 0.6) < 1e-9


def test_judgment_agent_not_switched_and_small_share_ignored():
    obs = observed([["critic", LARGE, 9.0, 1, 1, 10, 10], ["data_agent", LARGE, 1.0, 1, 1, 10, 10]])
    out = budget.recommend(obs, None, {}, daily_budget_usd=100.0, window_hours=24)
    assert out["recommendations"] == []
    assert out["projection_24h"]["basis"] == "observed_rate"
    assert abs(out["projection_24h"]["q50"] - 10.0) < 1e-9


def test_orchestrator_delegation_turns():
    obs = observed([["orchestrator", LARGE, 8.0, 2_000_000, 400_000, 40, 10],
                    ["data_agent", SMALL, 2.0, 1, 1, 10, 10]])
    out = budget.recommend(obs, None, {}, daily_budget_usd=100.0, window_hours=24)
    (r,) = out["recommendations"]
    assert r["action"] == "route_delegation_turns_to_small" and r["agent"] == "orchestrator"
    ratio = budget.price_ratio(LARGE, SMALL, 2_000_000, 400_000, PRICES)
    assert abs(r["projected_saving_usd_per_day"] - round(8.0 * 0.75 * (1 - ratio), 4)) < 1e-9


def test_cap_when_q90_over_budget():
    obs = observed([["critic", LARGE, 1.0, 1, 1, 5, 5]])
    # 0.03/bucket -> q50 = 4.32/day, q90 = 6.48/day vs budget 5
    out = budget.recommend(obs, flat_forecast({budget.TOTAL: 0.03}), {}, daily_budget_usd=5.0, window_hours=24)
    (r,) = out["recommendations"]
    assert r["action"] == "set_daily_cap" and r["cap_usd"] == 5.0
    assert r["range"]["q50"] == 0.0 and abs(r["range"]["q90"] - 1.48) < 1e-6
    assert out["within_budget"] == {"q50": True, "q90": False}
    out2 = budget.recommend(obs, flat_forecast({budget.TOTAL: 0.01}), {}, daily_budget_usd=5.0, window_hours=24)
    assert out2["recommendations"] == []


def test_forecast_call_stats_and_cache_rule():
    calls = pd.DataFrame({
        "ts": pd.to_datetime(["2026-12-05 10:00", "2026-12-05 10:05", "2026-12-05 10:10", "2026-12-05 10:20"]),
        "input": ['{"cutoff": "2016-05-22", "model_size": "28M"}',
                  '{"model_size": "28M", "cutoff": "2016-05-22"}',      # same args, other key order
                  '{"model_size": "28M", "cutoff": "2016-05-22"}',
                  '{"cutoff": "2016-04-24"}'],
        "output": ['{"run_id": "fc-1", "reused": false}', '{"run_id": "fc-2"}',
                   '{"run_id": "fc-1", "reused": true}', '{"error": "boom"}'],
        "latency_s": [30.0, 28.0, 0.5, 0.1],
    })
    st = budget.forecast_call_stats(calls)
    assert st == {"calls": 4, "reused": 1, "fresh": 2, "errors": 1, "repeats": 2,
                  "repeats_recomputed": 1, "recomputed_seconds": 28.0}
    out = budget.recommend(observed([]), None, st, daily_budget_usd=5.0, window_hours=12)
    (r,) = out["recommendations"]
    assert r["action"] == "cache_forecasts" and r["seconds_saved_per_day"] == 56.0
    assert budget.forecast_call_stats(pd.DataFrame())["calls"] == 0


def test_project_24h_scaling():
    p = budget.project_24h(flat_forecast({budget.TOTAL: 0.01}, horizon=72), budget.TOTAL)
    assert abs(p["q50"] - 1.44) < 1e-9 and p["basis"] == "timestral"
    assert budget.project_24h(None, budget.TOTAL) is None


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print("ok", t.__name__)
    print(f"{len(tests)} tests passed")
