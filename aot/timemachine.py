"""Time machine: run the whole desk "as of" any past day, with the future locked away by ClickHouse.

Agents never read m5_sales directly when an as-of date is set. Their SQL is rewritten to the
parameterized view m5_sales_asof(as_of=...), which only returns rows up to that day, and the sealed
holdout table is never reachable. So when we replay the week before the 2016 Super Bowl, the agent
cannot see the Super Bowl sales even if it tries.

    uv run python -m aot.timemachine views
    uv run python -m aot.timemachine replay --event SuperBowl --year 2016 --store CA_3 --dept FOODS_3
    uv run python -m aot.timemachine replay-all --store CA_3 --dept FOODS_3
"""
from __future__ import annotations

import argparse
import contextvars
import json
import re
from datetime import date, timedelta

import pandas as pd

from . import db

AS_OF: contextvars.ContextVar[str | None] = contextvars.ContextVar("AS_OF", default=None)

VIEWS = [
    # Sales up to and including the as-of day. Calendar and shelf prices stay fully visible:
    # retailers plan both in advance (they are "known future" covariates, declared as such).
    "CREATE OR REPLACE VIEW m5_sales_asof AS SELECT * FROM m5_sales WHERE date <= {as_of:Date}",
    # Forecasts that existed on the as-of day (made from data up to then).
    "CREATE OR REPLACE VIEW forecasts_asof AS SELECT * FROM forecasts WHERE cutoff <= {as_of:Date}",
]

# Decision points: the day a buyer places the order that must cover a known event.
# Order on as_of, delivery after the 3-day lead time, so the event sits inside the 10-day window.
DECISION_POINTS = [
    {"event": "NBAFinalsStart", "date": "2015-06-04"},
    {"event": "IndependenceDay", "date": "2015-07-04"},
    {"event": "LaborDay", "date": "2015-09-07"},
    {"event": "Halloween", "date": "2015-10-31"},
    {"event": "Thanksgiving", "date": "2015-11-26"},
    {"event": "Christmas", "date": "2015-12-25"},
    {"event": "SuperBowl", "date": "2016-02-07"},
    {"event": "ValentinesDay", "date": "2016-02-14"},
    {"event": "Easter", "date": "2016-03-27"},
    {"event": "Mother's day", "date": "2016-05-08"},
]
DAYS_BEFORE = 4


def as_of_for(event_date: str) -> str:
    return str(date.fromisoformat(event_date) - timedelta(days=DAYS_BEFORE))


def create_views() -> None:
    c = db.client()
    for v in VIEWS:
        c.command(v)


_SALES = re.compile(r"\bm5_sales\b(?!_)", re.I)
_FCST = re.compile(r"\bforecasts\b(?!_)", re.I)
_HOLDOUT = re.compile(r"\bm5_holdout\b", re.I)
# agent_steps / agent_runs hold the tool outputs of earlier runs, backtests against later sales included.
_FUTURE_TABLES = re.compile(
    r"\b(m5_sales_wide|backtest_results|prescriptions|orders|eval_scores|agent_steps|agent_runs)\b", re.I)


def rewrite(sql: str, as_of: str | None = None) -> str:
    """Point every read of sales and forecasts at the as-of views. Raises on the sealed holdout."""
    if _HOLDOUT.search(sql):
        raise PermissionError("m5_holdout is sealed: agents cannot read it")
    as_of = as_of or AS_OF.get()
    if not as_of:
        return sql
    date.fromisoformat(as_of)  # validates the literal before it goes into SQL
    if _FUTURE_TABLES.search(sql):
        raise PermissionError("in a time-machine run, tables that summarise the future "
                              "(m5_sales_wide, backtest_results, prescriptions, orders) are off limits")
    sql = _SALES.sub(f"m5_sales_asof(as_of='{as_of}')", sql)
    return _FCST.sub(f"forecasts_asof(as_of='{as_of}')", sql)


def replay(event: str, event_date: str, store: str, dept: str, model_size: str = "28M") -> dict:
    """Deterministic pipeline at one decision point: Timestral forecast from data up to as_of,
    newsvendor order, then the dollars it would have cost against what actually sold."""
    from . import backtest, tools
    as_of = as_of_for(event_date)
    fc = tools.forecast(cutoff=as_of, model_size=model_size, stores=[store], dept=dept)
    if "error" in fc:
        return {"event": event, "as_of": as_of, "error": fc["error"]}
    rx = tools.prescribe(fc["run_id"], stores=[store], dept=dept)
    bt = backtest.run(fc["run_id"], rx["prescription_run_id"])
    costs = pd.DataFrame(bt["policy_costs"])
    allc = costs[costs["segment"] == "all"].set_index("policy")
    out = {
        "event": event, "event_date": event_date, "as_of": as_of, "store": store, "dept": dept,
        "forecast_run_id": fc["run_id"], "prescription_run_id": rx["prescription_run_id"],
        "units_at_median": rx["units_at_median"], "units_at_q90": rx["units_at_q90"],
        "units_recommended": rx["units_order_up_to"],
        "cost_usd": allc["total_cost_usd"].round(2).to_dict(),
        "fill_rate": allc["fill_rate"].round(4).to_dict(),
    }
    base = allc.loc["moving_avg_safety_stock", "total_cost_usd"]
    ours = allc.loc["timestral_newsvendor", "total_cost_usd"]
    out["saving_vs_moving_avg_pct"] = round(100 * (base - ours) / base, 1) if base else None
    naive = allc.loc["naive_last_period", "total_cost_usd"]
    out["saving_vs_naive_pct"] = round(100 * (naive - ours) / naive, 1) if naive else None
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("views")
    r = sub.add_parser("replay")
    r.add_argument("--event", required=True)
    r.add_argument("--year", type=int)
    for p in (r, sub.add_parser("replay-all")):
        p.add_argument("--store", default="CA_3")
        p.add_argument("--dept", default="FOODS_3")
        p.add_argument("--model", default="28M")
    a = ap.parse_args()
    if a.cmd == "views":
        create_views()
        print("views ready")
        return
    create_views()
    points = DECISION_POINTS if a.cmd == "replay-all" else [
        p for p in DECISION_POINTS if p["event"] == a.event and (not a.year or p["date"].startswith(str(a.year)))]
    rows = []
    for p in points:
        res = replay(p["event"], p["date"], a.store, a.dept, a.model)
        print(json.dumps(res, default=str))
        rows.append(res)


if __name__ == "__main__":
    main()
