"""Backtest on days the model never saw. All scoring runs as SQL inside ClickHouse.

Two questions, two scores:
  1. Is the forecast good? Weighted quantile loss over all 21 levels, interval coverage, and
     weighted MAPE of the median, against two baselines: seasonal naive (same weekday last week)
     and the empirical 10/50/90% of the last 28 days.
  2. Is the decision good? Dollars lost to stockouts plus dollars of overstock over the
     protection period, for four ordering policies, against what actually sold.

    uv run python -m aot.backtest --forecast-run fc-28M-... [--prescription-run rx-...]
"""
from __future__ import annotations

import argparse
import json
import uuid
from datetime import date, datetime, timedelta, timezone
from statistics import NormalDist

import pandas as pd

from . import config, db
from .policy import CATEGORY_ECONOMICS, critical_ratio


def forecast_metrics_sql(run_id: str) -> str:
    return f"""
WITH
  (SELECT any(cutoff) FROM forecasts WHERE run_id = {run_id!r}) AS cut,
  (SELECT max(horizon) FROM forecasts WHERE run_id = {run_id!r}) AS H
SELECT
  if(grouping(a.cat_id) = 0, concat('cat:', a.cat_id), if(grouping(f.store_id) = 0, concat('store:', f.store_id), 'all')) AS segment,
  count() AS points,
  sum(y) AS units,
  -- weighted quantile loss over the 21 Timestral quantiles (lower is better)
  sum(arraySum(arrayMap((qv, l) -> 2 * if(y >= qv, l * (y - qv), (1 - l) * (qv - y)), f.q, f.quantile_levels)))
    / (21 * sum(y)) AS wql_timestral,
  -- same loss on the 10/50/90 levels only, so the empirical baseline is comparable
  sum(2 * (if(y >= f.q10, 0.1 * (y - f.q10), 0.9 * (f.q10 - y)) + if(y >= f.q50, 0.5 * (y - f.q50), 0.5 * (f.q50 - y))
         + if(y >= f.q90, 0.9 * (y - f.q90), 0.1 * (f.q90 - y)))) / (3 * sum(y)) AS wql3_timestral,
  sum(2 * (if(y >= b.e10, 0.1 * (y - b.e10), 0.9 * (b.e10 - y)) + if(y >= b.e50, 0.5 * (y - b.e50), 0.5 * (b.e50 - y))
         + if(y >= b.e90, 0.9 * (y - b.e90), 0.1 * (b.e90 - y)))) / (3 * sum(y)) AS wql3_empirical28,
  sum(abs(y - f.q50)) / sum(y) AS wmape_timestral_median,
  sum(abs(y - n.naive)) / sum(y) AS wmape_seasonal_naive,
  sum(abs(y - b.e50)) / sum(y) AS wmape_median28,
  avg(y >= f.q10 AND y <= f.q90) AS coverage_80,
  avg(y <= f.q50) AS share_below_median,
  avg(y <= f.q90) AS share_below_q90
FROM forecasts AS f
INNER JOIN (
  SELECT store_id, item_id, any(cat_id) AS cat_id, date, sum(units) AS y
  FROM m5_sales WHERE date > cut AND date <= cut + H GROUP BY store_id, item_id, date
) AS a ON a.store_id = f.store_id AND a.item_id = f.item_id AND a.date = f.target_date
INNER JOIN (
  -- seasonal naive: the same weekday in the last observed week
  SELECT store_id, item_id, date AS d, units AS naive FROM m5_sales WHERE date > cut - 7 AND date <= cut
) AS n ON n.store_id = f.store_id AND n.item_id = f.item_id
       AND n.d = cut - 7 + ((dateDiff('day', cut, f.target_date) - 1) % 7) + 1
INNER JOIN (
  SELECT store_id, item_id,
         quantileExact(0.1)(units) AS e10, quantileExact(0.5)(units) AS e50, quantileExact(0.9)(units) AS e90
  FROM m5_sales WHERE date > cut - 28 AND date <= cut GROUP BY store_id, item_id
) AS b ON b.store_id = f.store_id AND b.item_id = f.item_id
WHERE f.run_id = {run_id!r} AND f.level = 'item_store'
GROUP BY GROUPING SETS ((), (a.cat_id), (f.store_id))
ORDER BY segment"""


def policy_cost_sql(rx_run_id: str) -> str:
    z = {cat: NormalDist().inv_cdf(critical_ratio(cat)) for cat in CATEGORY_ECONOMICS}
    z_case = "multiIf(" + ", ".join(f"p.cat_id = {k!r}, {v:.4f}" for k, v in z.items()) + ", 1.28)"
    return f"""
WITH
  (SELECT any(order_date) FROM prescriptions WHERE run_id = {rx_run_id!r}) AS od,
  (SELECT any(protection_days) FROM prescriptions WHERE run_id = {rx_run_id!r}) AS P
SELECT
  if(grouping(p.cat_id) = 0, concat('cat:', p.cat_id), 'all') AS segment,
  pol AS policy,
  count() AS series,
  sum(D) AS units_sold,
  sum(S) AS units_stocked,
  sum(p.cost_under * greatest(D - S, 0)) AS stockout_cost_usd,
  sum(p.cost_over * greatest(S - D, 0)) AS overstock_cost_usd,
  stockout_cost_usd + overstock_cost_usd AS total_cost_usd,
  sum(least(S, D)) / sum(D) AS fill_rate,
  avg(D <= S) AS in_stock_share
FROM prescriptions AS p
INNER JOIN (
  SELECT store_id, item_id,
         toFloat64(sumIf(units, date > od AND date <= od + P)) AS D,
         sumIf(units, date > od - P AND date <= od) AS last_period,
         avgIf(units, date > od - 28 AND date <= od) AS m28,
         stddevPopIf(units, date > od - 28 AND date <= od) AS s28
  FROM m5_sales WHERE date > od - 28 AND date <= od + P
  GROUP BY store_id, item_id
) AS a ON a.store_id = p.store_id AND a.item_id = p.item_id
ARRAY JOIN
  ['timestral_newsvendor', 'timestral_median', 'naive_last_period', 'moving_avg_safety_stock'] AS pol,
  [toFloat64(p.order_up_to), ceil(p.demand_q50), toFloat64(a.last_period),
   ceil(P * a.m28 + {z_case} * a.s28 * sqrt(P))] AS S
WHERE p.run_id = {rx_run_id!r}
GROUP BY GROUPING SETS ((pol), (pol, p.cat_id))
ORDER BY segment, total_cost_usd"""


def _store(backtest_id: str, run_id: str, cutoff, model: str, df: pd.DataFrame, id_cols: list[str]):
    now = datetime.now(timezone.utc)
    rows = []
    for _, r in df.iterrows():
        seg = "|".join(str(r[c]) for c in id_cols)
        for col in df.columns:
            if col in id_cols or not pd.api.types.is_number(r[col]):
                continue
            rows.append({"backtest_id": backtest_id, "made_at": now, "forecast_run_id": run_id,
                         "cutoff": cutoff, "model": model, "level": "item_store",
                         "metric": col, "segment": seg, "value": float(r[col])})
    if rows:
        db.client().insert_df("backtest_results", pd.DataFrame(rows))


def check_actuals(start, days: int, what: str, last_observed: str = config.M5_LAST_OBSERVED) -> None:
    """Raise if the `days` days after `start` are not all in m5_sales.

    A live forecast (cutoff = the last observed day) has nothing to score yet. Without this check
    the forecast metrics come back empty and every policy scores pure overstock (D = 0), and those
    rows would become the newest backtest in backtest_results."""
    start = pd.Timestamp(start).date()
    last = date.fromisoformat(last_observed)
    if start + timedelta(days=int(days)) > last:
        raise ValueError(f"no actuals after {start} for this {what}: it is a live run, nothing to score yet "
                         f"(a backtest needs {what} date <= {last - timedelta(days=int(days))})")


def run(forecast_run_id: str, prescription_run_id: str | None = None) -> dict:
    c = db.client()
    meta = c.query_df(f"SELECT count() AS n, any(cutoff) AS cutoff, any(model) AS model, max(horizon) AS H "
                      f"FROM forecasts WHERE run_id = {forecast_run_id!r}")
    if not int(meta["n"].iloc[0]):
        raise ValueError(f"unknown forecast run {forecast_run_id!r}")
    cutoff, model = meta["cutoff"].iloc[0], meta["model"].iloc[0]
    check_actuals(cutoff, int(meta["H"].iloc[0]), "forecast cutoff")
    if prescription_run_id:
        rx = c.query_df(f"SELECT count() AS n, any(order_date) AS od, any(protection_days) AS P "
                        f"FROM prescriptions WHERE run_id = {prescription_run_id!r}")
        if not int(rx["n"].iloc[0]):
            raise ValueError(f"unknown prescription run {prescription_run_id!r}")
        check_actuals(rx["od"].iloc[0], int(rx["P"].iloc[0]), "order date")
    bid = f"bt-{uuid.uuid4().hex[:8]}"
    fm = c.query_df(forecast_metrics_sql(forecast_run_id))
    _store(bid, forecast_run_id, cutoff, model, fm, ["segment"])
    out = {"backtest_id": bid, "forecast_run_id": forecast_run_id, "cutoff": str(cutoff), "model": model,
           "forecast_metrics": fm.round(4).to_dict(orient="records")}
    if prescription_run_id:
        pc = c.query_df(policy_cost_sql(prescription_run_id))
        _store(bid, forecast_run_id, cutoff, model, pc, ["segment", "policy"])
        out["prescription_run_id"] = prescription_run_id
        out["policy_costs"] = pc.round(4).to_dict(orient="records")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--forecast-run", required=True)
    ap.add_argument("--prescription-run")
    a = ap.parse_args()
    r = run(a.forecast_run, a.prescription_run)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    print(pd.DataFrame(r["forecast_metrics"]).to_string(index=False))
    if "policy_costs" in r:
        print(pd.DataFrame(r["policy_costs"]).to_string(index=False))
    print(json.dumps({"backtest_id": r["backtest_id"]}))


if __name__ == "__main__":
    main()
