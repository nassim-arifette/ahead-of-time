"""From a Timestral forecast to an order-up-to level, per item and store.

Newsvendor logic. Over the protection period (lead time + review period), a unit short costs the
lost margin (Cu) and a unit left over costs holding, spoilage and markdown (Co). The best stock level
is the Cu / (Cu + Co) quantile of demand over that period, so the service level falls out of the
economics instead of being picked by hand.

Timestral gives 21 quantiles per day. The quantile of a 10-day sum is not the sum of daily quantiles,
so we sample daily demand through a Gaussian copula with correlation rho between days (rho=0 means
independent days, rho=1 means every day is high together) and read the quantile of the sum.

    uv run python -m aot.policy --forecast-run fc-28M-2016-04-24-xxxx
"""
from __future__ import annotations

import argparse
import json
import math
import uuid
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import torch

from . import db

# Assumptions an operator can change. Margin = lost profit per unit short, as a share of price.
# Over = cost per unit left over at the end of the period (holding + spoilage + markdown).
CATEGORY_ECONOMICS = {
    "FOODS": {"margin": 0.25, "over": 0.10},      # perishable: overstock spoils
    "HOUSEHOLD": {"margin": 0.35, "over": 0.04},
    "HOBBIES": {"margin": 0.40, "over": 0.05},
}
LEAD_TIME_DAYS = 3
REVIEW_DAYS = 7
# Fitted by aot.calibration on the 2016-03-27 origin (cal-38626f63, CA_3 FOODS_3), scored only on
# later cutoffs: rho = 0 gives the lowest pinball loss at the critical ratio.
DEFAULT_RHO = 0.0


def critical_ratio(cat: str) -> float:
    e = CATEGORY_ECONOMICS[cat]
    return e["margin"] / (e["margin"] + e["over"])


def _sum_quantiles(V: np.ndarray, levels: np.ndarray, probs: np.ndarray, rho: float,
                   n_samples: int = 4096, seed: int = 7) -> np.ndarray:
    """V: (n, P, L) daily quantiles. probs: (n, K) levels wanted for the P-day sum. Returns (n, K)."""
    n, P, L = V.shape
    # Scrambled Sobol points instead of plain random draws: every series shares the same draws, so
    # Monte Carlo error does not average out across series in totals. Low-discrepancy points keep
    # that shared error small. Column 0 drives the common shock, columns 1..P the daily shocks.
    sob = torch.quasirandom.SobolEngine(P + 1, scramble=True, seed=seed).draw(n_samples).double()
    zs = torch.special.ndtri(sob.clamp(1e-6, 1 - 1e-6))
    zc, zd = zs[:, :1], zs[:, 1:]
    z = math.sqrt(rho) * zc + math.sqrt(1 - rho) * zd
    u = torch.special.ndtr(z).numpy().astype(np.float32).clip(levels[0], levels[-1])  # (S, P)
    hi = np.searchsorted(levels, u, side="left").clip(1, L - 1)
    lo = hi - 1
    w = ((u - levels[lo]) / (levels[hi] - levels[lo])).astype(np.float32)
    total = np.zeros((n, n_samples), dtype=np.float32)
    for d in range(P):
        a = V[:, d, lo[:, d]]
        b = V[:, d, hi[:, d]]
        total += a * (1 - w[:, d]) + b * w[:, d]
    # Each series has its own target probability (critical ratio by category): read it off the
    # sorted samples with linear interpolation. NaN probabilities would break the index maths.
    total.sort(axis=1)
    probs = np.nan_to_num(np.asarray(probs, dtype=np.float64), nan=0.5).clip(0.0, 1.0)
    pos = probs * (n_samples - 1)                      # (n, K)
    lo_i = np.floor(pos).astype(np.int64)
    hi_i = np.minimum(lo_i + 1, n_samples - 1)
    frac = (pos - lo_i).astype(np.float32)
    rows = np.arange(n)[:, None]
    return total[rows, lo_i] * (1 - frac) + total[rows, hi_i] * frac


def sum_quantiles(V, levels, probs, rho, n_samples=4096):
    # chunk to keep memory flat on 30k series (500 x 4096 float32 = 8 MB per buffer)
    outs = []
    for s in range(0, V.shape[0], 500):
        outs.append(_sum_quantiles(V[s:s + 500], levels, probs[s:s + 500], rho, n_samples))
    return np.concatenate(outs, axis=0)


def prescribe(forecast_run_id: str, stores: list[str] | None = None, dept: str | None = None,
              items: list[str] | None = None, rho: float = DEFAULT_RHO, write: bool = True) -> dict:
    c = db.client()
    P = LEAD_TIME_DAYS + REVIEW_DAYS
    where = [f"f.run_id = {forecast_run_id!r}", f"f.horizon <= {P}", "f.level = 'item_store'"]
    if stores:
        where.append(f"f.store_id IN ({', '.join(repr(s) for s in stores)})")
    if items:
        where.append(f"f.item_id IN ({', '.join(repr(i) for i in items)})")
    if dept:
        where.append(f"f.item_id LIKE {dept + '_%'!r}")
    sql = f"""
    SELECT f.store_id AS store_id, f.item_id AS item_id, any(f.cutoff) AS cutoff,
           any(f.quantile_levels) AS levels,
           arrayMap(x -> x.2, arraySort(groupArray((f.horizon, f.q)))) AS daily_q
    FROM forecasts AS f
    WHERE {' AND '.join(where)}
    GROUP BY store_id, item_id
    ORDER BY store_id, item_id"""
    fc = c.query_df(sql)
    if fc.empty:
        raise ValueError(f"no item-level forecast rows for run {forecast_run_id}")
    cutoff = pd.Timestamp(fc["cutoff"].iloc[0]).date()
    levels = np.asarray(fc["levels"].iloc[0], dtype=np.float32)
    V = np.stack([np.stack([np.asarray(d, dtype=np.float32) for d in row]) for row in fc["daily_q"]])
    V = np.sort(V, axis=2)  # guard against any crossing

    # context per series: price at the order week, category, recent history, events in the window
    keys_filter = " AND ".join(
        x for x in [
            f"store_id IN ({', '.join(repr(s) for s in stores)})" if stores else "",
            f"item_id IN ({', '.join(repr(i) for i in items)})" if items else "",
            f"dept_id = {dept!r}" if dept else "",
        ] if x
    ) or "1"
    ctx = c.query_df(f"""
    SELECT store_id, item_id, cat_id, dept_id,
           countIf(units > 0 AND date > toDate('{cutoff}') - 90) AS sale_days_90,
           countIf(units > 0) AS sale_days_all,
           sumIf(units, date > toDate('{cutoff}') - {P}) AS last_period_units,
           avgIf(units, date > toDate('{cutoff}') - 28) AS mean28,
           stddevPopIf(units, date > toDate('{cutoff}') - 28) AS sd28
    FROM m5_sales
    WHERE date <= '{cutoff}' AND date > toDate('{cutoff}') - 400 AND {keys_filter}
    -- cat_id and dept_id are grouped, not aggregated: an alias like any(dept_id) AS dept_id would
    -- shadow the column and turn the WHERE filter into an illegal aggregate.
    GROUP BY store_id, item_id, cat_id, dept_id""")
    prices = c.query_df(f"""
    SELECT p.store_id AS store_id, p.item_id AS item_id,
           -- -If aggregates over zero matching rows return 0, not NULL (item not launched yet):
           -- nullIf turns that into NULL so the pandas fallback below applies.
           nullIf(argMaxIf(p.sell_price, p.wm_yr_wk, p.wm_yr_wk <= (SELECT wm_yr_wk FROM m5_calendar WHERE date = '{cutoff}')), 0) AS price_now,
           nullIf(maxIf(p.sell_price, p.wm_yr_wk IN (SELECT wm_yr_wk FROM m5_calendar WHERE date BETWEEN toDate('{cutoff}') + 1 AND toDate('{cutoff}') + {P})), 0) AS price_max_window,
           minIf(p.sell_price, p.wm_yr_wk IN (SELECT wm_yr_wk FROM m5_calendar WHERE date BETWEEN toDate('{cutoff}') + 1 AND toDate('{cutoff}') + {P})) AS price_min_window
    FROM m5_prices AS p WHERE {keys_filter.replace('dept_id', 'substring(p.item_id, 1, length(p.item_id) - 4)')}
    GROUP BY store_id, item_id""")
    events = c.query_df(f"""
    SELECT groupArray(concat(toString(date), ' ', coalesce(event_name_1, ''), if(event_name_2 IS NULL, '', concat(' + ', event_name_2)))) AS ev
    FROM m5_calendar WHERE date BETWEEN toDate('{cutoff}') + 1 AND toDate('{cutoff}') + {P}
      AND (event_name_1 IS NOT NULL OR event_name_2 IS NOT NULL)""")["ev"].iloc[0]

    df = fc[["store_id", "item_id"]].merge(ctx, on=["store_id", "item_id"], how="left") \
        .merge(prices, on=["store_id", "item_id"], how="left")
    # A series with no sales rows in the window has no ctx row: recover category and department
    # from the M5 item id (FOODS_3_090 -> FOODS, FOODS_3).
    df["cat_id"] = df["cat_id"].fillna(df["item_id"].str.split("_").str[0])
    df["dept_id"] = df["dept_id"].fillna(df["item_id"].str.rsplit("_", n=1).str[0])
    df["price"] = df["price_now"].fillna(df["price_max_window"]).fillna(1.0).astype("float32")
    margin = df["cat_id"].map(lambda c: CATEGORY_ECONOMICS[c]["margin"])
    over = df["cat_id"].map(lambda c: CATEGORY_ECONOMICS[c]["over"])
    df["cost_under"] = (df["price"] * margin).astype("float32")
    df["cost_over"] = (df["price"] * over).astype("float32")
    # Price cancels in Cu / (Cu + Co), so take the ratio from the category: stays defined at price 0.
    df["critical_ratio"] = df["cat_id"].map(critical_ratio).astype("float32")

    probs = np.stack([np.full(len(df), 0.5), np.full(len(df), 0.9), df["critical_ratio"].to_numpy()], axis=1)
    sq = sum_quantiles(V, levels, probs.astype(np.float32), rho)
    df["demand_q50"], df["demand_q90"], df["demand_cr"] = sq[:, 0], sq[:, 1], sq[:, 2]
    df["order_up_to"] = np.ceil(df["demand_cr"] - 1e-6).clip(0).astype("uint32")

    def flags(r) -> list[str]:
        f = []
        if r.sale_days_all < 90:
            f.append("new_item")
        if r.sale_days_90 < 20:
            f.append("intermittent")
        if r.demand_q50 >= 1 and (r.demand_q90 - r.demand_q50) / max(r.demand_q50, 1) > 1.5:
            f.append("wide_range")
        if r.price_min_window and r.price and r.price_min_window < 0.9 * r.price:
            f.append("price_drop_in_window")
        if r.last_period_units > 0 and r.order_up_to > 3 * r.last_period_units:
            f.append("jump_vs_last_period")
        if events:
            f.append("event_in_window")
        return f

    df["flags"] = [flags(r) for r in df.itertuples()]
    run_id = f"rx-{uuid.uuid4().hex[:8]}"
    df["run_id"] = run_id
    df["forecast_run_id"] = forecast_run_id
    df["made_at"] = datetime.now(timezone.utc)
    df["order_date"] = cutoff
    df["protection_days"] = P
    df["policy"] = f"timestral_newsvendor_rho{rho}"
    cols = ["run_id", "forecast_run_id", "made_at", "store_id", "item_id", "cat_id", "dept_id",
            "order_date", "protection_days", "price", "cost_under", "cost_over", "critical_ratio",
            "demand_q50", "demand_q90", "demand_cr", "order_up_to", "policy", "flags"]
    if write:
        for s in range(0, len(df), 50_000):
            c.insert_df("prescriptions", df[cols].iloc[s:s + 50_000])
    summary = {
        "prescription_run_id": run_id,
        "forecast_run_id": forecast_run_id,
        "order_date": str(cutoff),
        "protection_days": P,
        "series": int(len(df)),
        "units_order_up_to": int(df["order_up_to"].sum()),
        "units_at_median": float(df["demand_q50"].sum().round(0)),
        "units_at_q90": float(df["demand_q90"].sum().round(0)),
        "value_usd_order_up_to": float((df["order_up_to"] * df["price"]).sum().round(0)),
        "events_in_window": list(events),
        "flag_counts": pd.Series([f for fl in df["flags"] for f in fl]).value_counts().to_dict(),
        "critical_ratio_by_cat": {k: round(critical_ratio(k), 3) for k in CATEGORY_ECONOMICS},
        "rho": rho,
    }
    return {"summary": summary, "frame": df[cols]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--forecast-run", required=True)
    ap.add_argument("--store", action="append")
    ap.add_argument("--rho", type=float, default=DEFAULT_RHO)
    a = ap.parse_args()
    r = prescribe(a.forecast_run, stores=a.store, rho=a.rho)
    print(json.dumps(r["summary"], indent=2, default=str))


if __name__ == "__main__":
    main()
