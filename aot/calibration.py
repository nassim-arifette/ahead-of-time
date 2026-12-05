"""Pick the day-to-day correlation rho from data, and show how calibrated the 10-day demand is.

For an order, what matters is total demand over the protection period, not each day. We rebuild
that total from Timestral's daily quantiles for several rho values and check, on days the model
never saw, how often actual demand fell below each quantile. A calibrated q90 is beaten 10% of
the time, and the newsvendor quantile should be hit as often as its critical ratio says.

The chosen rho is fitted on the actuals of the calibration window (cutoff+1 .. cutoff+P), so it
must only be applied to a later, non-overlapping scored window. Calibrate on an earlier origin
and pass the cutoff you will score, e.g. backtest at 2016-04-24 -> calibrate on 2016-03-27;
holdout at 2016-05-22 -> calibrate on 2016-04-24:

    uv run python -m aot.calibration --forecast-run fc-28M-2016-03-27-xxxx --scored-cutoff 2016-04-24
"""
from __future__ import annotations

import argparse
import json
import uuid
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd

from . import db
from .policy import CATEGORY_ECONOMICS, LEAD_TIME_DAYS, REVIEW_DAYS, critical_ratio, sum_quantiles

RHOS = [0.0, 0.15, 0.3, 0.5, 0.7, 1.0]
PIT_LEVELS = np.round(np.arange(0.05, 1.0, 0.05), 2)


def load(forecast_run_id: str):
    P = LEAD_TIME_DAYS + REVIEW_DAYS
    df = db.q(f"""
    SELECT f.store_id AS store_id, f.item_id AS item_id, any(f.cutoff) AS cutoff,
           any(f.quantile_levels) AS levels,
           arrayMap(x -> x.2, arraySort(groupArray((f.horizon, f.q)))) AS daily_q
    FROM forecasts AS f
    WHERE f.run_id = {forecast_run_id!r} AND f.level = 'item_store' AND f.horizon <= {P}
    GROUP BY store_id, item_id ORDER BY store_id, item_id""")
    cutoff = pd.Timestamp(df["cutoff"].iloc[0]).date()
    act = db.q(f"""
    SELECT store_id, item_id, any(cat_id) AS cat_id, sum(units) AS D
    FROM m5_sales WHERE date > '{cutoff}' AND date <= toDate('{cutoff}') + {P}
    GROUP BY store_id, item_id""")
    df = df.merge(act, on=["store_id", "item_id"], how="inner")
    levels = np.asarray(df["levels"].iloc[0], dtype=np.float32)
    V = np.sort(np.stack([np.stack([np.asarray(d, dtype=np.float32) for d in r]) for r in df["daily_q"]]), axis=2)
    return df, V, levels, cutoff


def check_no_overlap(calib_cutoff, scored_cutoff) -> None:
    """Raise if the calibration window reaches into the scored window.

    rho is picked on actuals cutoff+1..cutoff+P; the newsvendor is scored on scored_cutoff+1..+P.
    The last calibration day must be on or before scored_cutoff, otherwise rho is tuned on the
    test days and the reported saving is optimistic."""
    P = LEAD_TIME_DAYS + REVIEW_DAYS
    calib_end = pd.Timestamp(calib_cutoff).date() + timedelta(days=P)
    scored = date.fromisoformat(str(scored_cutoff))
    if calib_end > scored:
        raise ValueError(f"calibration window ends {calib_end}, after the scored cutoff {scored}: "
                         f"calibrate on a forecast with cutoff <= {scored - timedelta(days=P)}")


def run(forecast_run_id: str, write: bool = True, scored_cutoff: str | None = None) -> dict:
    """scored_cutoff: cutoff of the run this rho will be applied to; checked for no overlap."""
    df, V, levels, cutoff = load(forecast_run_id)
    if scored_cutoff:
        check_no_overlap(cutoff, scored_cutoff)
    D = df["D"].to_numpy(dtype=np.float32)
    cr = df["cat_id"].map(critical_ratio).to_numpy(dtype=np.float32)
    rows, pit = [], {}
    for rho in RHOS:
        probs = np.column_stack([np.full(len(df), 0.1), np.full(len(df), 0.5), np.full(len(df), 0.9), cr]
                                + [np.full(len(df), p) for p in PIT_LEVELS]).astype(np.float32)
        q = sum_quantiles(V, levels, probs, rho)
        r = {"rho": rho, "series": int(len(df)),
             "coverage_80": float(np.mean((D >= q[:, 0]) & (D <= q[:, 2]))),
             "share_below_q50": float(np.mean(D <= q[:, 1])),
             "share_below_q90": float(np.mean(D <= q[:, 2]))}
        for cat in CATEGORY_ECONOMICS:
            m = (df["cat_id"] == cat).to_numpy()
            r[f"hit_rate_cr_{cat}"] = float(np.mean(D[m] <= q[m, 3]))
            r[f"target_cr_{cat}"] = round(critical_ratio(cat), 3)
        # pinball loss at the critical ratio: the quantity the order actually depends on
        e = D - q[:, 3]
        r["pinball_at_cr"] = float(np.mean(np.maximum(cr * e, (cr - 1) * e)))
        rows.append(r)
        # PIT histogram (how many of the 19 levels the actual exceeded) for the calibration chart
        k = (D[:, None] > q[:, 4:]).sum(axis=1)
        pit[rho] = np.bincount(k, minlength=len(PIT_LEVELS) + 1).tolist()
    res = pd.DataFrame(rows)
    # Choose rho by the loss at the critical ratio: the order-up-to level is that quantile, so it is
    # the one that has to be calibrated. 80% coverage is the tie-breaker and a diagnostic.
    res["score"] = res["pinball_at_cr"] / res["pinball_at_cr"].min() + (res["coverage_80"] - 0.8).abs() * 1e-3
    best = float(res.sort_values("score").iloc[0]["rho"])
    # First cutoff this rho can be applied to without seeing its own scored days.
    valid_from = cutoff + timedelta(days=LEAD_TIME_DAYS + REVIEW_DAYS)
    out = {"forecast_run_id": forecast_run_id, "cutoff": str(cutoff), "best_rho": best,
           "rho_source": forecast_run_id, "valid_for_cutoffs_from": str(valid_from),
           "scored_cutoff": scored_cutoff,
           "table": res.drop(columns="score").round(4).to_dict(orient="records"),
           "pit_histogram": {str(k): v for k, v in pit.items()}, "pit_levels": PIT_LEVELS.tolist()}
    if write:
        now = datetime.now(timezone.utc)
        bid = f"cal-{uuid.uuid4().hex[:8]}"
        long = res.drop(columns="score").melt(id_vars=["rho"], var_name="metric", value_name="value")
        long = long[pd.to_numeric(long["value"], errors="coerce").notna()]
        rows = pd.DataFrame({"metric": "calib_" + long["metric"], "segment": "rho=" + long["rho"].astype(str),
                             "value": long["value"].astype(float)})
        # Provenance row: the frozen rho and where it came from, for the backtest to cite.
        rows = pd.concat([rows, pd.DataFrame({"metric": ["calib_best_rho"],
                                              "segment": [f"rho_source={forecast_run_id}"], "value": [best]})])
        rows["backtest_id"], rows["made_at"], rows["forecast_run_id"] = bid, now, forecast_run_id
        rows["cutoff"], rows["model"], rows["level"] = cutoff, "calibration", "item_store_10day_sum"
        db.client().insert_df("backtest_results", rows.reset_index(drop=True))
        out["calibration_id"] = bid
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--forecast-run", required=True)
    ap.add_argument("--scored-cutoff", default=None,
                    help="cutoff the chosen rho will be applied to; refuses an overlapping window")
    a = ap.parse_args()
    r = run(a.forecast_run, scored_cutoff=a.scored_cutoff)
    print(pd.DataFrame(r["table"]).to_string(index=False))
    print(json.dumps({"best_rho": r["best_rho"], "rho_source": r["rho_source"],
                      "valid_for_cutoffs_from": r["valid_for_cutoffs_from"],
                      "calibration_id": r.get("calibration_id")}))


if __name__ == "__main__":
    main()
