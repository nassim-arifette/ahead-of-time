"""Sealed holdout: actuals the model and the team never trained or tuned on.

The M5 evaluation days (2016-05-23 to 2016-06-19, d_1942 to d_1969) are kept out of `m5_sales`.
They are loaded into `m5_holdout` only when we score, and every forecast (and prescription) that
gets scored on them must have been written before the holdout was first opened. That ordering is
the proof.

The first open time lives in `holdout_opens`, an append-only log that is never truncated: reloading
the holdout cannot move it forward, so a forecast written after someone looked at the actuals can
never pass the check. A second load is refused unless --force is given, and is logged too.

The jury's own holdout file (any wide M5 CSV with d_ columns) goes through the same path:

    uv run python -m aot.holdout load [path/to/file.csv] [--force]
    uv run python -m aot.holdout score --forecast-run fc-209M-2016-05-22-xxxx [--prescription-run rx-...]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import date, datetime, timedelta, timezone

import pandas as pd

from . import backtest, config, db

DDL = """CREATE TABLE IF NOT EXISTS m5_holdout (
    item_id LowCardinality(String), cat_id LowCardinality(String), store_id LowCardinality(String),
    date Date, units UInt16, loaded_at DateTime64(3), source String
) ENGINE = MergeTree ORDER BY (store_id, item_id, date)"""

# Append-only: one row per load. min(opened_at) is the moment the actuals were first visible.
OPENS_DDL = """CREATE TABLE IF NOT EXISTS holdout_opens (
    opened_at DateTime64(3), source String, sha256 String, rows UInt64, forced UInt8
) ENGINE = MergeTree ORDER BY opened_at"""

OPENED_SQL = "SELECT min(opened_at) FROM holdout_opens"


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load(path: str | None = None, force: bool = False) -> dict:
    path = path or str(config.DATA_RAW / "sales_test_evaluation.csv")
    c = db.client()
    c.command(DDL)
    c.command(OPENS_DDL)
    previous = int(c.query("SELECT count() FROM holdout_opens").result_rows[0][0])
    if previous and not force:
        raise RuntimeError("the holdout was already opened; reloading needs --force "
                           "(the first open time is kept either way)")
    df = pd.read_csv(path)
    day_cols = [c_ for c_ in df.columns if c_.startswith("d_")]
    long = df.melt(id_vars=["item_id", "cat_id", "store_id"], value_vars=day_cols, var_name="d", value_name="units")
    d1 = date.fromisoformat(config.M5_START)
    long["date"] = long["d"].str[2:].astype(int).map(lambda n: d1 + timedelta(days=n - 1))
    loaded_at = datetime.now(timezone.utc)
    source = path.replace("\\", "/").split("/")[-1]
    long["loaded_at"] = loaded_at
    long["source"] = source
    long["units"] = long["units"].astype("uint16")
    # Log the open before the data becomes readable, so the log can only be early, never late.
    c.insert_df("holdout_opens", pd.DataFrame([{
        "opened_at": loaded_at, "source": source, "sha256": _sha256(path),
        "rows": len(long), "forced": int(bool(previous)),
    }]))
    c.command("TRUNCATE TABLE m5_holdout")
    c.insert_df("m5_holdout", long[["item_id", "cat_id", "store_id", "date", "units", "loaded_at", "source"]])
    first = c.query(OPENED_SQL).result_rows[0][0]
    return {"rows": len(long), "from": str(long["date"].min()), "to": str(long["date"].max()),
            "loaded_at": loaded_at.isoformat(), "first_opened_at": str(first), "reload": bool(previous)}


def _swap(sql: str, old: str, new: str) -> str:
    """Replace one exact fragment of a backtest query; fail loudly if backtest.py changed shape."""
    if sql.count(old) != 1:
        raise RuntimeError(f"backtest SQL changed, cannot point it at the holdout: {old!r}")
    return sql.replace(old, new)


def forecast_metrics_sql(run_id: str) -> str:
    # Same metrics and baselines as the backtest (seasonal naive, empirical-28 quantiles). Only the
    # actuals `a` come from m5_holdout; the baseline inputs still come from m5_sales (dates <= cut).
    return _swap(backtest.forecast_metrics_sql(run_id),
                 "FROM m5_sales WHERE date > cut AND date <= cut + H",
                 "FROM m5_holdout WHERE date > cut AND date <= cut + H")


def policy_cost_sql(rx_run_id: str) -> str:
    # Demand D over the protection period comes from m5_holdout (days after the order date); the
    # history the baseline policies use (last period, 28-day mean and stddev) from m5_sales.
    return _swap(backtest.policy_cost_sql(rx_run_id),
                 "FROM m5_sales WHERE date > od - 28 AND date <= od + P",
                 "FROM (SELECT store_id, item_id, date, units FROM m5_sales WHERE date <= od"
                 " UNION ALL SELECT store_id, item_id, date, units FROM m5_holdout WHERE date > od)"
                 " WHERE date > od - 28 AND date <= od + P")


def proof(table: str, run_id: str) -> dict:
    """Was every row of this run written before the holdout was first opened?

    Uses max(made_at) over the whole run: forecasting.main writes one run_id in per-store chunks,
    each with its own made_at, so the latest chunk is the one that has to predate the opening."""
    if table not in ("forecasts", "prescriptions"):
        raise ValueError(table)
    c = db.client()
    c.command(OPENS_DDL)  # a holdout loaded before this log existed: opened is then 1970, so no proof
    r = c.query(
        f"SELECT max(made_at) AS made, ({OPENED_SQL}) AS opened, count() AS n "
        f"FROM {table} WHERE run_id = %(rid)s", parameters={"rid": run_id}).result_rows[0]
    made, opened, n = r
    if not n:
        raise ValueError(f"unknown run {run_id!r} in {table}")
    return {"run_made_at": str(made), "holdout_opened_at": str(opened),
            "written_before_holdout_opened": made < opened}


def score(forecast_run_id: str) -> pd.DataFrame:
    """Timestral vs seasonal naive vs empirical-28 on the sealed days, plus the ordering proof."""
    p = proof("forecasts", forecast_run_id)
    df = db.client().query_df(forecast_metrics_sql(forecast_run_id))
    for k, v in p.items():
        df[k] = v
    return df


def score_policies(rx_run_id: str) -> pd.DataFrame:
    """Dollars lost per ordering policy on the sealed days, plus the ordering proof."""
    p = proof("prescriptions", rx_run_id)
    df = db.client().query_df(policy_cost_sql(rx_run_id))
    for k, v in p.items():
        df[k] = v
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    lp = sub.add_parser("load")
    lp.add_argument("path", nargs="?")
    lp.add_argument("--force", action="store_true", help="reload even though the holdout was opened before")
    sp = sub.add_parser("score")
    sp.add_argument("--forecast-run", required=True)
    sp.add_argument("--prescription-run")
    a = ap.parse_args()
    if a.cmd == "load":
        print(json.dumps(load(a.path, force=a.force)))
    else:
        pd.set_option("display.width", 220)
        pd.set_option("display.max_columns", 30)
        print(score(a.forecast_run).to_string(index=False))
        if a.prescription_run:
            print(score_policies(a.prescription_run).to_string(index=False))


if __name__ == "__main__":
    main()
