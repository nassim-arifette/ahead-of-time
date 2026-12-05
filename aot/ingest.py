"""Load M5 (sales, calendar, prices) into ClickHouse.

The wide sales file is uploaded as one array per series (30,490 rows), then ClickHouse
unrolls it into ~59M daily rows with ARRAY JOIN, so the heavy reshaping runs in SQL.

    uv run python -m aot.ingest
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from . import config, db


def load_sales(c) -> None:
    path = config.DATA_RAW / "sales_train_evaluation.csv"
    df = pd.read_csv(path)
    day_cols = [col for col in df.columns if col.startswith("d_")]
    units = df[day_cols].to_numpy(dtype=np.uint16)
    wide = pd.DataFrame(
        {
            "id": df["id"] if "id" in df else df["item_id"] + "_" + df["store_id"],
            "item_id": df["item_id"],
            "dept_id": df["dept_id"],
            "cat_id": df["cat_id"],
            "store_id": df["store_id"],
            "state_id": df["state_id"],
            "units": list(units),
        }
    )
    c.command("TRUNCATE TABLE IF EXISTS m5_sales_wide")
    for start in range(0, len(wide), 3000):
        c.insert_df("m5_sales_wide", wide.iloc[start : start + 3000])
    print(f"m5_sales_wide: {len(wide)} series x {len(day_cols)} days uploaded")

    c.command("TRUNCATE TABLE IF EXISTS m5_sales")
    c.command(
        f"""
        INSERT INTO m5_sales
        SELECT item_id, dept_id, cat_id, store_id, state_id,
               toDate('{config.M5_START}') + (n - 1) AS date, u AS units
        FROM m5_sales_wide
        ARRAY JOIN units AS u, arrayEnumerate(units) AS n
        """
    )
    n = c.query("SELECT count() FROM m5_sales").result_rows[0][0]
    print(f"m5_sales: {n:,} daily rows (unrolled in ClickHouse)")


def load_calendar(c) -> None:
    cal = pd.read_csv(config.DATA_RAW / "calendar.csv", parse_dates=["date"])
    cal = cal[
        ["date", "wm_yr_wk", "weekday", "event_name_1", "event_type_1",
         "event_name_2", "event_type_2", "snap_CA", "snap_TX", "snap_WI"]
    ]
    cal["date"] = cal["date"].dt.date
    for col in ["event_name_1", "event_type_1", "event_name_2", "event_type_2"]:
        cal[col] = cal[col].astype(object).where(cal[col].notna(), None)
    c.command("TRUNCATE TABLE IF EXISTS m5_calendar")
    c.insert_df("m5_calendar", cal)
    print(f"m5_calendar: {len(cal)} days, through {cal['date'].max()}")


def load_prices(c) -> None:
    c.command("TRUNCATE TABLE IF EXISTS m5_prices")
    total = 0
    for chunk in pd.read_csv(config.DATA_RAW / "sell_prices.csv", chunksize=1_000_000):
        chunk["sell_price"] = chunk["sell_price"].astype("float32")
        c.insert_df("m5_prices", chunk)
        total += len(chunk)
    print(f"m5_prices: {total:,} weekly prices")


def main() -> None:
    t = time.time()
    db.init_schema()
    c = db.client()
    load_calendar(c)
    load_prices(c)
    load_sales(c)
    print(f"done in {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
