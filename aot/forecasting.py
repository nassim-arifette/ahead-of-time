"""Timestral forecasts for M5, fed straight from ClickHouse SQL and written back to it.

Each forecast is stored with when it was made, the cutoff it saw, and which model size made it.

    uv run python -m aot.forecasting --cutoff 2016-04-24 --model 28M            # all 30,490 series
    uv run python -m aot.forecasting --cutoff 2016-05-22 --model 209M --store CA_3 --dept FOODS_3
"""
from __future__ import annotations

import argparse
import json
import time
import uuid
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd

from . import config, db

_MODELS: dict[str, object] = {}
STORES = ["CA_1", "CA_2", "CA_3", "CA_4", "TX_1", "TX_2", "TX_3", "WI_1", "WI_2", "WI_3"]


def model(size: str):
    if size not in _MODELS:
        import torch
        from timestral import TimestralForecaster

        torch.set_num_threads(max(1, (torch.get_num_threads() or 4)))
        _MODELS[size] = TimestralForecaster.from_pretrained(f"mistralai/Timestral-{size}")
    return _MODELS[size]


def new_run_id(size: str, cutoff: str) -> str:
    return f"fc-{size}-{cutoff}-{uuid.uuid4().hex[:8]}"


@dataclass
class Scope:
    cutoff: str
    level: str = "item_store"          # item_store | dept_store
    stores: list[str] | None = None
    dept: str | None = None             # e.g. FOODS_3
    items: list[str] | None = None
    context_days: int = config.CONTEXT_DAYS
    horizon: int = config.HORIZON

    def where(self, alias: str = "", dept_from_item: bool = False) -> str:
        """Filter on the scope. dept_from_item: the table has no dept_id (m5_prices), so match
        the item id prefix instead (FOODS_3_123 belongs to FOODS_3)."""
        p = f"{alias}." if alias else ""
        parts = []
        if self.stores:
            parts.append(f"{p}store_id IN ({', '.join(repr(s) for s in self.stores)})")
        if self.dept and dept_from_item:
            parts.append(f"startsWith({p}item_id, {self.dept + '_'!r})")
        elif self.dept:
            parts.append(f"{p}dept_id = {self.dept!r}")
        if self.items:
            parts.append(f"{p}item_id IN ({', '.join(repr(i) for i in self.items)})")
        return " AND ".join(parts) if parts else "1"

    @property
    def start(self) -> date:
        return date.fromisoformat(self.cutoff) - timedelta(days=self.context_days - 1)

    @property
    def end(self) -> date:
        return date.fromisoformat(self.cutoff) + timedelta(days=self.horizon)


def history_sql(s: Scope) -> str:
    """The SQL that pulls the context window, one array per series. Shown in the demo."""
    if s.level == "dept_store":
        return f"""
SELECT store_id, dept_id AS item_id, any(state_id) AS state_id, any(cat_id) AS cat_id,
       dept_id, arrayMap(x -> x.2, arraySort(groupArray((date, units)))) AS y
FROM (
    SELECT store_id, dept_id, any(state_id) AS state_id, any(cat_id) AS cat_id, date, sum(units) AS units
    FROM m5_sales
    WHERE date BETWEEN '{s.start}' AND '{s.cutoff}' AND {s.where()}
    GROUP BY store_id, dept_id, date
)
GROUP BY store_id, dept_id
ORDER BY store_id, item_id"""
    return f"""
SELECT store_id, item_id, any(state_id) AS state_id, any(cat_id) AS cat_id, any(dept_id) AS dept_id,
       arrayMap(x -> x.2, arraySort(groupArray((date, units)))) AS y
FROM m5_sales AS src
WHERE src.date BETWEEN '{s.start}' AND '{s.cutoff}' AND {s.where('src')}
GROUP BY store_id, item_id
ORDER BY store_id, item_id"""


def calendar_covariates(s: Scope) -> pd.DataFrame:
    cal = db.q(
        f"""SELECT date, snap_CA, snap_TX, snap_WI,
                   toUInt8(event_name_1 IS NOT NULL OR event_name_2 IS NOT NULL) AS event,
                   toUInt8(event_type_1 = 'Sporting' OR event_type_2 = 'Sporting') AS sporting
            FROM m5_calendar WHERE date BETWEEN '{s.start}' AND '{s.end}' ORDER BY date"""
    )
    return cal


def price_matrix(s: Scope, keys: pd.DataFrame) -> np.ndarray:
    """Weekly shelf price spread over every day of context + horizon, as price / item median."""
    n_days = (s.end - s.start).days + 1
    df = db.q(
        f"""SELECT p.store_id AS store_id, p.item_id AS item_id,
                   groupArray(toUInt32(c.date - toDate('{s.start}'))) AS idx,
                   groupArray(p.sell_price) AS price
            FROM m5_calendar AS c
            INNER JOIN m5_prices AS p ON c.wm_yr_wk = p.wm_yr_wk
            WHERE c.date BETWEEN '{s.start}' AND '{s.end}' AND {s.where('p', dept_from_item=True)}
            GROUP BY store_id, item_id"""
    )
    lookup = {(r.store_id, r.item_id): (r.idx, r.price) for r in df.itertuples()}
    out = np.full((len(keys), n_days), np.nan, dtype=np.float32)
    for i, (st, it) in enumerate(zip(keys["store_id"], keys["item_id"])):
        if (st, it) in lookup:
            idx, pr = lookup[(st, it)]
            out[i, np.asarray(idx, dtype=np.int64)] = np.asarray(pr, dtype=np.float32)
    # Before launch there is no price: carry the first known price backwards, then normalise.
    out = pd.DataFrame(out).bfill(axis=1).ffill(axis=1).to_numpy(dtype=np.float32)
    med = np.nanmedian(out, axis=1, keepdims=True)
    med[~np.isfinite(med) | (med == 0)] = 1.0
    ratio = out / med
    ratio[~np.isfinite(ratio)] = 1.0
    return ratio


def run(scope: Scope, size: str = "28M", use_price: bool = True, batch: int = 256,
        note: str = "", trace_id: str = "", run_id: str | None = None,
        use_calendar: bool = True) -> dict:
    """use_calendar=False runs Timestral on the history alone: about 6x faster on CPU, used for
    the full 30,490-series catalog. The focus scope keeps SNAP, events and price."""
    t0 = time.time()
    c = db.client()
    sql = history_sql(scope)
    hist = c.query_df(sql)
    if hist.empty:
        raise ValueError(f"no history for scope {scope}")
    T = scope.context_days
    y = np.full((len(hist), T), np.nan, dtype=np.float32)
    for i, arr in enumerate(hist["y"]):
        a = np.asarray(arr, dtype=np.float32)[-T:]
        y[i, T - len(a):] = a
    # Zeros before an item's first sale mean "not on the shelf yet", not "zero demand".
    first = np.argmax(np.nan_to_num(y) > 0, axis=1)
    alive = (np.nan_to_num(y) > 0).any(axis=1)
    for i in np.where(alive)[0]:
        y[i, : first[i]] = np.nan

    cal = calendar_covariates(scope)
    state_snap = {"CA": cal["snap_CA"].to_numpy(), "TX": cal["snap_TX"].to_numpy(), "WI": cal["snap_WI"].to_numpy()}
    event = cal["event"].to_numpy(dtype=np.float32)
    sporting = cal["sporting"].to_numpy(dtype=np.float32)
    n_cov_days = len(cal)
    assert n_cov_days == T + scope.horizon, (n_cov_days, T, scope.horizon)
    covs = [np.stack([state_snap[s].astype(np.float32) for s in hist["state_id"]]),
            np.tile(event, (len(hist), 1)), np.tile(sporting, (len(hist), 1))]
    cov_names = ["snap", "event", "sporting_event"]
    if use_price and scope.level == "item_store":
        covs.append(price_matrix(scope, hist))
        cov_names.append("price_ratio")
    known = np.stack(covs, axis=1) if use_calendar else None  # (B, C, T+H)
    if not use_calendar:
        cov_names = []

    f = model(size)
    qs = []
    for b in range(0, len(hist), batch):
        fc = f.forecast(y[b : b + batch, None, :], prediction_length=scope.horizon,
                        known_covariates=None if known is None else known[b : b + batch])
        qs.append(np.asarray(fc.quantiles)[:, 0])  # (b, H, 21)
        levels = tuple(float(l) for l in fc.quantile_levels)
    Q = np.clip(np.concatenate(qs, axis=0), 0, None)  # demand is never negative
    seconds = time.time() - t0

    run_id = run_id or new_run_id(size, scope.cutoff)
    made_at = datetime.now(timezone.utc)
    lv = list(levels)
    i10, i50, i90 = lv.index(0.1), lv.index(0.5), lv.index(0.9)
    cutoff = date.fromisoformat(scope.cutoff)
    n, H = Q.shape[0], Q.shape[1]
    rows = pd.DataFrame(
        {
            "run_id": run_id,
            "made_at": made_at,
            "model": f"timestral-{size}",
            "model_size": size,
            "cutoff": cutoff,
            "level": scope.level,
            "store_id": np.repeat(hist["store_id"].to_numpy(), H),
            "item_id": np.repeat(hist["item_id"].to_numpy(), H),
            "target_date": np.tile([cutoff + timedelta(days=h + 1) for h in range(H)], n),
            "horizon": np.tile(np.arange(1, H + 1, dtype=np.uint8), n),
            "quantile_levels": [lv] * (n * H),
            "q": list(Q.reshape(n * H, -1)),
            "q10": Q[:, :, i10].reshape(-1),
            "q50": Q[:, :, i50].reshape(-1),
            "q90": Q[:, :, i90].reshape(-1),
        }
    )
    for start in range(0, len(rows), 200_000):
        c.insert_df("forecasts", rows.iloc[start : start + 200_000])
    c.insert_df(
        "forecast_runs",
        pd.DataFrame([{
            "run_id": run_id, "made_at": made_at, "model": f"timestral-{size}",
            "cutoff": cutoff, "horizon": H, "level": scope.level,
            "scope": json.dumps({"stores": scope.stores, "dept": scope.dept, "items": scope.items}),
            "n_series": n, "seconds": seconds, "covariates": ",".join(cov_names),
            "trace_id": trace_id, "note": note,
        }]),
    )
    return {
        "run_id": run_id, "model": f"timestral-{size}", "n_series": int(n), "horizon": int(H),
        "cutoff": scope.cutoff, "seconds": round(seconds, 1), "covariates": cov_names, "sql": sql.strip(),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", default=config.BACKTEST_CUTOFF)
    ap.add_argument("--model", default="28M", choices=["5M", "28M", "123M", "209M"])
    ap.add_argument("--level", default="item_store", choices=["item_store", "dept_store"])
    ap.add_argument("--store", action="append")
    ap.add_argument("--dept")
    ap.add_argument("--no-price", action="store_true")
    ap.add_argument("--no-covariates", action="store_true", help="history only (fast, full catalog)")
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    stores = a.store or (STORES if a.level == "item_store" and not a.dept else None)
    results = []
    rid = new_run_id(a.model, a.cutoff)
    print("run_id", rid)
    # Store by store keeps memory flat on a laptop; all chunks share one run_id.
    for st in (stores or [None]):
        sc = Scope(cutoff=a.cutoff, level=a.level, stores=[st] if st else None, dept=a.dept)
        r = run(sc, size=a.model, use_price=not a.no_price, note=a.note, run_id=rid,
                use_calendar=not a.no_covariates)
        print(json.dumps({k: v for k, v in r.items() if k != "sql"}))
        results.append(r)


if __name__ == "__main__":
    main()
