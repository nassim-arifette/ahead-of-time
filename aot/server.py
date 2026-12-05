"""Demo UI backend. One FastAPI app: the JSON API under /api and the static page from web/.

    uv run uvicorn aot.server:app --port 8000

The page follows the 5-step demo order: trigger -> plan -> live steps -> decision -> trace.
Every id or name that reaches SQL is checked against a regex first, and the SQL uses
ClickHouse server-side parameters ({name:Type}) on top of that.
"""
from __future__ import annotations

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import agents, config, db

WEB_DIR = config.ROOT / "web"

STORES = ["CA_1", "CA_2", "CA_3", "CA_4", "TX_1", "TX_2", "TX_3", "WI_1", "WI_2", "WI_3"]
DEPTS = ["FOODS_1", "FOODS_2", "FOODS_3", "HOUSEHOLD_1", "HOUSEHOLD_2", "HOBBIES_1", "HOBBIES_2"]

# Run ids look like run-1a2b3c4d, rx-..., fc-28M-2016-04-24-..., po-..., bt-...
# (two or three lowercase letters, a dash, then a restricted alphabet).
ID_RE = re.compile(r"^[a-z]{2,3}-[A-Za-z0-9_.-]{1,80}$")
STORE_RE = re.compile(r"^(CA|TX|WI)_[1-4]$")
DEPT_RE = re.compile(r"^(FOODS|HOUSEHOLD|HOBBIES)_[1-3]$")
ITEM_RE = re.compile(r"^(FOODS|HOUSEHOLD|HOBBIES)_[1-3]_[0-9]{3}$")
RX_IN_TEXT = re.compile(r"\brx-[0-9a-f]{8}\b")
FC_IN_TEXT = re.compile(r"\bfc-[A-Za-z0-9]+-\d{4}-\d{2}-\d{2}-[0-9a-f]{8}\b")
PO_IN_TEXT = re.compile(r"\bpo-[0-9a-f]{8}\b")

HISTORY_DAYS = 56

app = FastAPI(title="Ahead of Time: inventory desk")


# ------------------------------------------------------------------ validation helpers
def check(value: str | None, pattern: re.Pattern, what: str) -> str:
    """Return value if it matches pattern, else raise 422. Keeps anything odd away from SQL."""
    if value is None or not pattern.match(value):
        raise HTTPException(status_code=422, detail=f"invalid {what}")
    return value


def ch_error(e: Exception) -> HTTPException:
    # Only the exception type: messages from the driver can carry the host or user name.
    return HTTPException(status_code=503, detail=f"ClickHouse unavailable or query failed ({type(e).__name__})")


def records(df: pd.DataFrame) -> list[dict]:
    """DataFrame -> JSON-safe list of dicts (dates as ISO strings, NaN as null)."""
    if df is None or df.empty:
        return []
    return json.loads(df.to_json(orient="records", date_format="iso", default_handler=str))


def query(sql: str, **params) -> pd.DataFrame:
    """db.q with errors turned into HTTP 503."""
    try:
        return db.q(sql, **params)
    except HTTPException:
        raise
    except Exception as e:
        raise ch_error(e) from e


def insert_df(table: str, df: pd.DataFrame) -> None:
    try:
        db.client().insert_df(table, df)
    except Exception as e:
        raise ch_error(e) from e


# ------------------------------------------------------------------ pure helpers (unit-tested)
def run_ids_in_steps(steps: list[dict]) -> dict:
    """The latest prescription / forecast run ids and all order ids mentioned in the steps' outputs.

    Outputs are JSON strings truncated at 20k chars, so a regex over the raw text is more robust
    than parsing. Later steps win."""
    rx = fc = None
    orders: list[str] = []
    for s in steps:
        txt = f"{s.get('output') or ''}"
        for m in RX_IN_TEXT.findall(txt):
            rx = m
        for m in FC_IN_TEXT.findall(txt):
            fc = m
        if s.get("name") == "draft_order":
            for m in PO_IN_TEXT.findall(txt):
                if m not in orders:
                    orders.append(m)
    return {"rx_run_id": rx, "forecast_run_id": fc, "order_ids": orders}


def pivot_backtest(df: pd.DataFrame) -> dict:
    """Long backtest_results rows (metric, segment, value) -> forecast metrics per segment,
    policy cost table, and the headline: dollars lost per policy and the saving."""
    if df.empty:
        return {"backtest_id": None, "forecast_metrics": [], "policy_costs": [], "headline": None}
    meta = df.iloc[0]
    fm: dict[str, dict] = {}
    pc: dict[tuple, dict] = {}
    for r in df.itertuples():
        seg = str(r.segment)
        if "|" in seg:
            s, pol = seg.split("|", 1)
            pc.setdefault((s, pol), {"segment": s, "policy": pol})[r.metric] = float(r.value)
        else:
            fm.setdefault(seg, {"segment": seg})[r.metric] = float(r.value)
    forecast_metrics = sorted(fm.values(), key=lambda d: (d["segment"] != "all", d["segment"]))
    policy_costs = sorted(pc.values(), key=lambda d: (d["segment"] != "all", d["segment"],
                                                      d.get("total_cost_usd", float("inf"))))
    headline = None
    overall = {d["policy"]: d for d in policy_costs if d["segment"] == "all" and "total_cost_usd" in d}
    if "timestral_newsvendor" in overall:
        ours = overall["timestral_newsvendor"]["total_cost_usd"]
        baselines = {p: d["total_cost_usd"] for p, d in overall.items()
                     if p not in ("timestral_newsvendor", "timestral_median")}
        headline = {"newsvendor_cost_usd": ours,
                    "costs_usd": {p: d["total_cost_usd"] for p, d in overall.items()}}
        if baselines:
            best = min(baselines, key=baselines.get)
            saving = baselines[best] - ours
            headline.update(best_baseline=best, best_baseline_cost_usd=baselines[best],
                            saving_usd=saving,
                            saving_pct=(saving / baselines[best]) if baselines[best] else None)
    cov = fm.get("all", {}).get("coverage_80")
    if headline is None and cov is not None:
        headline = {}
    if headline is not None:
        headline["coverage_80"] = cov
        headline["coverage_nominal"] = 0.80
    return {"backtest_id": str(meta["backtest_id"]), "forecast_run_id": str(meta["forecast_run_id"]),
            "cutoff": str(meta["cutoff"])[:10], "model": str(meta["model"]),
            "made_at": str(meta["made_at"]), "forecast_metrics": forecast_metrics,
            "policy_costs": policy_costs, "headline": headline}


def decided_order_row(current: dict, status: str, by: str, now: datetime) -> dict:
    """The new row version for a human decision. `orders` is a ReplacingMergeTree whose version
    column is created_at, so the new row must carry a later created_at to win under FINAL."""
    row = dict(current)
    row.update(status=status, decided_by=by, decided_at=now, created_at=now)
    return row


# ------------------------------------------------------------------ request bodies
class AskBody(BaseModel):
    question: str = Field(min_length=3, max_length=4000)


class WeeklyBody(BaseModel):
    store: str = "CA_3"
    dept: str = "FOODS_3"


class ReplyBody(BaseModel):
    answer: str = Field(min_length=1, max_length=4000)


# ------------------------------------------------------------------ trigger and runs
@app.get("/api/meta")
def meta() -> dict:
    return {"stores": STORES, "depts": DEPTS, "default_store": "CA_3", "default_dept": "FOODS_3",
            "last_observed": config.M5_LAST_OBSERVED, "backtest_cutoff": config.BACKTEST_CUTOFF}


def _state_out(state: dict) -> dict:
    out = agents.public_state(state)
    out.update(run_ids_in_steps(out["steps"]))
    out["trigger"] = state.get("trigger")
    return out


@app.post("/api/ask")
def ask(body: AskBody) -> dict:
    return _state_out(agents.start(body.question.strip(), trigger="question"))


@app.post("/api/weekly")
def weekly(body: WeeklyBody) -> dict:
    store = check(body.store, STORE_RE, "store")
    dept = check(body.dept, DEPT_RE, "dept")
    try:
        question = agents.weekly_trigger(store, dept)  # reads the calendar from ClickHouse
    except Exception as e:
        raise ch_error(e) from e
    return _state_out(agents.start(question, trigger="weekly"))


@app.get("/api/runs")
def runs(limit: int = Query(20, ge=1, le=200)) -> dict:
    """Recent agent runs: live ones from memory first, then the history in ClickHouse."""
    live = [{"run_id": s["run_id"], "question": s["question"], "status": s["status"],
             "started_at": s["started_at"].isoformat(), "cost_usd": round(s["log"].cost, 5),
             "source": "memory"} for s in sorted(agents.RUNS.values(), key=lambda s: s["t0"], reverse=True)]
    stored, error = [], None
    try:
        df = db.q("""SELECT run_id, argMax(question, finished_at) AS question,
                            argMax(status, finished_at) AS status, min(started_at) AS started_at,
                            max(finished_at) AS finished_at, argMax(cost_usd, finished_at) AS cost_usd,
                            argMax(trace_url, finished_at) AS trace_url
                     FROM agent_runs GROUP BY run_id ORDER BY started_at DESC LIMIT {n:UInt32}""", n=limit)
        seen = {r["run_id"] for r in live}
        stored = [dict(r, source="clickhouse") for r in records(df) if r["run_id"] not in seen]
    except Exception as e:
        error = f"ClickHouse unavailable ({type(e).__name__})"
    return {"runs": (live + stored)[:limit], "error": error}


@app.get("/api/runs/{run_id}")
def run_state(run_id: str) -> dict:
    check(run_id, ID_RE, "run id")
    if run_id in agents.RUNS:
        return _state_out(agents.RUNS[run_id])
    # Not in memory (server restarted): rebuild the same shape from ClickHouse.
    r = query("""SELECT * FROM agent_runs WHERE run_id = {rid:String}
                 ORDER BY finished_at DESC LIMIT 1""", rid=run_id)
    if r.empty:
        raise HTTPException(status_code=404, detail="run not found")
    row = records(r)[0]
    steps = records(query("SELECT * FROM agent_steps WHERE run_id = {rid:String} ORDER BY step",
                          rid=run_id))
    try:
        plan = json.loads(row.get("plan") or "null")
    except json.JSONDecodeError:
        plan = {"raw": row.get("plan")}
    out = {"run_id": run_id, "question": row["question"], "status": row["status"], "plan": plan,
           "answer": row["answer"], "question_to_human": None, "trace_id": row["trace_id"],
           "trace_url": row["trace_url"] or None, "scores": None, "cost_usd": row["cost_usd"],
           "tokens": {"input": row["input_tokens"], "output": row["output_tokens"]},
           "elapsed_s": row["latency_s"], "steps": steps, "trigger": None, "from_history": True}
    out.update(run_ids_in_steps(steps))
    return out


@app.post("/api/runs/{run_id}/reply")
def run_reply(run_id: str, body: ReplyBody) -> dict:
    check(run_id, ID_RE, "run id")
    if run_id not in agents.RUNS:
        raise HTTPException(status_code=404, detail="run not live in this server")
    try:
        state = agents.reply(run_id, body.answer.strip())
    except ValueError as e:
        raise HTTPException(status_code=409, detail=str(e)) from e
    return _state_out(state)


# ------------------------------------------------------------------ decision
@app.get("/api/prescriptions/{rx_run_id}")
def prescription(rx_run_id: str) -> dict:
    check(rx_run_id, ID_RE, "prescription run id")
    by = query("""
        SELECT store_id, cat_id, count() AS lines,
               round(sum(demand_q50)) AS units_median, round(sum(demand_q90)) AS units_q90,
               sum(order_up_to) AS units_order_up_to,
               round(sum(demand_q50 * price), 2) AS value_usd_median,
               round(sum(order_up_to * price), 2) AS value_usd,
               round(avg(critical_ratio), 3) AS critical_ratio,
               countIf(length(arrayFilter(f -> f != 'event_in_window', flags)) > 0) AS flagged_lines
        FROM prescriptions WHERE run_id = {rx:String}
        GROUP BY store_id, cat_id ORDER BY store_id, cat_id""", rx=rx_run_id)
    if by.empty:
        raise HTTPException(status_code=404, detail="prescription run not found")
    head = records(query("""
        SELECT any(forecast_run_id) AS forecast_run_id, any(order_date) AS order_date,
               any(protection_days) AS protection_days, any(policy) AS policy
        FROM prescriptions WHERE run_id = {rx:String}""", rx=rx_run_id))[0]
    # candidates for the chart: the biggest lines by value
    top = query("""
        SELECT store_id, item_id, cat_id, round(demand_q50, 1) AS units_median,
               round(demand_q90, 1) AS units_q90, order_up_to, round(order_up_to * price, 2) AS value_usd,
               flags
        FROM prescriptions WHERE run_id = {rx:String}
        ORDER BY order_up_to * price DESC LIMIT 25""", rx=rx_run_id)
    rows = records(by)
    totals = {k: round(sum(r[k] or 0 for r in rows), 2)
              for k in ["lines", "units_median", "units_q90", "units_order_up_to", "value_usd_median", "value_usd"]}
    return {"rx_run_id": rx_run_id, **head, "by_store_cat": rows, "totals": totals, "top_items": records(top)}


@app.get("/api/series")
def series(forecast_run_id: str, store_id: str, item_id: str) -> dict:
    """History of the last 56 days before the cutoff, the forecast band, and actuals after the
    cutoff when they exist (backtest runs), for one item in one store."""
    check(forecast_run_id, ID_RE, "forecast run id")
    check(store_id, STORE_RE, "store")
    check(item_id, ITEM_RE, "item")
    fc = query("""
        SELECT target_date AS date, horizon, q10, q50, q90, cutoff, model
        FROM forecasts
        WHERE run_id = {fc:String} AND store_id = {s:String} AND item_id = {i:String}
        ORDER BY target_date""", fc=forecast_run_id, s=store_id, i=item_id)
    if fc.empty:
        raise HTTPException(status_code=404, detail="no forecast for that item")
    cutoff = str(fc["cutoff"].iloc[0])[:10]
    end = str(fc["date"].max())[:10]
    hist = query("""
        SELECT date, units FROM m5_sales
        WHERE store_id = {s:String} AND item_id = {i:String}
          AND date > toDate({c:String}) - {n:UInt16} AND date <= toDate({e:String})
        ORDER BY date""", s=store_id, i=item_id, c=cutoff, n=HISTORY_DAYS, e=end)
    rows = records(hist.assign(date=hist["date"].astype(str).str[:10])) if not hist.empty else []
    history = [r for r in rows if r["date"] <= cutoff]
    actuals = [r for r in rows if r["date"] > cutoff]
    return {"forecast_run_id": forecast_run_id, "store_id": store_id, "item_id": item_id,
            "cutoff": cutoff, "model": str(fc["model"].iloc[0]), "history": history,
            "actuals_after_cutoff": actuals,
            "forecast": records(fc[["date", "horizon", "q10", "q50", "q90"]].assign(
                date=fc["date"].astype(str).str[:10]))}


ORDER_COLS = ["order_id", "run_id", "created_at", "store_id", "scope", "lines", "units", "value_usd",
              "summary", "rationale", "status", "decided_by", "decided_at", "trace_id"]


@app.get("/api/orders")
def orders(status: str | None = None, limit: int = Query(50, ge=1, le=500)) -> dict:
    if status is not None and not re.match(r"^[a-z_]{1,40}$", status):
        raise HTTPException(status_code=422, detail="invalid status")
    where = "WHERE status = {st:String}" if status else ""
    df = query(f"SELECT {', '.join(ORDER_COLS)} FROM orders FINAL {where} "
               "ORDER BY created_at DESC LIMIT {n:UInt32}", n=limit, **({"st": status} if status else {}))
    return {"orders": records(df)}


def _decide(order_id: str, status: str) -> dict:
    check(order_id, ID_RE, "order id")
    cur = query(f"SELECT {', '.join(ORDER_COLS)} FROM orders FINAL WHERE order_id = {{oid:String}}",
                oid=order_id)
    if cur.empty:
        raise HTTPException(status_code=404, detail="order not found")
    current = cur.iloc[0].to_dict()
    if current["status"] != "pending_approval":
        raise HTTPException(status_code=409, detail=f"order is already {current['status']}")
    row = decided_order_row(current, status, "human-ui", datetime.now(timezone.utc))
    insert_df("orders", pd.DataFrame([row])[ORDER_COLS])
    # The human decision is also an evaluation signal: score the trace that drafted the order.
    if current.get("trace_id"):
        try:
            from .llm import langfuse
            langfuse.create_score(name="human_approval", value=1.0 if status == "approved" else 0.0,
                                  trace_id=current["trace_id"], data_type="NUMERIC",
                                  comment=f"{order_id} {status} by human-ui")
            langfuse.flush()
        except Exception as e:  # observability must never block the decision
            print("langfuse score failed:", type(e).__name__)
    return {"order_id": order_id, "status": status, "decided_by": "human-ui",
            "decided_at": row["decided_at"].isoformat(),
            "note": "Sandbox only: the order is marked, nothing is sent to a supplier."}


@app.post("/api/orders/{order_id}/approve")
def approve(order_id: str) -> dict:
    return _decide(order_id, "approved")


@app.post("/api/orders/{order_id}/reject")
def reject(order_id: str) -> dict:
    return _decide(order_id, "rejected")


# ------------------------------------------------------------------ side panels
@app.get("/api/backtest/latest")
def backtest_latest(backtest_id: str | None = None) -> dict:
    """The newest backtest that priced the ordering policies (falls back to the newest one)."""
    if backtest_id:
        check(backtest_id, ID_RE, "backtest id")
        bid = backtest_id
    else:
        ids = query("""SELECT argMaxIf(backtest_id, made_at, metric = 'total_cost_usd') AS with_cost,
                              argMax(backtest_id, made_at) AS newest FROM backtest_results""")
        bid = (ids["with_cost"].iloc[0] or ids["newest"].iloc[0]) if not ids.empty else ""
        if not bid:
            raise HTTPException(status_code=404, detail="no backtest yet: run python -m aot.backtest")
    df = query("""SELECT backtest_id, made_at, forecast_run_id, cutoff, model, metric, segment, value
                  FROM backtest_results WHERE backtest_id = {b:String}""", b=bid)
    if df.empty:
        raise HTTPException(status_code=404, detail="backtest not found")
    return pivot_backtest(df)


@app.get("/api/budget")
def budget() -> dict:
    try:
        from . import budget as budget_mod  # written by another builder; may not exist yet
    except ImportError as e:
        raise HTTPException(status_code=503, detail=f"budget module not available yet ({e.name})") from e
    try:
        out = budget_mod.summary()
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"budget summary failed ({type(e).__name__})") from e
    if isinstance(out, dict) and out.get("status") == "error":
        # summary() puts the raw exception text in "error"; keep only its type (it can name the host).
        kind = str(out.get("error", "")).split(":", 1)[0][:60]
        raise HTTPException(status_code=503, detail=f"budget summary failed ({kind})")
    return out


# ------------------------------------------------------------------ health
_pool = ThreadPoolExecutor(max_workers=4)


def _timed(fn, timeout: float = 6.0) -> dict:
    t = time.time()
    try:
        detail = _pool.submit(fn).result(timeout=timeout)
        return {"ok": True, "detail": detail, "seconds": round(time.time() - t, 2)}
    except FutureTimeout:
        return {"ok": False, "detail": f"timeout after {timeout}s", "seconds": timeout}
    except Exception as e:  # type only: never echo connection strings or keys
        return {"ok": False, "detail": type(e).__name__, "seconds": round(time.time() - t, 2)}


def _ch_ping() -> str:
    return f"ClickHouse {db.client().query('SELECT version()').result_rows[0][0]}"


def _lf_ping() -> str:
    from .llm import langfuse
    if not langfuse.auth_check():
        raise RuntimeError("auth failed")
    return "auth ok"


@app.get("/api/health")
def health() -> dict:
    import os
    return {
        "clickhouse": _timed(_ch_ping),
        "langfuse": _timed(_lf_ping),
        # presence only, never the values
        "configured": {"mistral_key": bool(config.MISTRAL_API_KEY),
                       "langfuse_keys": bool(os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY")),
                       "clickhouse_password": bool(config.CH_PASSWORD)},
        "models": {"orchestrator": config.MODEL_ORCHESTRATOR, "subagent": config.MODEL_SUBAGENT,
                   "critic": config.MODEL_CRITIC},
        "live_runs": len(agents.RUNS),
    }


# ------------------------------------------------------------------ static page (last, so /api wins)
if Path(WEB_DIR).is_dir():
    app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")
