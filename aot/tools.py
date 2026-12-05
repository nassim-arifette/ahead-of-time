"""Tools the agents can call. Each one is a Langfuse 'tool' observation and an agent_steps row.

Read-only SQL, Timestral forecasts, the newsvendor policy, the backtest, event history and a draft
order that only a human can approve. Nothing here reaches a real supplier.
"""
from __future__ import annotations

import json
import re
import time
import uuid
from datetime import date, datetime, timezone

import pandas as pd

from . import backtest, config, db, forecasting, policy, timemachine
from .llm import RunLog, langfuse

MAX_ROWS = 200
SAFE_SQL = re.compile(r"^\s*(WITH|SELECT|DESCRIBE|SHOW|EXPLAIN)\b", re.I)
FORBIDDEN = re.compile(r"\b(INSERT|ALTER|DROP|TRUNCATE|CREATE|DELETE|UPDATE|OPTIMIZE|RENAME|GRANT|SYSTEM|KILL|ATTACH|DETACH)\b", re.I)
# Table functions that reach outside the `aot` tables (network, files, other servers) or around the
# holdout seal (merge('aot', '^m5_hold') matches tables by regex). readonly=2 does not block them.
TABLE_FUNCS = re.compile(
    r"\b(url|urlCluster|s3|s3Cluster|gcs|azureBlobStorage|azureBlobStorageCluster|hdfs|hdfsCluster|file|"
    r"fileCluster|remote|remoteSecure|cluster|clusterAllReplicas|merge|mysql|postgresql|mongodb|redis|"
    r"sqlite|jdbc|odbc|executable|input|dictionary|deltaLake|iceberg|hudi)\s*\(", re.I)
SYSTEM_DB = re.compile(r"\b(system|information_schema|INFORMATION_SCHEMA)\s*\.", re.I)
# The m5_holdout name check is repeated here so it holds even if timemachine.rewrite changes.
HOLDOUT = re.compile(r"m5_holdout", re.I)

# Input validation for every value that ends up in SQL. LLM-supplied, so never trusted.
MODEL_SIZES = {"5M", "28M", "123M", "209M"}
LEVELS = {"item_store", "dept_store"}
STORE_RE = re.compile(r"^(CA|TX|WI)_[1-4]$")
DEPT_RE = re.compile(r"^(FOODS|HOUSEHOLD|HOBBIES)_[1-3]$")
ITEM_RE = re.compile(r"^(FOODS|HOUSEHOLD|HOBBIES)_[1-3]_\d{3}$")
RUN_ID_RE = re.compile(r"^[a-z]{2,3}-[A-Za-z0-9_.-]+$")
# One store holds about 3,050 item series; above that a live CPU run blocks the demo for minutes.
MAX_LIVE_SERIES = {"5M": 3100, "28M": 3100, "123M": 1500, "209M": 1500}
SCHEMA_HINT = """Tables in ClickHouse database `aot` (M5 Walmart data, 10 stores CA_1..4, TX_1..3, WI_1..3):
- m5_sales(item_id, dept_id, cat_id, store_id, state_id, date Date, units UInt16)  -- 59M rows, 2011-01-29..2016-05-22
- m5_calendar(date, wm_yr_wk, weekday, event_name_1, event_type_1, event_name_2, event_type_2, snap_CA, snap_TX, snap_WI)  -- through 2016-06-19
- m5_prices(store_id, item_id, wm_yr_wk, sell_price)  -- weekly shelf price
- forecasts(run_id, made_at, model, model_size, cutoff, level, store_id, item_id, target_date, horizon, quantile_levels Array, q Array, q10, q50, q90)
- prescriptions(run_id, forecast_run_id, store_id, item_id, cat_id, dept_id, order_date, protection_days, price, cost_under, cost_over, critical_ratio, demand_q50, demand_q90, demand_cr, order_up_to, policy, flags Array(String))
- orders(order_id, run_id, store_id, scope, lines, units, value_usd, summary, rationale, status, decided_by, decided_at)
- backtest_results(backtest_id, forecast_run_id, cutoff, model, metric, segment, value)
Categories: FOODS, HOUSEHOLD, HOBBIES. Departments: FOODS_1..3, HOUSEHOLD_1..2, HOBBIES_1..2."""


def _df_json(df: pd.DataFrame, limit: int = MAX_ROWS) -> dict:
    return {"rows": int(len(df)), "truncated": len(df) > limit,
            "data": json.loads(df.head(limit).to_json(orient="records", date_format="iso", default_handler=str))}


def _date(v: str, name: str) -> str:
    """Returns the ISO date, or raises ValueError on anything that is not one."""
    if not v:
        return _bad(name, v)
    s = str(v).strip()
    # Accept a date, or a datetime at midnight ("2016-05-04 00:00:00", as pandas prints it).
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}([ T]00:00(:00)?)?", s) is None:
        return _bad(name, v)
    return date.fromisoformat(s[:10]).isoformat()


def _bad(name: str, v) -> None:
    raise ValueError(f"invalid {name}: {v!r}")


def _check(v: str | None, pattern: re.Pattern, name: str) -> str | None:
    if v is not None and not pattern.match(str(v)):
        _bad(name, v)
    return v


def _check_list(vs: list[str] | None, pattern: re.Pattern, name: str) -> list[str] | None:
    if vs is not None:
        if not isinstance(vs, list):
            _bad(name, vs)
        for v in vs:
            _check(v, pattern, name)
    return vs or None


# ---------------------------------------------------------------- tool impls
SEALED_TABLES = {"m5_holdout", "holdout_opens"}


def ast_check(q: str) -> str | None:
    """Let ClickHouse parse the query and check what it really reads, whatever the spelling.

    The regexes above are a fast first filter; comments, backticks or odd spacing can slip past
    them. The parsed AST cannot: any table function, any table outside the `aot` database, the
    sealed holdout tables, or a SETTINGS clause (which could lift the time and row limits) is
    refused. Returns an error message, or None when the query is allowed."""
    try:
        raw = db.client().raw_query(f"EXPLAIN AST {q}", settings={"readonly": 2}, fmt="TabSeparatedRaw")
    except Exception as e:  # unparsable SQL is refused, not run
        return f"could not parse the query: {str(e)[:300]}"
    prev = ""
    for line in raw.decode("utf-8", "replace").splitlines():
        node = line.strip()
        # A table function is a Function node placed directly under a TableExpression.
        if node.startswith("TableFunction") or (prev == "TableExpression" and node.startswith("Function ")):
            return "table functions (url, s3, file, remote, merge, ...) are not allowed"
        if re.match(r"Function (dictGet|joinGet|dictHas)", node, re.I):
            return "dictionary and join-table lookups are not allowed"
        prev = node.split(" (")[0]
        if node == "Set" or node.startswith("Set "):
            return "SETTINGS clauses are not allowed"
        if node.startswith("TableIdentifier"):
            parts = node.split()
            name = parts[1] if len(parts) > 1 else ""
            db_name, _, table = name.rpartition(".")
            if db_name and db_name.strip("`") != config.CH_DB:
                return f"only tables of the {config.CH_DB!r} database can be read"
            if table.strip("`") in SEALED_TABLES:
                return "m5_holdout is sealed: agents cannot read it"
    return None


# A LIMIT that already ends the query: "LIMIT n", "LIMIT m, n", "LIMIT n OFFSET m", with or without
# WITH TIES. Appending a second LIMIT after any of these is a syntax error. "LIMIT n BY col" is not
# one: it limits per group, and a final LIMIT may still follow it.
FINAL_LIMIT = re.compile(r"\bLIMIT\s+\d+(?:\s*,\s*\d+|\s+OFFSET\s+\d+)?(?:\s+WITH\s+TIES)?\s*$", re.I)


def run_sql(query: str) -> dict:
    if not SAFE_SQL.match(query) or FORBIDDEN.search(query):
        return {"error": "read-only: only SELECT / WITH / DESCRIBE / SHOW / EXPLAIN are allowed"}
    if TABLE_FUNCS.search(query) or SYSTEM_DB.search(query):
        return {"error": "table functions (url, s3, file, remote, merge, ...) and system tables are not allowed"}
    if HOLDOUT.search(query):
        return {"error": "m5_holdout is sealed: agents cannot read it"}
    # The AST check reads the query as the agent wrote it. The time-machine rewrite below turns
    # m5_sales into the parameterized view m5_sales_asof(as_of=...), which ClickHouse parses as a
    # table function: checked after the rewrite, every sales query of a replay would be refused.
    # Checked before, an agent that writes m5_sales_asof(as_of='<later day>') itself is refused.
    bad = ast_check(query.strip().rstrip(";"))
    if bad:
        return {"error": bad}
    try:  # raises on the holdout; in a time-machine run, points sales/forecasts at the as-of views
        query = timemachine.rewrite(query)
    except PermissionError as e:
        return {"error": str(e)}
    q = query.strip().rstrip(";")
    if re.match(r"^\s*(WITH|SELECT)", q, re.I) and not FINAL_LIMIT.search(q):
        q = f"{q}\nLIMIT {MAX_ROWS + 1}"
    t = time.time()
    df = db.client().query_df(q, settings={"readonly": 2, "max_execution_time": 120,
                                            "max_result_rows": 100000})
    out = _df_json(df)
    out["seconds"] = round(time.time() - t, 2)
    out["sql"] = q
    return out


def calendar_events(start: str, end: str) -> dict:
    df = db.q("""SELECT date, weekday, event_name_1, event_type_1, event_name_2, event_type_2, snap_CA, snap_TX, snap_WI
                 FROM m5_calendar WHERE date BETWEEN {a:Date} AND {b:Date}
                 AND (event_name_1 IS NOT NULL OR event_name_2 IS NOT NULL OR snap_CA + snap_TX + snap_WI > 0)
                 ORDER BY date""", a=_date(start, "start"), b=_date(end, "end"))
    return _df_json(df)


def event_uplift(event_name: str, store_id: str | None = None, dept_id: str | None = None) -> dict:
    """How much did this event lift sales in past years, vs the same weekday in the 4 weeks before?"""
    _check(store_id or None, STORE_RE, "store_id")
    _check(dept_id or None, DEPT_RE, "dept_id")
    # Values go in as server-side parameters ("Mother's day" has an apostrophe); the filter text
    # itself only ever holds placeholders.
    params = {"ev": str(event_name), "st": store_id or "", "dp": dept_id or "",
              "last": min(config.M5_LAST_OBSERVED, timemachine.AS_OF.get() or config.M5_LAST_OBSERVED)}
    filt = " AND ".join(x for x in ["store_id = {st:String}" if store_id else "",
                                    "dept_id = {dp:String}" if dept_id else ""] if x) or "1"
    # dateDiff(...) IN (constants): ClickHouse needs a constant set on the right of IN.
    sql = f"""
WITH ev AS (SELECT date FROM m5_calendar WHERE event_name_1 = {{ev:String}} OR event_name_2 = {{ev:String}})
SELECT e.date AS event_date,
       sumIf(s.units, s.date = e.date) AS units_on_event_day,
       sumIf(s.units, dateDiff('day', s.date, e.date) IN (7, 14, 21, 28)) / 4 AS units_same_weekday_before,
       round(units_on_event_day / nullIf(units_same_weekday_before, 0) - 1, 3) AS uplift
FROM ev AS e
CROSS JOIN (SELECT date, sum(units) AS units FROM m5_sales WHERE {filt} GROUP BY date) AS s
WHERE s.date BETWEEN e.date - 28 AND e.date AND e.date <= {{last:Date}}
GROUP BY e.date ORDER BY e.date"""
    sql = timemachine.rewrite(sql)  # as-of view in a time-machine run
    df = db.q(sql, **params)
    out = _df_json(df)
    if len(df):
        out["median_uplift"] = float(df["uplift"].median())
    out["sql"] = sql.strip()
    return out


def forecast(cutoff: str, model_size: str = "28M", stores: list[str] | None = None,
             dept: str | None = None, items: list[str] | None = None, level: str = "item_store",
             fresh: bool = False, trace_id: str = "") -> dict:
    # Validate everything first: Scope.where() and forecasting.run build SQL from these values.
    cutoff = _date(cutoff, "cutoff")
    if model_size not in MODEL_SIZES:
        _bad("model_size", model_size)
    if level not in LEVELS:
        _bad("level", level)
    stores = _check_list(stores, STORE_RE, "store")
    dept = _check(dept or None, DEPT_RE, "dept")
    items = _check_list(items, ITEM_RE, "item")
    sc = forecasting.Scope(cutoff=cutoff, level=level, stores=stores, dept=dept, items=items)
    scope_json = json.dumps({"stores": stores, "dept": dept, "items": items})
    cached = db.q("""SELECT run_id, n_series, seconds, covariates FROM forecast_runs
                     WHERE cutoff = {c:Date} AND model = {m:String} AND level = {l:String}
                       AND scope = {s:String} ORDER BY made_at DESC LIMIT 1""",
                  c=cutoff, m=f"timestral-{model_size}", l=level, s=scope_json)
    if (fresh or not len(cached)) and level == "item_store":
        # A live run on more than about one store blocks the demo for minutes on a laptop CPU.
        n = db.client().query(f"SELECT uniqExact(store_id, item_id) FROM m5_sales_wide WHERE {sc.where()}"
                              ).result_rows[0][0]
        if n > MAX_LIVE_SERIES[model_size]:
            return {"error": f"{n} series is too many for a live Timestral-{model_size} run; narrow to one "
                             "store (and department), use 28M, or reuse a precomputed forecast run id"}
    if not fresh and len(cached):
        r = {"run_id": cached["run_id"].iloc[0], "model": f"timestral-{model_size}", "reused": True,
             "n_series": int(cached["n_series"].iloc[0]), "cutoff": cutoff,
             "seconds_when_made": float(cached["seconds"].iloc[0]),
             "covariates": cached["covariates"].iloc[0].split(","), "sql": forecasting.history_sql(sc).strip()}
    else:
        # Calendar covariates (SNAP, events) on; price off: it cost 1.6x the time for no dollar gain
        # in the backtest (fc-28M-2016-04-24-670f211d vs -c460bfc6).
        r = forecasting.run(sc, size=model_size, use_price=False, trace_id=trace_id, note="agent")
    # Small previews so the agent can talk about the numbers without pulling everything.
    daily = db.q("""SELECT target_date, round(sum(q10)) AS q10, round(sum(q50)) AS q50, round(sum(q90)) AS q90
                    FROM forecasts WHERE run_id = {rid:String} AND horizon <= 10
                    GROUP BY target_date ORDER BY target_date""", rid=r["run_id"])
    r["daily_units_next10_days"] = _df_json(daily)["data"]
    r["daily_note"] = ("units per day summed over all series of the run; summing per-series q10/q90 gives a "
                       "wider band than the true total's q10/q90")
    prev = db.q("""SELECT store_id, item_id, round(sum(q50),1) AS total_7_days_q50, round(sum(q90),1) AS total_7_days_q90
                   FROM forecasts WHERE run_id = {rid:String} AND horizon <= 7
                   GROUP BY store_id, item_id ORDER BY total_7_days_q50 DESC LIMIT 10""", rid=r["run_id"])
    r["top10_series_7_day_totals"] = _df_json(prev)["data"]
    if level != "item_store":
        r["warning"] = "dept_store runs are a summary view only: prescribe needs an item_store run"
    return r


def prescribe(forecast_run_id: str, stores: list[str] | None = None, dept: str | None = None,
              items: list[str] | None = None, rho: float = policy.DEFAULT_RHO) -> dict:
    _check(forecast_run_id, RUN_ID_RE, "forecast_run_id")
    stores = _check_list(stores, STORE_RE, "store")
    dept = _check(dept or None, DEPT_RE, "dept")
    items = _check_list(items, ITEM_RE, "item")
    r = policy.prescribe(forecast_run_id, stores=stores, dept=dept, items=items, rho=rho)
    df = r["frame"]
    df = df.assign(value=df["order_up_to"] * df["price"])
    top = df.sort_values("value", ascending=False).head(12)
    flagged = df[df["flags"].map(lambda f: any(x != "event_in_window" for x in f))] \
        .sort_values("demand_q90", ascending=False).head(8)
    cols = ["store_id", "item_id", "price", "critical_ratio", "demand_q50", "demand_q90", "demand_cr", "order_up_to", "flags"]
    s = r["summary"]
    s["top_lines_by_value"] = json.loads(top[cols].round(2).to_json(orient="records"))
    s["flagged_examples"] = json.loads(flagged[cols].round(2).to_json(orient="records"))
    s["by_store_cat"] = json.loads(
        df.groupby(["store_id", "cat_id"]).agg(
            order_up_to=("order_up_to", "sum"), at_median=("demand_q50", "sum"),
            at_q90=("demand_q90", "sum"), value_usd=("value", "sum"), lines=("item_id", "count"),
        ).round(0).reset_index().to_json(orient="records"))
    return s


def run_backtest(forecast_run_id: str, prescription_run_id: str | None = None) -> dict:
    _check(forecast_run_id, RUN_ID_RE, "forecast_run_id")
    prescription_run_id = _check(prescription_run_id or None, RUN_ID_RE, "prescription_run_id")
    return backtest.run(forecast_run_id, prescription_run_id)


def latest_backtest() -> dict:
    df = db.q("""SELECT backtest_id, forecast_run_id, cutoff, model, metric, segment, round(value, 4) AS value
                 FROM backtest_results
                 WHERE backtest_id = (SELECT argMax(backtest_id, made_at) FROM backtest_results
                                      WHERE metric IN ('total_cost_usd'))
                   AND (segment IN ('all', 'all|timestral_newsvendor', 'all|naive_last_period',
                                    'all|moving_avg_safety_stock', 'all|timestral_median'))""")
    return _df_json(df)


def draft_order(prescription_run_id: str, store_id: str, summary: str, rationale: str,
                dept: str | None = None, trace_id: str = "") -> dict:
    """Writes a PENDING order to ClickHouse. It does nothing else until a human approves it."""
    _check(prescription_run_id, RUN_ID_RE, "prescription_run_id")
    _check(store_id, STORE_RE, "store_id")
    dept = _check(dept or None, DEPT_RE, "dept")
    filt = "run_id = {rx:String} AND store_id = {st:String}"
    if dept:
        filt += " AND dept_id = {dp:String}"
    agg = db.client().query(
        f"SELECT count(), sum(order_up_to), sum(order_up_to * price) FROM prescriptions WHERE {filt}",
        parameters={"rx": prescription_run_id, "st": store_id, "dp": dept or ""}).result_rows[0]
    if not agg[0]:
        return {"error": "no prescription lines for that scope"}
    oid = f"po-{uuid.uuid4().hex[:8]}"
    db.client().insert_df("orders", pd.DataFrame([{
        "order_id": oid, "run_id": prescription_run_id, "created_at": datetime.now(timezone.utc),
        "store_id": store_id, "scope": json.dumps({"store": store_id, "dept": dept}),
        "lines": int(agg[0]), "units": int(agg[1] or 0), "value_usd": float(agg[2] or 0),
        "summary": summary, "rationale": rationale, "status": "pending_approval",
        "decided_by": "", "decided_at": None, "trace_id": trace_id,
    }]))
    return {"order_id": oid, "status": "pending_approval", "lines": int(agg[0]),
            "units": int(agg[1] or 0), "value_usd": round(float(agg[2] or 0), 2),
            "note": "Not sent. A human must approve it in the UI; approval only marks it approved in the sandbox."}


# ---------------------------------------------------------------- schemas
def fn(name, description, props, required=()):
    return {"type": "function", "function": {"name": name, "description": description,
            "parameters": {"type": "object", "properties": props, "required": list(required)}}}


STR_LIST = {"type": "array", "items": {"type": "string"}}
SCHEMAS = {
    "run_sql": fn("run_sql", "Run one read-only ClickHouse SQL query (SELECT/WITH). Aggregate in SQL; at most 200 rows come back. " + SCHEMA_HINT,
                  {"query": {"type": "string"}}, ["query"]),
    "calendar_events": fn("calendar_events", "Events (sporting, cultural, religious, national) and SNAP food-stamp days between two dates.",
                          {"start": {"type": "string", "description": "YYYY-MM-DD"}, "end": {"type": "string"}}, ["start", "end"]),
    "event_uplift": fn("event_uplift", "Past sales lift for a named calendar event (e.g. 'SuperBowl', 'Mother's day', 'NBAFinalsStart') vs the same weekday in the 4 prior weeks, optionally for one store and department.",
                       {"event_name": {"type": "string"}, "store_id": {"type": "string"}, "dept_id": {"type": "string"}}, ["event_name"]),
    "forecast": fn("forecast", "Run Timestral on series pulled from ClickHouse by SQL, write every quantile to the forecasts table, and return the run id. 28M is fast for whole stores; 209M is the most accurate, for one store+department at most.",
                   {"cutoff": {"type": "string", "description": "last observed day, YYYY-MM-DD"},
                    "model_size": {"type": "string", "enum": ["5M", "28M", "123M", "209M"]},
                    "stores": STR_LIST, "dept": {"type": "string"}, "items": STR_LIST,
                    "level": {"type": "string", "enum": ["item_store", "dept_store"], "description": "item_store (default) is what prescribe needs; dept_store is a summary view only"},
                    "fresh": {"type": "boolean", "description": "re-run even if the same forecast exists; leave false unless the user asks for a new run"}},
                   ["cutoff"]),
    "prescribe": fn("prescribe", "Turn a forecast run into order-up-to levels with the newsvendor rule: stock to the Cu/(Cu+Co) quantile of demand over lead time (3d) + review period (7d). Returns totals at the median, the q90 and the recommended level, by store and category, plus flagged lines.",
                    {"forecast_run_id": {"type": "string"}, "stores": STR_LIST, "dept": {"type": "string"},
                     "items": STR_LIST, "rho": {"type": "number", "description": "day-to-day demand correlation, default 0.3"}},
                    ["forecast_run_id"]),
    "run_backtest": fn("run_backtest", "Score a forecast run (and optionally a prescription run) against actual sales, in SQL: quantile loss, coverage, and dollars lost per ordering policy vs baselines.",
                       {"forecast_run_id": {"type": "string"}, "prescription_run_id": {"type": "string"}}, ["forecast_run_id"]),
    "latest_backtest": fn("latest_backtest", "Headline numbers of the most recent backtest (cost per policy, accuracy).", {}),
    "draft_order": fn("draft_order", "Write a PENDING purchase order for one store (optionally one department) from a prescription run. It is not sent: a human approves it in the UI.",
                      {"prescription_run_id": {"type": "string"}, "store_id": {"type": "string"}, "dept": {"type": "string"},
                       "summary": {"type": "string", "description": "one sentence with quantities and the range"},
                       "rationale": {"type": "string"}}, ["prescription_run_id", "store_id", "summary", "rationale"]),
}
IMPLS = {"run_sql": run_sql, "calendar_events": calendar_events, "event_uplift": event_uplift,
         "forecast": forecast, "prescribe": prescribe, "run_backtest": run_backtest,
         "latest_backtest": latest_backtest, "draft_order": draft_order}
TRACE_AWARE = {"forecast", "draft_order"}


def _cutoff_of(sql: str, run_id: str) -> str | None:
    df = db.q(sql, rid=run_id)
    v = df.iloc[0, 0] if len(df) else None
    return None if v is None or pd.isna(v) else str(v)[:10]


def asof_guard(name: str, args: dict, as_of: str | None) -> str | None:
    """In a time-machine run, the reason this call is refused, or None if it may run.

    run_sql and event_uplift are already rewritten to the as-of views. The other tools take ids
    and dates from the model, so they are checked here: nothing made from data after as_of."""
    if not as_of:
        return None
    if name in ("run_backtest", "latest_backtest"):
        return f"time machine (as of {as_of}): backtests score against sales that have not happened yet"
    if name == "forecast" and _date(args.get("cutoff"), "cutoff") > as_of:
        return f"time machine: the last observed day is {as_of}; use cutoff {as_of} or earlier"
    if name == "prescribe":
        rid = _check(args.get("forecast_run_id"), RUN_ID_RE, "forecast_run_id")
        cut = _cutoff_of("SELECT max(cutoff) FROM forecasts WHERE run_id = {rid:String}", rid)
        if cut and cut > as_of:
            return f"time machine: forecast run {rid} was made from data up to {cut}, after {as_of}"
    if name == "draft_order":
        rid = _check(args.get("prescription_run_id"), RUN_ID_RE, "prescription_run_id")
        cut = _cutoff_of("SELECT max(order_date) FROM prescriptions WHERE run_id = {rid:String}", rid)
        if cut and cut > as_of:
            return f"time machine: prescription run {rid} is dated {cut}, after {as_of}"
    return None


def call(name: str, args: dict, agent: str, log: RunLog) -> dict:
    with langfuse.start_as_current_observation(name=f"tool.{name}", as_type="tool", input=args) as obs:
        t = time.time()
        try:
            refused = asof_guard(name, args, timemachine.AS_OF.get())
            if refused:
                raise PermissionError(refused)
            if name in TRACE_AWARE:
                args = {**args, "trace_id": langfuse.get_current_trace_id() or ""}
            out = IMPLS[name](**args)
        except Exception as e:  # tools report errors to the agent instead of crashing the run
            out = {"error": f"{type(e).__name__}: {e}"}
        dt = time.time() - t
        obs.update(output=out, metadata={"seconds": round(dt, 2)})
    log.add(agent, "tool", name, input={k: v for k, v in args.items() if k != "trace_id"}, output=out, latency=dt)
    return out
