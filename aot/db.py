"""ClickHouse client and schema. Every table the project writes to is declared here."""
from __future__ import annotations

import threading

import clickhouse_connect

from . import config

_client = None
_client_lock = threading.Lock()


def _new_client(database: str | None):
    # The client is shared by FastAPI's threadpool and the agent threads.
    # clickhouse-connect gives a sync client one session_id by default, and
    # ClickHouse rejects concurrent queries in one session (SESSION_IS_LOCKED).
    # We use no session state (temp tables, SET), so sessions are turned off.
    return clickhouse_connect.get_client(
        host=config.CH_HOST,
        port=config.CH_PORT,
        username=config.CH_USER,
        password=config.CH_PASSWORD,
        secure=config.CH_SECURE,
        database=database or "default",
        connect_timeout=30,
        send_receive_timeout=1800,
        settings={"max_execution_time": 1800},
        autogenerate_session_id=False,
    )


def client(database: str | None = config.CH_DB):
    global _client
    if database != config.CH_DB:
        return _new_client(database)
    if _client is None:
        with _client_lock:
            if _client is None:
                _client = _new_client(database)
    return _client


DDL = [
    # ---- raw M5 -----------------------------------------------------------
    """CREATE TABLE IF NOT EXISTS m5_sales_wide (
        id String, item_id LowCardinality(String), dept_id LowCardinality(String),
        cat_id LowCardinality(String), store_id LowCardinality(String),
        state_id LowCardinality(String), units Array(UInt16)
    ) ENGINE = MergeTree ORDER BY (store_id, item_id)""",
    """CREATE TABLE IF NOT EXISTS m5_sales (
        item_id LowCardinality(String), dept_id LowCardinality(String),
        cat_id LowCardinality(String), store_id LowCardinality(String),
        state_id LowCardinality(String), date Date, units UInt16
    ) ENGINE = MergeTree ORDER BY (store_id, item_id, date)""",
    """CREATE TABLE IF NOT EXISTS m5_calendar (
        date Date, wm_yr_wk UInt32, weekday LowCardinality(String),
        event_name_1 Nullable(String), event_type_1 Nullable(String),
        event_name_2 Nullable(String), event_type_2 Nullable(String),
        snap_CA UInt8, snap_TX UInt8, snap_WI UInt8
    ) ENGINE = MergeTree ORDER BY date""",
    """CREATE TABLE IF NOT EXISTS m5_prices (
        store_id LowCardinality(String), item_id LowCardinality(String),
        wm_yr_wk UInt32, sell_price Float32
    ) ENGINE = MergeTree ORDER BY (store_id, item_id, wm_yr_wk)""",
    # ---- forecasts: one row per series per future day ----------------------
    """CREATE TABLE IF NOT EXISTS forecasts (
        run_id String, made_at DateTime64(3), model LowCardinality(String),
        model_size LowCardinality(String), cutoff Date,
        level LowCardinality(String), store_id LowCardinality(String),
        item_id String, target_date Date, horizon UInt8,
        quantile_levels Array(Float32), q Array(Float32),
        q10 Float32, q50 Float32, q90 Float32
    ) ENGINE = MergeTree ORDER BY (run_id, store_id, item_id, target_date)""",
    """CREATE TABLE IF NOT EXISTS forecast_runs (
        run_id String, made_at DateTime64(3), model LowCardinality(String),
        cutoff Date, horizon UInt8, level LowCardinality(String),
        scope String, n_series UInt32, seconds Float32, covariates String,
        trace_id String, note String
    ) ENGINE = MergeTree ORDER BY made_at""",
    # ---- prescriptions: order-up-to levels and the draft orders -----------
    """CREATE TABLE IF NOT EXISTS prescriptions (
        run_id String, forecast_run_id String, made_at DateTime64(3),
        store_id LowCardinality(String), item_id String,
        cat_id LowCardinality(String), dept_id LowCardinality(String),
        order_date Date, protection_days UInt8, price Float32,
        cost_under Float32, cost_over Float32, critical_ratio Float32,
        demand_q50 Float32, demand_q90 Float32, demand_cr Float32,
        order_up_to UInt32, policy LowCardinality(String), flags Array(String)
    ) ENGINE = MergeTree ORDER BY (run_id, store_id, item_id)""",
    """CREATE TABLE IF NOT EXISTS orders (
        order_id String, run_id String, created_at DateTime64(3),
        store_id LowCardinality(String), scope String, lines UInt32,
        units UInt32, value_usd Float32, summary String, rationale String,
        status LowCardinality(String), decided_by String,
        decided_at Nullable(DateTime64(3)), trace_id String
    ) ENGINE = ReplacingMergeTree(created_at) ORDER BY order_id""",
    # ---- evaluation --------------------------------------------------------
    """CREATE TABLE IF NOT EXISTS backtest_results (
        backtest_id String, made_at DateTime64(3), forecast_run_id String,
        cutoff Date, model LowCardinality(String), level LowCardinality(String),
        metric LowCardinality(String), segment String, value Float64
    ) ENGINE = MergeTree ORDER BY (backtest_id, metric, segment)""",
    # ---- agents: every run and every step, mirrored next to Langfuse ------
    """CREATE TABLE IF NOT EXISTS agent_runs (
        run_id String, started_at DateTime64(3), finished_at DateTime64(3),
        question String, plan String, answer String, status LowCardinality(String),
        trace_id String, trace_url String, cost_usd Float64,
        input_tokens UInt32, output_tokens UInt32, latency_s Float32
    ) ENGINE = MergeTree ORDER BY started_at""",
    """CREATE TABLE IF NOT EXISTS agent_steps (
        run_id String, step UInt16, ts DateTime64(3), agent LowCardinality(String),
        kind LowCardinality(String), name String, input String, output String,
        model String, input_tokens UInt32, output_tokens UInt32,
        cost_usd Float64, latency_s Float32
    ) ENGINE = MergeTree ORDER BY (run_id, step)""",
    # ---- LLM observability exported from Langfuse (track 5) ---------------
    """CREATE TABLE IF NOT EXISTS llm_observations (
        id String, trace_id String, trace_name String, name String,
        type LowCardinality(String), model String, start_time DateTime64(3),
        latency_s Float32, input_tokens UInt32, output_tokens UInt32,
        cost_usd Float64, agent LowCardinality(String)
    ) ENGINE = ReplacingMergeTree ORDER BY (start_time, id)""",
    # ---- eval scores per agent run and per backtest (also in aot/evals.py) --
    """CREATE TABLE IF NOT EXISTS eval_scores (
        run_id String, trace_id String, ts DateTime64(3), name LowCardinality(String),
        value Float64, comment String
    ) ENGINE = MergeTree ORDER BY (name, ts)""",
]


def init_schema() -> None:
    root = client(database=None)
    root.command(f"CREATE DATABASE IF NOT EXISTS {config.CH_DB}")
    c = client()
    for ddl in DDL:
        c.command(ddl)


def q(sql: str, **params):
    """Query to a DataFrame."""
    return client().query_df(sql, parameters=params or None)


if __name__ == "__main__":
    init_schema()
    print(client().query("SELECT version()").result_rows[0][0], "schema ready in", config.CH_DB)
