"""Track 5, agents watching agents: what does the agent team cost, what will it cost, what should change.

    export     Langfuse observations (v2 API) -> ClickHouse llm_observations
               (fallback: rebuilt from ClickHouse agent_steps when Langfuse is not reachable)
    series     per-agent cost / token series per 10-minute bucket, regular thanks to WITH FILL
    forecast   Timestral forecasts the next buckets of spend per agent and in total -> budget_forecasts
    prescribe  deterministic rules on the forecast: budget check, model switch, cap, caching.
               Every recommendation needs a human approval; nothing is applied here.
    loadgen    synthetic questions (tag "synthetic") so the series have volume

    uv run python -m aot.budget export
    uv run python -m aot.budget forecast
    uv run python -m aot.budget prescribe --budget 5
    uv run python -m aot.budget loadgen 20
    uv run python -m aot.budget summary
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from . import db
from .llm import PRICES

BUCKET_MINUTES = 10
MIN_POINTS = 8                 # fewer buckets than this: we say so instead of forecasting
TOTAL = "total"                # series key for the whole team
SOURCE_PREFIX_CH = "ch:"       # ids of rows rebuilt from agent_steps start with this

# Jobs that only call tools and copy numbers: a Small model is enough for them.
MECHANICAL = {"data_agent", "forecast_agent", "planner", "drafter"}
# The orchestrator plans (judgment) and then delegates (mechanical turns).
PARTLY_MECHANICAL = {"orchestrator"}
SHARE_THRESHOLD = 0.40
SMALL_MODEL = "mistral-small-latest"

BUDGET_DDL = """CREATE TABLE IF NOT EXISTS budget_forecasts (
    made_at DateTime64(3), agent LowCardinality(String), bucket_start DateTime,
    horizon UInt16, q10 Float64, q50 Float64, q90 Float64, model LowCardinality(String)
) ENGINE = MergeTree ORDER BY (made_at, agent, bucket_start)"""

OBS_COLUMNS = ["id", "trace_id", "trace_name", "name", "type", "model", "start_time",
               "latency_s", "input_tokens", "output_tokens", "cost_usd", "agent"]


def ensure_schema() -> None:
    db.client().command(BUDGET_DDL)


# ---------------------------------------------------------------------------
# (a) export Langfuse -> ClickHouse
# ---------------------------------------------------------------------------

def agent_from_name(name: str | None) -> str:
    """'critic.llm' -> 'critic'; names without '.llm' are returned as they are."""
    name = name or ""
    return name.split(".llm")[0] if ".llm" in name else name


def obs_to_row(o, parent_agents: dict[str, str] | None = None) -> list:
    """One Langfuse ObservationV2 -> one llm_observations row (column order = OBS_COLUMNS)."""
    usage = o.usage_details or {}
    tin = int(usage.get("input", usage.get("prompt_tokens", 0)) or 0)
    tout = int(usage.get("output", usage.get("completion_tokens", 0)) or 0)
    cost = o.total_cost
    if cost is None:
        cost = sum(float(v or 0) for k, v in (o.cost_details or {}).items() if k != "total")
    otype = str(getattr(o.type, "value", o.type) or "")
    if otype == "TOOL":
        # a tool belongs to the sub-agent that called it (its parent AGENT observation)
        agent = (parent_agents or {}).get(o.parent_observation_id or "", "tool")
    else:
        agent = agent_from_name(o.name)
    start = o.start_time
    if start is not None and start.tzinfo is None:
        start = start.replace(tzinfo=timezone.utc)
    return [o.id, o.trace_id or "", o.trace_name or "", o.name or "", otype, o.model or "",
            start, float(o.latency or 0.0), tin, tout, float(cost or 0.0), agent]


def _langfuse_configured() -> bool:
    # config.py already loaded .env into the environment; we only check presence.
    return bool(os.getenv("LANGFUSE_PUBLIC_KEY")) and bool(os.getenv("LANGFUSE_SECRET_KEY"))


def _export_from_langfuse(since_hours: float) -> list[list]:
    from .llm import langfuse

    since = datetime.now(timezone.utc) - timedelta(hours=since_hours)
    fields = "core,basic,time,model,usage,metrics,trace_context"

    def fetch(obs_type: str) -> list:
        out = []
        for page in langfuse.iter_observation_pages(from_start_time=since, type=obs_type,
                                                    fields=fields, limit=1000):
            out.extend(page.data)
        return out

    agents = fetch("AGENT")
    parent_agents = {o.id: o.name for o in agents}
    rows, seen = [], set()
    for o in agents + fetch("TOOL") + fetch("GENERATION"):
        if o.id in seen:  # v2 pages are not deduplicated
            continue
        seen.add(o.id)
        rows.append(obs_to_row(o, parent_agents))
    return rows


FALLBACK_SQL = """
INSERT INTO llm_observations (id, trace_id, trace_name, name, type, model, start_time,
                              latency_s, input_tokens, output_tokens, cost_usd, agent)
SELECT concat('{prefix}', s.run_id, ':', toString(s.step)),
       if(r.trace_id = '', s.run_id, r.trace_id),
       'inventory-desk', concat(toString(s.agent), '.llm'), 'GENERATION', s.model,
       subtractMilliseconds(s.ts, toInt64(s.latency_s * 1000)),   -- ts is written when the call ends
       s.latency_s, s.input_tokens, s.output_tokens, s.cost_usd, s.agent
FROM agent_steps AS s
LEFT JOIN (SELECT run_id, any(trace_id) AS trace_id FROM agent_runs GROUP BY run_id) AS r
       ON s.run_id = r.run_id
WHERE s.kind = 'llm' AND s.ts >= now() - INTERVAL {hours} HOUR"""


def export_langfuse(since_hours: float = 48) -> dict:
    """Upsert the last `since_hours` of observations into llm_observations.
    llm_observations is a ReplacingMergeTree, so re-exporting the same window is safe (read with FINAL)."""
    c = db.client()
    error = None
    if _langfuse_configured():
        try:
            rows = _export_from_langfuse(since_hours)
            if rows:
                for i in range(0, len(rows), 50_000):
                    c.insert("llm_observations", rows[i:i + 50_000], column_names=OBS_COLUMNS)
                return {"source": "langfuse", "rows": len(rows),
                        "generations": sum(r[4] == "GENERATION" for r in rows)}
            error = "langfuse returned no observations in the window"
        except Exception as e:
            error = f"{type(e).__name__}: {e}"
    else:
        error = "langfuse keys not set"
    # Fallback: the same rows, rebuilt inside ClickHouse from the agent_steps mirror.
    c.command(FALLBACK_SQL.format(prefix=SOURCE_PREFIX_CH, hours=int(since_hours)))
    n = c.query(f"SELECT count() FROM llm_observations FINAL WHERE startsWith(id, '{SOURCE_PREFIX_CH}') "
                f"AND start_time >= now() - INTERVAL {int(since_hours)} HOUR").result_rows[0][0]
    return {"source": "clickhouse_fallback", "rows": int(n), "reason": error}


# ---------------------------------------------------------------------------
# (b) per-agent time series
# ---------------------------------------------------------------------------

def _source_filter(since_hours: float) -> tuple[str, str]:
    """Prefer Langfuse rows; use the agent_steps rebuild only when there are none.
    Mixing both would count every call twice."""
    n_lf = db.client().query(
        f"SELECT count() FROM llm_observations FINAL WHERE type = 'GENERATION' "
        f"AND NOT startsWith(id, '{SOURCE_PREFIX_CH}') "
        f"AND start_time >= now() - INTERVAL {int(since_hours)} HOUR").result_rows[0][0]
    if n_lf:
        return "langfuse", f"NOT startsWith(id, '{SOURCE_PREFIX_CH}')"
    return "clickhouse_fallback", f"startsWith(id, '{SOURCE_PREFIX_CH}')"


def series_sql(first_ts: int, last_ts: int, since_hours: float, source_filter: str,
               bucket_minutes: int = BUCKET_MINUTES) -> str:
    """Bounds are epoch seconds so the fill does not depend on the server time zone.
    WITH FILL after `agent` fills each agent's buckets separately (sorting-prefix fill)."""
    step = bucket_minutes * 60
    return f"""
SELECT agent,
       toUnixTimestamp(toStartOfInterval(start_time, INTERVAL {bucket_minutes} MINUTE)) AS ts,
       sum(cost_usd) AS cost_usd,
       sum(input_tokens) AS input_tokens,
       sum(output_tokens) AS output_tokens,
       count() AS calls
FROM llm_observations FINAL
WHERE type = 'GENERATION' AND start_time >= now() - INTERVAL {int(since_hours)} HOUR AND {source_filter}
GROUP BY agent, ts
ORDER BY agent, ts WITH FILL FROM {first_ts} TO {last_ts + step} STEP {step}"""


def series(since_hours: float = 48, bucket_minutes: int = BUCKET_MINUTES) -> tuple[pd.DataFrame, str]:
    """Long frame (agent, ts, bucket, cost_usd, input_tokens, output_tokens, calls), one row per agent
    per bucket from the first observed bucket to the current one. Returns (frame, source)."""
    c = db.client()
    source, filt = _source_filter(since_hours)
    b = c.query(f"""SELECT toUnixTimestamp(toStartOfInterval(min(start_time), INTERVAL {bucket_minutes} MINUTE)),
                           toUnixTimestamp(toStartOfInterval(now(), INTERVAL {bucket_minutes} MINUTE)),
                           count()
                    FROM llm_observations FINAL
                    WHERE type = 'GENERATION' AND start_time >= now() - INTERVAL {int(since_hours)} HOUR
                      AND {filt}""").result_rows[0]
    if not b[2]:
        return pd.DataFrame(columns=["agent", "ts", "bucket", "cost_usd", "input_tokens",
                                     "output_tokens", "calls"]), source
    first_ts, last_ts = int(b[0]), int(b[1])
    df = c.query_df(series_sql(first_ts, last_ts, since_hours, filt, bucket_minutes))
    df = regularize(df, first_ts, last_ts, bucket_minutes)
    return df, source


def regularize(df: pd.DataFrame, first_ts: int, last_ts: int, bucket_minutes: int = BUCKET_MINUTES) -> pd.DataFrame:
    """Safety net next to WITH FILL: every agent gets every bucket, missing buckets are 0 spend."""
    step = bucket_minutes * 60
    grid = np.arange(first_ts, last_ts + step, step, dtype=np.int64)
    agents = sorted(a for a in df["agent"].astype(str).unique() if a) if len(df) else []
    full = pd.MultiIndex.from_product([agents, grid], names=["agent", "ts"])
    num = ["cost_usd", "input_tokens", "output_tokens", "calls"]
    d = df[df["agent"].astype(str) != ""].copy() if len(df) else df.copy()
    if len(d):
        d["ts"] = d["ts"].astype(np.int64)
        d = d.groupby(["agent", "ts"], observed=True)[num].sum()
    else:
        d = pd.DataFrame(columns=num, index=pd.MultiIndex.from_arrays([[], []], names=["agent", "ts"]))
    out = d.reindex(full, fill_value=0).reset_index()
    out[num] = out[num].astype(float)
    out["bucket"] = pd.to_datetime(out["ts"], unit="s", utc=True)
    return out[["agent", "ts", "bucket"] + num]


def to_context(df: pd.DataFrame, value: str = "cost_usd") -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Wide arrays for Timestral, one per agent plus TOTAL. Buckets before an agent's first call are NaN
    (the agent did not exist yet, it is not zero spend); after that, empty buckets are real zeros."""
    grid = np.sort(df["ts"].unique())
    out: dict[str, np.ndarray] = {}
    for agent, g in df.groupby("agent", observed=True):
        g = g.set_index("ts").reindex(grid)
        y = g[value].fillna(0).to_numpy(dtype=np.float32)
        calls = g["calls"].fillna(0).to_numpy()
        active = np.nonzero(calls > 0)[0]
        if len(active):
            y[: active[0]] = np.nan
        else:
            y[:] = np.nan
        out[str(agent)] = y
    if out:
        out[TOTAL] = df.groupby("ts")[value].sum().reindex(grid).fillna(0).to_numpy(dtype=np.float32)
    return grid, out


# ---------------------------------------------------------------------------
# (c) Timestral forecast of spend
# ---------------------------------------------------------------------------

def forecast_spend(horizon_buckets: int = 36, model_size: str = "5M", since_hours: float = 48,
                   bucket_minutes: int = BUCKET_MINUTES, min_points: int = MIN_POINTS) -> dict:
    """Every number here comes from Timestral. Short series are reported, not forecast."""
    from . import forecasting

    ensure_schema()
    df, source = series(since_hours, bucket_minutes)
    if df.empty:
        return {"status": "not_enough_history", "reason": "no LLM observations in the window",
                "source": source, "min_points": min_points}
    grid, ctx = to_context(df)
    n_points = {k: int(np.isfinite(v).sum()) for k, v in ctx.items()}
    keep = [k for k, n in n_points.items() if n >= min_points]
    skipped = {k: n for k, n in n_points.items() if n < min_points}
    if TOTAL not in keep:
        return {"status": "not_enough_history", "source": source, "min_points": min_points,
                "points": n_points, "bucket_minutes": bucket_minutes,
                "reason": f"only {n_points.get(TOTAL, 0)} buckets of {bucket_minutes} min; need {min_points}"}

    y = np.stack([ctx[k] for k in keep])[:, None, :]           # (series, 1 target, T)
    t0 = time.time()
    fc = forecasting.model(model_size).forecast(y, prediction_length=horizon_buckets)
    Q = np.clip(np.asarray(fc.quantiles)[:, 0], 0, None)        # (series, H, levels); spend is never negative
    levels = [float(x) for x in fc.quantile_levels]
    i10, i50, i90 = levels.index(0.1), levels.index(0.5), levels.index(0.9)
    seconds = time.time() - t0

    made_at = datetime.now(timezone.utc)
    step = bucket_minutes * 60
    last = int(grid[-1])
    rows = []
    for s, agent in enumerate(keep):
        for h in range(horizon_buckets):
            rows.append([made_at, agent, datetime.fromtimestamp(last + (h + 1) * step, tz=timezone.utc),
                         h + 1, float(Q[s, h, i10]), float(Q[s, h, i50]), float(Q[s, h, i90]),
                         f"timestral-{model_size}"])
    db.client().insert("budget_forecasts", rows,
                       column_names=["made_at", "agent", "bucket_start", "horizon", "q10", "q50", "q90", "model"])
    summary_ = {agent: {"next_q10": round(float(Q[s, :, i10].sum()), 5),
                        "next_q50": round(float(Q[s, :, i50].sum()), 5),
                        "next_q90": round(float(Q[s, :, i90].sum()), 5)} for s, agent in enumerate(keep)}
    return {"status": "ok", "made_at": made_at.isoformat(), "model": f"timestral-{model_size}",
            "source": source, "bucket_minutes": bucket_minutes, "horizon_buckets": horizon_buckets,
            "context_buckets": int(len(grid)), "seconds": round(seconds, 2), "forecast_usd": summary_,
            "not_enough_history": skipped}


# ---------------------------------------------------------------------------
# (d) prescription: pure rules, unit-tested in tests/test_budget.py
# ---------------------------------------------------------------------------

def is_large(model: str) -> bool:
    return "large" in (model or "")


def price_ratio(model_from: str, model_to: str, tokens_in: float, tokens_out: float,
                prices: dict = PRICES) -> float:
    """Cost of the same tokens on model_to divided by their cost on model_from."""
    fi, fo = prices.get(model_from, (0.70, 2.10))
    ti, to = prices.get(model_to, (0.15, 0.60))
    base = tokens_in * fi + tokens_out * fo
    if base <= 0:  # no tokens observed: use the plain average of input and output prices
        return (ti + to) / (fi + fo)
    return (tokens_in * ti + tokens_out * to) / base


def project_24h(forecast: pd.DataFrame | None, key: str, bucket_minutes: int = BUCKET_MINUTES) -> dict | None:
    """Next-24h spend from a Timestral forecast of `key`, scaled from the forecast horizon.
    Summing per-bucket q90 assumes buckets move together, so it is a conservative upper band."""
    if forecast is None or forecast.empty:
        return None
    f = forecast[forecast["agent"] == key]
    if f.empty:
        return None
    scale = (24 * 60 / bucket_minutes) / len(f)
    return {"q10": float(f["q10"].sum() * scale), "q50": float(f["q50"].sum() * scale),
            "q90": float(f["q90"].sum() * scale), "basis": "timestral"}


def forecast_call_stats(calls: pd.DataFrame) -> dict:
    """calls: one row per forecast tool call with columns ts, input (JSON args), output, latency_s.
    A repeat is a call whose arguments were already seen; it is wasted if Timestral ran again."""
    out = {"calls": 0, "reused": 0, "fresh": 0, "errors": 0, "repeats": 0,
           "repeats_recomputed": 0, "recomputed_seconds": 0.0}
    if calls is None or calls.empty:
        return out

    def canon(s: str) -> str:
        try:
            return json.dumps(json.loads(s), sort_keys=True)
        except (TypeError, ValueError):
            return str(s)

    seen = set()
    for r in calls.sort_values("ts").itertuples():
        out["calls"] += 1
        text = str(r.output)
        reused = '"reused": true' in text
        error = text.lstrip().startswith('{"error"')
        out["errors"] += error
        out["reused"] += reused
        out["fresh"] += (not reused and not error)
        key = canon(r.input)
        if key in seen:
            out["repeats"] += 1
            if not reused and not error:
                out["repeats_recomputed"] += 1
                out["recomputed_seconds"] += float(r.latency_s or 0)
        seen.add(key)
    out["recomputed_seconds"] = round(out["recomputed_seconds"], 1)
    return out


def recommend(observed: pd.DataFrame, forecast: pd.DataFrame | None, forecast_calls: dict,
              daily_budget_usd: float = 5.0, window_hours: float = 24.0,
              bucket_minutes: int = BUCKET_MINUTES, prices: dict = PRICES) -> dict:
    """Deterministic budget rules.

    observed: one row per agent over the window: agent, model, cost_usd, input_tokens, output_tokens,
              calls, traces.
    forecast: latest Timestral batch: agent (incl. TOTAL), horizon, q10, q50, q90. None if not available.
    Returns the projection, the shares and a list of recommendations; nothing is applied.
    """
    obs = observed.copy() if observed is not None else pd.DataFrame()
    total_cost = float(obs["cost_usd"].sum()) if len(obs) else 0.0
    shares = {str(r.agent): (float(r.cost_usd) / total_cost if total_cost > 0 else 0.0) for r in obs.itertuples()}

    proj = project_24h(forecast, TOTAL, bucket_minutes)
    if proj is None:
        # No Timestral forecast (too little history): say so and fall back to the observed run rate.
        rate = total_cost / max(window_hours, bucket_minutes / 60) * 24
        proj = {"q10": rate, "q50": rate, "q90": rate, "basis": "observed_rate"}

    def agent_proj(agent: str) -> dict:
        p = project_24h(forecast, agent, bucket_minutes)
        if p is None:
            s = shares.get(agent, 0.0)
            p = {"q50": proj["q50"] * s, "q90": proj["q90"] * s, "basis": proj["basis"] + "_x_share"}
        return p

    recs = []
    for r in obs.sort_values("cost_usd", ascending=False).itertuples() if len(obs) else []:
        agent, model, share = str(r.agent), str(r.model), shares.get(str(r.agent), 0.0)
        if not is_large(model) or share <= SHARE_THRESHOLD:
            continue
        ratio = price_ratio(model, SMALL_MODEL, float(r.input_tokens), float(r.output_tokens), prices)
        p = agent_proj(agent)
        if agent in MECHANICAL:
            frac, action = 1.0, "switch_model_to_small"
            why = (f"{agent} takes {share:.0%} of spend on {model}, and its job is mechanical "
                   f"(call tools, copy numbers). The same tokens on {SMALL_MODEL} cost {ratio:.0%} as much.")
        elif agent in PARTLY_MECHANICAL and float(r.calls) > float(r.traces) > 0:
            # keep Large 4 for the plan (one call per run), route the delegation turns to Small
            frac = (float(r.calls) - float(r.traces)) / float(r.calls)
            action = "route_delegation_turns_to_small"
            why = (f"{agent} takes {share:.0%} of spend on {model}. {frac:.0%} of its calls are delegation "
                   f"turns after the plan; on {SMALL_MODEL} they would cost {ratio:.0%} as much. "
                   f"The plan itself stays on {model}.")
        else:
            continue  # judgment jobs (critic) keep the large model
        s50 = p["q50"] * frac * (1 - ratio)
        s90 = p["q90"] * frac * (1 - ratio)
        recs.append({"action": action, "agent": agent, "to_model": SMALL_MODEL, "reason": why,
                     "projected_saving_usd_per_day": round(s50, 4),
                     "range": {"q50": round(s50, 4), "q90": round(s90, 4)},
                     "requires_approval": True})

    if proj["q90"] > daily_budget_usd:
        over50 = max(0.0, proj["q50"] - daily_budget_usd)
        over90 = proj["q90"] - daily_budget_usd
        level = "even at the median" if proj["q50"] > daily_budget_usd else "only in the high (q90) case"
        recs.append({"action": "set_daily_cap", "agent": "all", "cap_usd": daily_budget_usd,
                     "reason": (f"Projected spend for the next 24h is ${proj['q50']:.2f} (q50) to "
                                f"${proj['q90']:.2f} (q90) against a ${daily_budget_usd:.2f} budget: over {level}. "
                                f"A cap stops new runs once the day's spend reaches the budget."),
                     "projected_saving_usd_per_day": round(over50, 4),
                     "range": {"q50": round(over50, 4), "q90": round(over90, 4)},
                     "requires_approval": True})

    fc = forecast_calls or {}
    if fc.get("repeats_recomputed", 0) > 0:
        per_day = fc["recomputed_seconds"] / max(window_hours, 1e-9) * 24
        recs.append({"action": "cache_forecasts", "agent": "forecast_agent",
                     "reason": (f"{fc['repeats_recomputed']} of {fc['calls']} forecast calls repeated arguments "
                                f"already seen and ran Timestral again ({fc['recomputed_seconds']}s). Reuse the "
                                f"stored forecast run for identical arguments. Timestral runs locally, so the saving "
                                f"is time (about {per_day:.0f}s per day), not API dollars."),
                     "projected_saving_usd_per_day": 0.0, "range": {"q50": 0.0, "q90": 0.0},
                     "seconds_saved_per_day": round(per_day, 1), "requires_approval": True})

    return {"daily_budget_usd": daily_budget_usd,
            "projection_24h": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in proj.items()},
            "within_budget": {"q50": proj["q50"] <= daily_budget_usd, "q90": proj["q90"] <= daily_budget_usd},
            "shares": {k: round(v, 4) for k, v in shares.items()},
            "forecast_cache": fc,
            "recommendations": recs}


# ---------------------------------------------------------------------------
# (d) prescription: data loading around the pure rules
# ---------------------------------------------------------------------------

def observed_by_agent(since_hours: float = 48) -> tuple[pd.DataFrame, float, str]:
    source, filt = _source_filter(since_hours)
    df = db.q(f"""
        SELECT agent, topK(1)(model)[1] AS model, sum(cost_usd) AS cost_usd,
               sum(input_tokens) AS input_tokens, sum(output_tokens) AS output_tokens,
               count() AS calls, uniqExact(trace_id) AS traces,
               dateDiff('second', min(start_time), now()) AS age_s
        FROM llm_observations FINAL
        WHERE type = 'GENERATION' AND start_time >= now() - INTERVAL {int(since_hours)} HOUR AND {filt}
        GROUP BY agent ORDER BY cost_usd DESC""")
    window_hours = float(df["age_s"].max()) / 3600 if len(df) else 0.0
    return df, window_hours, source


def latest_forecast() -> pd.DataFrame:
    ensure_schema()
    return db.q("""SELECT made_at, agent, bucket_start, horizon, q10, q50, q90, model FROM budget_forecasts
                   WHERE made_at = (SELECT max(made_at) FROM budget_forecasts)
                   ORDER BY agent, horizon""")


def forecast_calls(since_hours: float = 48) -> pd.DataFrame:
    return db.q(f"""SELECT ts, input, output, latency_s FROM agent_steps
                    WHERE kind = 'tool' AND name = 'forecast' AND ts >= now() - INTERVAL {int(since_hours)} HOUR
                    ORDER BY ts""")


def prescribe_budget(daily_budget_usd: float = 5.0, since_hours: float = 48) -> dict:
    obs, window_hours, source = observed_by_agent(since_hours)
    fc = latest_forecast()
    out = recommend(obs, fc if len(fc) else None, forecast_call_stats(forecast_calls(since_hours)),
                    daily_budget_usd=daily_budget_usd, window_hours=window_hours or 24.0)
    out["source"] = source
    out["window_hours"] = round(window_hours, 2)
    out["forecast_made_at"] = str(fc["made_at"].iloc[0]) if len(fc) else None
    out["forecast_model"] = str(fc["model"].iloc[0]) if len(fc) else None
    return out


# ---------------------------------------------------------------------------
# (e) synthetic load
# ---------------------------------------------------------------------------

LOADGEN_QUESTIONS = [
    "Which 5 FOODS_3 items sold most in CA_3 in the last 4 weeks?",
    "What were total weekly unit sales for HOBBIES in TX_2 over the last 8 weeks?",
    "Which store had the highest HOUSEHOLD_1 sales in April 2016?",
    "How many FOODS_2 items in WI_1 sold zero units in the last 28 days?",
    "Compare SNAP and non-SNAP day average daily sales for FOODS_3 in CA_1 in 2016.",
    "What were the 10 best-selling items across all stores in the last 7 days?",
    "How did Super Bowl Sunday 2016 change FOODS sales in TX_1 versus the average Sunday?",
    "Which department grew most in CA_2 between March and April 2016?",
    "What is the average sell price of HOBBIES_1 items in WI_3 this month?",
    "List the 5 items in CA_4 whose sales dropped most from March to April 2016.",
    "What share of CA_3 unit sales in the last 4 weeks came from FOODS_3?",
    "Which weekday sells the most HOUSEHOLD_2 units in TX_3?",
]


def loadgen(n: int = 20, seed: int | None = None) -> list[dict]:
    """Run n cheap data questions through the agent team, tagged "synthetic" in Langfuse."""
    from . import agents

    rng = random.Random(seed)
    results = []
    for i in range(n):
        q = rng.choice(LOADGEN_QUESTIONS)
        t = time.time()
        try:
            st = agents.start(f"[synthetic load] {q} Answer with the data agent only; no forecast or order.",
                              trigger="synthetic", background=False)
            r = {"run_id": st["run_id"], "status": st["status"], "cost_usd": round(st["log"].cost, 5),
                 "seconds": round(time.time() - t, 1), "question": q}
        except Exception as e:
            r = {"status": "error", "error": f"{type(e).__name__}: {e}", "question": q}
        print(json.dumps(r), flush=True)
        results.append(r)
    return results


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------

def summary(since_hours: float = 48, daily_budget_usd: float = 5.0, tail: int = 36) -> dict:
    """Everything the UI shows, JSON-ready. Reads stored forecasts; does not run Timestral."""
    try:
        obs, window_hours, source = observed_by_agent(since_hours)
        df, _ = series(since_hours)
        fc = latest_forecast()
        rec = recommend(obs, fc if len(fc) else None, forecast_call_stats(forecast_calls(since_hours)),
                        daily_budget_usd=daily_budget_usd, window_hours=window_hours or 24.0)
    except Exception as e:
        return {"status": "error", "error": f"{type(e).__name__}: {e}"}

    total = float(obs["cost_usd"].sum()) if len(obs) else 0.0
    totals = [{"agent": str(r.agent), "model": str(r.model), "cost_usd": round(float(r.cost_usd), 5),
               "share": round(float(r.cost_usd) / total, 4) if total else 0.0,
               "input_tokens": int(r.input_tokens), "output_tokens": int(r.output_tokens),
               "calls": int(r.calls), "runs": int(r.traces)} for r in obs.itertuples()]
    n_runs = 0
    if len(obs):
        _, filt = _source_filter(since_hours)
        n_runs = int(db.q(f"""SELECT uniqExact(trace_id) AS n FROM llm_observations FINAL
                              WHERE type = 'GENERATION' AND {filt}
                                AND start_time >= now() - INTERVAL {int(since_hours)} HOUR""")["n"].iloc[0])
    series_tail = {}
    if len(df):
        keep_ts = np.sort(df["ts"].unique())[-tail:]
        t = df[df["ts"].isin(keep_ts)]
        for agent, g in t.groupby("agent", observed=True):
            series_tail[str(agent)] = [{"bucket": b.isoformat(), "cost_usd": round(float(c), 6)}
                                       for b, c in zip(g["bucket"], g["cost_usd"])]
        tot = t.groupby("bucket")["cost_usd"].sum()
        series_tail[TOTAL] = [{"bucket": b.isoformat(), "cost_usd": round(float(c), 6)} for b, c in tot.items()]
    forecast = {}
    for agent, g in (fc.groupby("agent", observed=True) if len(fc) else []):
        forecast[str(agent)] = [{"bucket": pd.Timestamp(b).isoformat(), "q10": round(float(a), 6),
                                 "q50": round(float(m), 6), "q90": round(float(z), 6)}
                                for b, a, m, z in zip(g["bucket_start"], g["q10"], g["q50"], g["q90"])]
    return {"status": "ok", "source": source, "since_hours": since_hours, "bucket_minutes": BUCKET_MINUTES,
            "total_cost_usd": round(total, 5), "runs": n_runs,
            "cost_per_run_usd": round(total / n_runs, 5) if n_runs else None,
            "totals": totals, "series_tail": series_tail,
            "forecast": {"made_at": str(fc["made_at"].iloc[0]) if len(fc) else None,
                         "model": str(fc["model"].iloc[0]) if len(fc) else None, "by_agent": forecast},
            "budget": rec}


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m aot.budget")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--hours", type=float, default=48)
    f = sub.add_parser("forecast")
    f.add_argument("--horizon", type=int, default=36)
    f.add_argument("--model", default="5M", choices=["5M", "28M", "123M", "209M"])
    f.add_argument("--hours", type=float, default=48)
    p = sub.add_parser("prescribe")
    p.add_argument("--budget", type=float, default=5.0)
    p.add_argument("--hours", type=float, default=48)
    lg = sub.add_parser("loadgen")
    lg.add_argument("n", type=int, nargs="?", default=20)
    s = sub.add_parser("summary")
    s.add_argument("--budget", type=float, default=5.0)
    a = ap.parse_args()

    if a.cmd == "export":
        out = export_langfuse(a.hours)
    elif a.cmd == "forecast":
        out = forecast_spend(a.horizon, a.model, since_hours=a.hours)
    elif a.cmd == "prescribe":
        out = prescribe_budget(a.budget, since_hours=a.hours)
    elif a.cmd == "loadgen":
        out = loadgen(a.n)
    else:
        out = summary(daily_budget_usd=a.budget)
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
