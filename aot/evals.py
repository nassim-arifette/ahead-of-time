"""Scores for every agent run and for every backtest, posted to Langfuse and to ClickHouse `eval_scores`.

Per run (called by aot.agents inside the root observation, so score_current_trace lands on the run's trace):
  numbers_grounded       0..1  share of the answer's numbers found in tool outputs (hallucination check)
  cites_range            0/1   the answer gives a median figure AND a q90 / range figure
  used_timestral         0/1   a `forecast` tool call succeeded in the run
  critic_before_drafter  0/1   the critic reported before any draft_order (not scored if neither ran)
  planner_signoff        1..5  LLM-as-judge (Mistral Large 4): would a Walmart planner sign this?
  cost_usd, latency_s          what the run cost and how long it took

Per backtest (on its own small "backtest" trace):
  wql_timestral, coverage_80, cost_saving_pct_vs_naive_last_period, cost_saving_pct_vs_moving_avg_safety_stock

    uv run python -m aot.evals backtest --forecast-run fc-... --prescription-run rx-...
"""
from __future__ import annotations

import argparse
import bisect
import json
import re
import time
from datetime import datetime, timezone

from langfuse import propagate_attributes

from . import config, db
from .llm import RunLog, chat, json_reply, langfuse

EVAL_DDL = """CREATE TABLE IF NOT EXISTS eval_scores (
        run_id String, trace_id String, ts DateTime64(3), name LowCardinality(String),
        value Float64, comment String
    ) ENGINE = MergeTree ORDER BY (name, ts)"""

_table_ready = False


# ---------------------------------------------------------------- active time
# A run's latency counts only the time the desk was working. The clock pauses when a run stops to
# ask the human (status awaiting_human) and resumes on the reply. state["active_s"] holds the closed
# segments, state["segment_t0"] the start of the open one (None while paused). States without
# these keys (older callers, tests) fall back to the wall clock since t0.
def active_seconds(state: dict) -> float:
    if "active_s" not in state:
        t0 = state.get("t0")
        return time.time() - t0 if t0 is not None else 0.0
    seg = state.get("segment_t0")
    return float(state["active_s"]) + (time.time() - seg if seg is not None else 0.0)


def pause_clock(state: dict) -> None:
    if state.get("segment_t0") is not None:
        state["active_s"] = active_seconds(state)
        state["segment_t0"] = None


def resume_clock(state: dict) -> None:
    if "active_s" in state and state.get("segment_t0") is None:
        state["segment_t0"] = time.time()


# ---------------------------------------------------------------- steps
def run_steps(state: dict) -> list[dict]:
    """All steps of the run in order: the ones already persisted (_all_steps) then the live ones."""
    steps = list(state.get("_all_steps") or [])
    log = state.get("log")
    if log is not None:
        steps += list(getattr(log, "steps", []) or [])
    return steps


def _out_str(step: dict) -> str:
    o = step.get("output", "")
    return o if isinstance(o, str) else json.dumps(o, default=str)


def _out_dict(step: dict) -> dict | None:
    o = step.get("output")
    if isinstance(o, dict):
        return o
    try:
        v = json.loads(o) if isinstance(o, str) else None
    except (json.JSONDecodeError, TypeError):
        return None
    return v if isinstance(v, dict) else None


# ---------------------------------------------------------------- numbers
DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}(?:[T ][\d:.+Z-]*)?\b|\b\d{1,2}/\d{1,2}(?:/\d{2,4})?\b")
# Split ranges like "4,200-4,800" or "4,200–4,800" into two tokens.
RANGE_SEP = re.compile(r"(?<=\d)[–—-](?=[$\d])")
TOKEN_STRIP = "()[]{}\"'`*,;:!?~≈<>="
PLAIN_NUM = re.compile(r"^[+-]?\$?(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?(%?)$")
ANY_NUM = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")


def answer_numbers(text: str) -> list[tuple[str, float, bool]]:
    """Numbers a reader would check in the answer: (as written, value, is_percent).

    Skips dates, years (1900..2100 written without separators), and any token that also contains
    letters or underscores (ids like run-1a2b, CA_3, FOODS_3, 28M, q90). Keeps values >= 10.
    """
    text = DATE_RE.sub(" ", text or "")
    text = RANGE_SEP.sub(" ", text)
    out = []
    for tok in text.split():
        tok = tok.strip(TOKEN_STRIP)
        tok = tok.rstrip(".")
        m = PLAIN_NUM.match(tok)
        if not m:
            continue
        whole, frac, pct = m.group(1), m.group(2) or "", m.group(3) == "%"
        value = float(whole.replace(",", "") + frac)
        if not pct and not frac and "," not in whole and 1900 <= value <= 2100:
            continue  # a year
        if value < 10:
            continue
        out.append((tok, value, pct))
    return out


def source_numbers(texts: list[str]) -> list[float]:
    """Every number in the tool outputs, sorted, as absolute values."""
    vals = set()
    for t in texts:
        for m in ANY_NUM.finditer(t):
            try:
                vals.add(abs(float(m.group(0).replace(",", ""))))
            except ValueError:
                pass
    return sorted(vals)


def _near(value: float, pool: list[float], tol: float = 0.01) -> bool:
    """Is some pool value within `tol` relative distance of `value`? pool is sorted."""
    lo, hi = value * (1 - tol), value * (1 + tol)
    i = bisect.bisect_left(pool, lo)
    return i < len(pool) and pool[i] <= hi


def numbers_grounded(state: dict) -> tuple[float, str]:
    nums = answer_numbers(state.get("answer") or "")
    if not nums:
        return 1.0, "no numbers >= 10 in the answer"
    texts = [_out_str(s) for s in run_steps(state) if s.get("kind") in ("tool", "report")]
    pool = source_numbers(texts)
    missing = []
    for tok, v, pct in nums:
        # "15%" may come from a tool output of 0.15; "15.3%" from 0.153
        ok = _near(v, pool) or (pct and _near(v / 100, pool))
        if not ok:
            missing.append(tok)
    share = 1 - len(missing) / len(nums)
    comment = f"{len(nums) - len(missing)}/{len(nums)} numbers found in tool outputs"
    if missing:
        comment += "; not found: " + ", ".join(missing[:15])
    return round(share, 4), comment


# ---------------------------------------------------------------- deterministic checks
MEDIAN_KW = re.compile(r"\b(median|q50|p50|50th)\b", re.I)
HIGH_KW = re.compile(r"\b(q90|p90|90th|range|interval|upper bound|80%)", re.I)
HAS_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")
QUANTILE_NAME = re.compile(r"\b[qp]\d+\b|\b\d+(?:th|st|nd|rd)\b|\b80% (?=interval|range)", re.I)


def _kw_with_number(text: str, kw: re.Pattern, window: int = 70) -> bool:
    """A keyword with a number close to it (same clause, roughly)."""
    for m in kw.finditer(text):
        around = text[max(0, m.start() - window):m.end() + window]
        # do not count digits that belong to quantile names (q50, q90, p90, 50th, 80% interval)
        around = QUANTILE_NAME.sub(" ", around)
        if HAS_NUM.search(around):
            return True
    return False


def cites_range(state: dict) -> tuple[int, str]:
    a = state.get("answer") or ""
    med, high = _kw_with_number(a, MEDIAN_KW), _kw_with_number(a, HIGH_KW)
    return int(med and high), f"median figure: {med}, q90/range figure: {high}"


def used_timestral(state: dict) -> tuple[int, str]:
    calls = [s for s in run_steps(state) if s.get("kind") == "tool" and s.get("name") == "forecast"]
    ok = 0
    for s in calls:
        d = _out_dict(s)
        if d is not None:
            ok += "error" not in d
        else:  # output may be cut at 20k chars and not parse: look at the start
            ok += not _out_str(s).lstrip().startswith('{"error"')
    return int(ok > 0), f"{ok}/{len(calls)} forecast calls succeeded"


def critic_before_drafter(state: dict) -> tuple[int | None, str]:
    """1 if the critic reported before the first draft_order. None (not scored) if neither ran."""
    critic_at = draft_at = None
    for i, s in enumerate(run_steps(state)):
        if critic_at is None and s.get("kind") == "report" and s.get("name") == "critic":
            critic_at = i
        if draft_at is None and s.get("kind") == "tool" and s.get("name") == "draft_order":
            draft_at = i
    if draft_at is None:
        if critic_at is None:
            return None, "no critic and no draft in this run"
        return 1, "critic ran, no order drafted"
    if critic_at is None:
        return 0, "order drafted without a critic report"
    return int(critic_at < draft_at), f"critic at step {critic_at}, first draft at step {draft_at}"


# ---------------------------------------------------------------- LLM judge
JUDGE_SYSTEM = """You are a senior Walmart replenishment planner reviewing an AI inventory desk.
Rubric: Would an experienced Walmart replenishment planner sign off on this recommendation? Consider:
grounded in the numbers, uncertainty stated next to the decision, events considered, action is concrete
and safe (pending approval).
Scores: 1 = reject, 2 = major rework, 3 = usable with edits, 4 = would sign with minor notes, 5 = would sign as is.
Reply ONLY with JSON: {"score": <integer 1-5>, "reason": "<two sentences at most>"}"""


def _evidence(state: dict, limit: int = 12000) -> str:
    """Sub-agent reports and draft orders, newest last, cut to `limit` characters."""
    parts = []
    for s in run_steps(state):
        if s.get("kind") == "report" or (s.get("kind") == "tool" and s.get("name") == "draft_order"):
            parts.append(f"[{s.get('agent')} {s.get('kind')} {s.get('name')}]\n{_out_str(s)[:3000]}")
    txt = "\n\n".join(parts)
    return txt[-limit:]


def planner_signoff(state: dict, grounded_comment: str = "") -> tuple[int, str]:
    log = state.get("log") or RunLog(state.get("run_id", "eval"))
    user = (f"Question / trigger:\n{state.get('question', '')}\n\n"
            f"Final recommendation from the desk:\n{state.get('answer', '')}\n\n"
            f"Automatic number check: {grounded_comment}\n\n"
            f"Evidence the agents produced (sub-agent reports, draft orders):\n{_evidence(state)}")
    with langfuse.start_as_current_observation(name="judge.planner_signoff", as_type="evaluator") as obs:
        msg = chat("judge", config.MODEL_ORCHESTRATOR,
                   [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": user}],
                   log, response_format={"type": "json_object"}, temperature=0.0, max_tokens=4000)  # Large 4 thinks first; 400 left no room for the JSON
        r = json_reply(msg)
        obs.update(output=r)
    try:
        score = int(round(float(r.get("score"))))
    except (TypeError, ValueError):
        raise ValueError(f"judge reply has no score: {str(r)[:200]}")
    return max(1, min(5, score)), str(r.get("reason", ""))[:1000]


# ---------------------------------------------------------------- storage
def _ensure_table() -> None:
    global _table_ready
    if not _table_ready:
        db.client().command(EVAL_DDL)
        _table_ready = True


def store_scores(run_id: str, trace_id: str, scores: list[tuple[str, float, str]]) -> None:
    """Write (name, value, comment) rows to ClickHouse. Never raises: evals must not break a run."""
    if not scores:
        return
    now = datetime.now(timezone.utc)
    try:
        _ensure_table()
        db.client().insert("eval_scores", [[run_id, trace_id or "", now, n, float(v), c or ""] for n, v, c in scores],
                           column_names=["run_id", "trace_id", "ts", "name", "value", "comment"])
    except Exception as e:
        print("eval_scores insert failed:", e)


def _post_current(name: str, value: float, comment: str) -> None:
    try:
        langfuse.score_current_trace(name=name, value=float(value), data_type="NUMERIC", comment=comment or None)
    except Exception as e:
        print(f"langfuse score {name} failed:", e)


# ---------------------------------------------------------------- public
def score_run(state: dict, judge: bool = True) -> dict:
    """Score one finished run. Call inside the run's root Langfuse observation."""
    rows: list[tuple[str, float, str]] = []

    g, g_comment = numbers_grounded(state)
    rows.append(("numbers_grounded", g, g_comment))
    v, c = cites_range(state)
    rows.append(("cites_range", v, c))
    v, c = used_timestral(state)
    rows.append(("used_timestral", v, c))
    v, c = critic_before_drafter(state)
    if v is not None:
        rows.append(("critic_before_drafter", v, c))

    if judge:
        log = state.get("log")
        before = log.cost if log is not None else 0.0
        try:
            s, reason = planner_signoff(state, g_comment)
            judge_cost = (log.cost - before) if log is not None else 0.0
            rows.append(("planner_signoff", s, f"{reason} (judge cost ${judge_cost:.5f})"))
        except Exception as e:
            print("planner_signoff judge failed:", e)

    # Cost after the judge, so it matches the run total (the judge's call is part of the run's log).
    log = state.get("log")
    rows.append(("cost_usd", round(float(log.cost) if log is not None else 0.0, 6), "Mistral tokens x list price"))
    rows.append(("latency_s", round(active_seconds(state), 2),
                 "time the desk was working, from start to scoring, without the wait for a human reply"))

    for name, value, comment in rows:
        _post_current(name, value, comment)
    trace_id = state.get("trace_id") or langfuse.get_current_trace_id() or ""
    store_scores(state.get("run_id", ""), trace_id, rows)
    return {name: value for name, value, _ in rows}


def backtest_headline(bt: dict) -> list[tuple[str, float, str]]:
    """Pick the headline numbers out of aot.backtest.run's result."""
    rows = []
    fm_all = next((r for r in bt.get("forecast_metrics", []) if r.get("segment") == "all"), None)
    if fm_all:
        rows.append(("wql_timestral", float(fm_all["wql_timestral"]),
                     "weighted quantile loss, 21 levels, held-out days (lower is better)"))
        rows.append(("coverage_80", float(fm_all["coverage_80"]),
                     "share of actuals inside [q10, q90] (target 0.80)"))
    costs = {r["policy"]: float(r["total_cost_usd"]) for r in bt.get("policy_costs", [])
             if r.get("segment") == "all"}
    ours = costs.get("timestral_newsvendor")
    if ours is not None:
        for base in ("naive_last_period", "moving_avg_safety_stock"):
            b = costs.get(base)
            if b:
                rows.append((f"cost_saving_pct_vs_{base}", round(100 * (b - ours) / b, 3),
                             f"stockout+overstock cost: newsvendor ${ours:,.0f} vs {base} ${b:,.0f}"))
    return rows


def score_backtest(bt: dict) -> dict:
    """Post the headline backtest numbers on a new 'backtest' trace and into eval_scores."""
    rows = backtest_headline(bt)
    bid = bt.get("backtest_id", "")
    trace_id = ""
    try:
        with langfuse.start_as_current_observation(
            name="backtest", as_type="evaluator",
            input={k: bt.get(k) for k in ("backtest_id", "forecast_run_id", "prescription_run_id", "cutoff", "model")},
        ) as obs:
            attrs = {"trace_name": "backtest", "tags": ["ahead-of-time", "backtest"]}
            if bid:
                attrs.update(session_id=bid, metadata={"backtest_id": bid})
            with propagate_attributes(**attrs):
                trace_id = obs.trace_id
                for name, value, comment in rows:
                    langfuse.create_score(trace_id=trace_id, name=name, value=float(value),
                                          data_type="NUMERIC", comment=comment)
                obs.update(output={n: v for n, v, _ in rows})
        langfuse.flush()
    except Exception as e:
        print("langfuse backtest scores failed:", e)
    store_scores(bid, trace_id, rows)
    return {"backtest_id": bid, "trace_id": trace_id, **{n: v for n, v, _ in rows}}


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m aot.evals")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("backtest", help="run aot.backtest and post its headline numbers as scores")
    b.add_argument("--forecast-run", required=True)
    b.add_argument("--prescription-run")
    a = ap.parse_args()
    if a.cmd == "backtest":
        from . import backtest
        bt = backtest.run(a.forecast_run, a.prescription_run)
        print(json.dumps(score_backtest(bt), indent=1, default=str))


if __name__ == "__main__":
    main()
