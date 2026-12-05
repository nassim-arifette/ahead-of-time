"""The agent team. Mistral Large 4 plans and decides; sub-agents each own a few tools.

    orchestrator (Large 4) -- plan, delegate, decide, stop and ask
      data_agent     (Small 4) : run_sql, calendar_events, event_uplift
      forecast_agent (Small 4) : forecast (Timestral), run_backtest, latest_backtest
      planner        (Small 4) : prescribe (newsvendor on the Timestral quantiles)
      critic         (Large 4) : checks the range and the events before anyone acts
      drafter        (Small 4) : draft_order -> pending, a human approves

Every run is one Langfuse trace (agents and tools nested) and rows in ClickHouse.
"""
from __future__ import annotations

import json
import threading
import time
import uuid
from datetime import date, datetime, timezone

import pandas as pd
from langfuse import propagate_attributes

from . import config, db, timemachine, tools
from .evals import active_seconds, pause_clock, resume_clock
from .llm import RunLog, chat, json_reply, langfuse, parse_args, text

SUBAGENTS = {
    "data_agent": {
        "model": config.MODEL_SUBAGENT,
        "tools": ["run_sql", "calendar_events", "event_uplift"],
        "system": "You are the data agent of a retail replenishment team. You answer questions about Walmart M5 "
                  "history with ClickHouse SQL. Aggregate inside SQL, never pull raw rows. Report numbers exactly "
                  "as returned, with the SQL you ran. Finish with a short factual summary.",
    },
    "forecast_agent": {
        "model": config.MODEL_SUBAGENT,
        "tools": ["forecast", "run_backtest", "latest_backtest"],
        "system": "You are the forecast agent. Every forecast number must come from the `forecast` tool (Timestral). "
                  "Use model_size 209M for one store+department, 28M for anything bigger. Report the forecast run_id, "
                  "model, number of series, seconds, and the q10/q50/q90 you got. If asked how good the model is, call "
                  "latest_backtest or run_backtest and quote the metrics as returned. Use level item_store (the default) for anything that will be ordered. daily_units_next10_days is units per day; top10_series_7_day_totals are 7-day totals, not daily figures. If a tool returns an error, report the error word for word and stop: never compute, estimate or invent numbers yourself.",
    },
    "planner": {
        "model": config.MODEL_SUBAGENT,
        "tools": ["prescribe"],
        "system": "You are the replenishment planner. Call `prescribe` on the forecast run you are given. Report the "
                  "prescription run_id, total units at the median, at the q90 and at the recommended newsvendor "
                  "level, the critical ratio per category, the value in USD, the events in the window and the flag "
                  "counts, exactly as returned. Pass the exact forecast run id (it looks like fc-28M-2016-04-24-1a2b3c4d), never a step name. If a tool returns an error, report the error word for word and stop: never compute, estimate or invent numbers yourself.",
    },
    "critic": {
        "model": config.MODEL_CRITIC,
        "tools": ["run_sql", "event_uplift", "calendar_events"],
        "system": "You are the critic. Before anyone orders, you check the prescription against evidence. Look at: "
                  "events in the protection window and how much they lifted sales in past years (event_uplift), lines "
                  "flagged wide_range / new_item / intermittent / price_drop_in_window / jump_vs_last_period, and "
                  "whether the recommended level sits between the median and the q90 for a sensible reason. "
                  "Get the units sold over the same number of days just before the order date, for the same "
                  "store and department, with one run_sql query on m5_sales (last_period_units). "
                  "Reply ONLY with JSON: {\"verdict\": \"approve\"|\"adjust\"|\"needs_human\", \"issues\": [..], "
                  "\"adjustments\": [..], \"evidence\": [..], \"checks\": {\"order_units\": n, \"q90_units\": n, "
                  "\"last_period_units\": n}}. The size of an order is not a reason to escalate: a big store "
                  "orders big. Choose needs_human only when (a) the recommended total is more than 1.3 times "
                  "the q90 total, (b) it is more than 1.5 times last_period_units, or (c) flagged lines remain "
                  "that you cannot explain with evidence (an event uplift, a price drop, a new item). Say which "
                  "rule fired, with its numbers. Otherwise approve, or adjust with the change and its reason.",
    },
    "drafter": {
        "model": config.MODEL_SUBAGENT,
        "tools": ["draft_order"],
        "system": "You are the drafter. You write pending purchase orders with draft_order, one per store (and "
                  "department if given). The summary is one sentence with the quantity and its range, e.g. 'Order "
                  "up to 4,800 units (q90) instead of 4,200 at the median because of the Super Bowl on Sunday'. "
                  "You never approve anything.",
    },
}

ORCH_SYSTEM = f"""You are the orchestrator of an inventory desk for 10 Walmart stores (M5 data).
Your job: turn Timestral forecasts into restocking decisions a buyer would sign, and say so early.
Today is the day after the last observed day the user gives you (default {config.M5_LAST_OBSERVED}).

Rules:
- First reply with ONLY a JSON plan: {{"goal": "...", "scope": {{"stores": [...], "dept": "...", "cutoff": "YYYY-MM-DD", "model_size": "..."}}, "steps": [{{"agent": "...", "task": "..."}}]}}.
  Agents: data_agent, forecast_agent, planner, critic, drafter.
- Then execute by calling delegate tools, one step at a time, passing run ids explicitly in each task.
- All forecast numbers come from forecast_agent (Timestral). Never invent numbers; quote tool outputs.
- Pass real run ids (fc-..., rx-...) between steps, never labels you made up. Orders need an item_store forecast.
- If a subagent reports a tool error, fix the call once (right run id, level item_store); if it fails again, ask_human.
- Always run the critic before the drafter. If the critic says needs_human, or anything is risky, call ask_human with one clear question and stop.
- Orders are only drafted as pending. Never say an order was placed.
- Final answer (plain text, short): the decision in one sentence with its range, like
  "Order up to 4,800 units for CA_3 FOODS_3 (q90) instead of 4,200 at the median because the Super Bowl falls in the window; 3,100 is enough everywhere else",
  then 2-4 bullet reasons with numbers, the main uncertainty, and the pending order ids.
"""

ORCH_TOOLS = [
    tools.fn("delegate", "Hand one task to a sub-agent and get its report back.",
             {"agent": {"type": "string", "enum": list(SUBAGENTS)}, "task": {"type": "string"}}, ["agent", "task"]),
    tools.fn("ask_human", "Stop and ask the human operator a question before doing anything risky.",
             {"question": {"type": "string"}, "why": {"type": "string"}}, ["question"]),
]

RUNS: dict[str, dict] = {}   # live state for the UI
_REPLY_LOCK = threading.Lock()


def run_subagent(name: str, task: str, log: RunLog, max_turns: int = 6) -> str:
    spec = SUBAGENTS[name]
    with langfuse.start_as_current_observation(name=name, as_type="agent", input={"task": task}) as span:
        messages = [{"role": "system", "content": spec["system"]}, {"role": "user", "content": task}]
        schemas = [tools.SCHEMAS[t] for t in spec["tools"]]
        final = ""
        for _ in range(max_turns):
            msg = chat(name, spec["model"], messages, log, tools=schemas)
            messages.append(msg)
            if not msg.tool_calls:
                final = text(msg)
                break
            for tc in msg.tool_calls:
                args = parse_args(tc)
                out = tools.call(tc.function.name, args, name, log) if tc.function.name in spec["tools"] \
                    else {"error": f"{name} has no tool {tc.function.name}"}
                messages.append({"role": "tool", "tool_call_id": tc.id, "name": tc.function.name,
                                 "content": json.dumps(out, default=str)[:30000]})
        else:
            msg = chat(name, spec["model"], messages + [{"role": "user", "content": "Summarise your findings now."}], log)
            final = text(msg)
        span.update(output=final)
    log.add(name, "report", name, input=task, output=final)
    return final


def _persist_run(state: dict, status: str) -> None:
    log: RunLog = state["log"]
    log.flush()
    try:
        db.client().insert_df("agent_runs", pd.DataFrame([{
            "run_id": state["run_id"], "started_at": state["started_at"],
            "finished_at": datetime.now(timezone.utc), "question": state["question"],
            "plan": json.dumps(state.get("plan") or {}), "answer": state.get("answer") or "",
            "status": status, "trace_id": state.get("trace_id") or "",
            "trace_url": state.get("trace_url") or "", "cost_usd": log.cost,
            "input_tokens": log.tokens_in, "output_tokens": log.tokens_out,
            "latency_s": active_seconds(state),
        }]))
    except Exception as e:
        print("agent_runs insert failed:", e)
    # already written; keep them for the UI and let a resumed run write only new steps
    state.setdefault("_all_steps", []).extend(
        {k: (v.isoformat() if isinstance(v, datetime) else v) for k, v in s.items()} for s in log.steps)
    log.steps.clear()


def _loop(state: dict, max_turns: int = 14) -> str:
    """Run the orchestrator; return the outcome ('done' or 'awaiting_human').

    It does not touch state['status']: _execute publishes the outcome only once the
    evals, the trace flush and the ClickHouse writes are finished (the UI stops polling,
    and reply() may resume, as soon as the status leaves 'running')."""
    log: RunLog = state["log"]
    messages = state["messages"]
    if state.get("plan") is None:
        # 1) the plan, as JSON, before any tool runs: shown in the UI and the trace
        with langfuse.start_as_current_observation(name="orchestrator.plan", as_type="chain") as span:
            msg = chat("orchestrator", config.MODEL_ORCHESTRATOR, messages, log,
                       response_format={"type": "json_object"}, max_tokens=4000)
            plan = json_reply(msg)
            span.update(output=plan)
        state["plan"] = plan
        log.add("orchestrator", "plan", "plan", output=plan)
        messages.append({"role": "assistant", "content": text(msg)})
        messages.append({"role": "user", "content": "Execute this plan now with the delegate tool, one step at a time."})
    # 2) delegate step by step until a final answer or a question for the human
    for _ in range(max_turns):
        msg = chat("orchestrator", config.MODEL_ORCHESTRATOR, messages, log, tools=ORCH_TOOLS, max_tokens=6000)
        messages.append(msg)
        if not msg.tool_calls:
            state["answer"] = text(msg)
            return "done"
        # Mistral may return several tool calls in one message, and every call needs a tool
        # response before the next request. If one of them is ask_human, nothing else runs:
        # the other calls are answered as skipped and the first ask_human waits for the human.
        ask = next((tc for tc in msg.tool_calls if tc.function.name == "ask_human"), None)
        if ask is not None:
            for tc in msg.tool_calls:
                if tc is not ask:
                    messages.append({"role": "tool", "tool_call_id": tc.id, "name": tc.function.name,
                                     "content": "skipped: waiting for the human operator's answer"})
            args = parse_args(ask)
            state["question_to_human"] = args.get("question", "")
            log.add("orchestrator", "ask_human", "ask_human", input=args)
            # reply() appends its tool message last, after the skipped ones above
            state["pending_tool_call"] = {"id": ask.id, "name": ask.function.name}
            return "awaiting_human"
        for tc in msg.tool_calls:
            args = parse_args(tc)
            if tc.function.name == "delegate":
                report = run_subagent(args.get("agent", ""), args.get("task", ""), log) \
                    if args.get("agent") in SUBAGENTS else f"unknown agent {args.get('agent')}"
            else:
                report = f"unknown tool {tc.function.name}"
            messages.append({"role": "tool", "tool_call_id": tc.id, "name": tc.function.name, "content": report[:30000]})
    state["answer"] = state.get("answer") or "Stopped after the maximum number of steps; see the trace."
    return "done"


def _execute(state: dict, root_input: dict) -> None:
    outcome = "error"
    # Time machine: a ContextVar is not inherited by a new thread, so the as-of date is set here,
    # inside the thread that runs the agents. Every tool call below then sees only that past.
    as_of = state.get("as_of")
    as_of_token = timemachine.AS_OF.set(as_of)
    try:
        with langfuse.start_as_current_observation(
            name="inventory-desk", as_type="agent", input=root_input,
            trace_context={"trace_id": state["trace_id"]},
        ) as root:
            with propagate_attributes(trace_name="inventory-desk", session_id=state["run_id"],
                                      tags=["ahead-of-time", state.get("trigger", "question")]
                                           + (["time-machine"] if as_of else []),
                                      metadata={"run_id": state["run_id"], **({"as_of": as_of} if as_of else {})}):
                try:
                    outcome = _loop(state)
                except Exception as e:
                    outcome = "error"
                    state["answer"] = f"{type(e).__name__}: {e}"
                root.update(output={"status": outcome, "answer": state.get("answer"),
                                    "question_to_human": state.get("question_to_human")})
                if outcome == "done":
                    try:
                        from . import evals
                        state["scores"] = evals.score_run(state)   # posts cost_usd with the other scores
                    except Exception as e:
                        state["scores"] = {"error": str(e)}
                elif outcome == "error":
                    # No score_run for a failed run, so its cost is posted here, once. A run that
                    # stops to ask the human posts nothing yet: the resumed run scores the total.
                    root.score_trace(name="cost_usd", value=float(state["log"].cost))
        langfuse.flush()
        try:
            state["trace_url"] = langfuse.get_trace_url(trace_id=state["trace_id"])
        except Exception:
            state["trace_url"] = None
        _persist_run(state, outcome)
    except Exception as e:  # tracing or persistence failed; never leave the run stuck in "running"
        print("run finalisation failed:", e)
    finally:
        timemachine.AS_OF.reset(as_of_token)
        pause_clock(state)   # the human's thinking time is not the desk's latency
        # Last step: only now may the UI stop polling or a human reply resume the run.
        state["status"] = outcome


def start(question: str, trigger: str = "question", background: bool = True,
          as_of: str | None = None) -> dict:
    """as_of='YYYY-MM-DD' runs the desk in the time machine: the agents' tools see sales and
    forecasts only up to that day (see aot.timemachine), and stay there if a human reply resumes it."""
    if as_of:
        as_of = date.fromisoformat(as_of).isoformat()
    run_id = f"run-{uuid.uuid4().hex[:8]}"
    state = {
        "run_id": run_id, "question": question, "trigger": trigger, "status": "running", "as_of": as_of,
        "started_at": datetime.now(timezone.utc), "t0": time.time(), "plan": None,
        "active_s": 0.0, "segment_t0": time.time(),
        "trace_id": langfuse.create_trace_id(seed=run_id), "log": RunLog(run_id),
        "messages": [{"role": "system", "content": ORCH_SYSTEM}, {"role": "user", "content": question}],
    }
    RUNS[run_id] = state
    if background:
        threading.Thread(target=_execute, args=(state, {"question": question}), daemon=True).start()
    else:
        _execute(state, {"question": question})
    return state


def reply(run_id: str, answer: str, background: bool = True) -> dict:
    """The human answers the orchestrator's question; the run resumes in the same trace."""
    state = RUNS[run_id]
    with _REPLY_LOCK:  # two quick replies must not both resume the run
        if state["status"] != "awaiting_human":
            raise ValueError("run is not waiting for a human")
        state["status"] = "running"
        resume_clock(state)
        pc = state.pop("pending_tool_call")
    state["messages"].append({"role": "tool", "tool_call_id": pc["id"], "name": pc["name"],
                              "content": f"Human operator answered: {answer}"})
    state["log"].add("human", "reply", "reply", output=answer)
    if background:
        threading.Thread(target=_execute, args=(state, {"human_reply": answer}), daemon=True).start()
    else:
        _execute(state, {"human_reply": answer})
    return state


def weekly_trigger(store: str = "CA_3", dept: str = "FOODS_3", cutoff: str = config.M5_LAST_OBSERVED) -> str:
    """The proactive trigger: a new week closed, scan the next 10 days and ask the team to act early."""
    ev = tools.calendar_events(cutoff, str(pd.Timestamp(cutoff) + pd.Timedelta(days=10)))["data"]
    named = sorted({e.get("event_name_1") for e in ev if e.get("event_name_1")})
    return (f"Weekly replenishment trigger. Sales are in through {cutoff}. Upcoming in the next 10 days: "
            f"{', '.join(named) if named else 'no named events'} (plus SNAP days). Plan the order for store {store}, "
            f"department {dept}: forecast with Timestral, prescribe order-up-to levels, have the critic check them, "
            f"and draft the order for approval. Tell me early if anything needs attention.")


def public_state(state: dict) -> dict:
    keep = ["run_id", "question", "status", "plan", "answer", "question_to_human", "trace_id", "trace_url",
            "scores", "as_of"]
    out = {k: state.get(k) for k in keep}
    log: RunLog = state["log"]
    out["cost_usd"] = round(log.cost, 5)
    out["tokens"] = {"input": log.tokens_in, "output": log.tokens_out}
    out["elapsed_s"] = round(active_seconds(state), 1)
    out["steps"] = state.get("_all_steps", []) + [
        {k: (v.isoformat() if isinstance(v, datetime) else v) for k, v in s.items()} for s in log.steps]
    return out


if __name__ == "__main__":
    import sys
    q = " ".join(sys.argv[1:]) or weekly_trigger()
    st = start(q, background=False)
    print(json.dumps(public_state(st), indent=1, default=str)[:6000])
