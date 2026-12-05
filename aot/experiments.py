"""Langfuse dataset of past decision points, replayed as experiments scored in dollars.

Each dataset item is a moment a buyer had to order ahead of a known event (Super Bowl, Easter,
Thanksgiving...). An experiment replays the desk at that moment through the time machine
(future locked in ClickHouse) and scores what the order would have cost against actual sales.
Comparing experiments answers questions like "is Timestral-209M worth its compute over 28M?"
with money instead of opinions.

    uv run python -m aot.experiments dataset
    uv run python -m aot.experiments run --model 28M  --store CA_3 --dept FOODS_3
    uv run python -m aot.experiments run --model 209M --store CA_3 --dept FOODS_3
"""
from __future__ import annotations

import argparse
import json

from langfuse import Evaluation

from . import timemachine
from .llm import langfuse

DATASET = "decision-points"


def ensure_dataset() -> None:
    try:
        langfuse.create_dataset(name=DATASET, description="Days a buyer had to order ahead of a known event (M5). "
                                "Replayed with the future locked in ClickHouse; scored in dollars.")
    except Exception:
        pass  # already exists
    for p in timemachine.DECISION_POINTS:
        langfuse.create_dataset_item(
            dataset_name=DATASET, id=f"dp-{p['event'].replace(' ', '').replace(chr(39), '')}-{p['date']}",
            input={"event": p["event"], "event_date": p["date"], "as_of": timemachine.as_of_for(p["date"])},
            metadata={"days_before": timemachine.DAYS_BEFORE})
    langfuse.flush()


def _num(d, *path):
    for k in path:
        d = (d or {}).get(k)
    return float(d) if d is not None else None


def saving_vs_moving_avg(*, output, **kw):
    v = (output or {}).get("saving_vs_moving_avg_pct")
    return Evaluation(name="saving_vs_moving_avg_pct", value=float(v) if v is not None else 0.0,
                      comment="% fewer dollars lost than a 28-day moving average + safety stock")


def saving_vs_naive(*, output, **kw):
    v = (output or {}).get("saving_vs_naive_pct")
    return Evaluation(name="saving_vs_naive_pct", value=float(v) if v is not None else 0.0)


def dollars_lost(*, output, **kw):
    return Evaluation(name="dollars_lost", value=_num(output, "cost_usd", "timestral_newsvendor") or 0.0,
                      comment="stockout margin + overstock cost over the 10-day window")


def fill_rate(*, output, **kw):
    return Evaluation(name="fill_rate", value=_num(output, "fill_rate", "timestral_newsvendor") or 0.0)


def run(model_size: str, store: str, dept: str) -> dict:
    ensure_dataset()
    ds = langfuse.get_dataset(DATASET)

    def task(*, item, **kw):
        inp = item.input
        return timemachine.replay(inp["event"], inp["event_date"], store, dept, model_size)

    res = ds.run_experiment(
        name=f"timestral-{model_size}-{store}-{dept}",
        description=f"Replay of every decision point for {store} {dept} with Timestral-{model_size} + newsvendor",
        task=task, evaluators=[saving_vs_moving_avg, saving_vs_naive, dollars_lost, fill_rate],
        max_concurrency=1,  # Timestral runs on a laptop CPU
        metadata={"model_size": model_size, "store": store, "dept": dept},
    )
    langfuse.flush()
    rows = [{"event": r.item.input["event"] if hasattr(r.item, "input") else r.item["input"]["event"],
             **{e.name: e.value for e in r.evaluations}} for r in res.item_results]
    return {"experiment": res.name, "run_name": res.run_name,
            "url": getattr(res, "dataset_run_url", None), "items": rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("dataset")
    r = sub.add_parser("run")
    r.add_argument("--model", default="28M")
    r.add_argument("--store", default="CA_3")
    r.add_argument("--dept", default="FOODS_3")
    a = ap.parse_args()
    timemachine.create_views()
    if a.cmd == "dataset":
        ensure_dataset()
        print("dataset ready:", DATASET)
    else:
        print(json.dumps(run(a.model, a.store, a.dept), indent=1, default=str))


if __name__ == "__main__":
    main()
