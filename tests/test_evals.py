"""Deterministic scorers of aot.evals on fake runs. No network.

    uv run python tests/test_evals.py      (or: uv run pytest tests/test_evals.py)
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aot import evals  # noqa: E402
from aot.llm import RunLog  # noqa: E402


def fake_state(answer: str, steps: list[tuple], persisted: int = 0) -> dict:
    """steps: (agent, kind, name, output). The first `persisted` go to _all_steps like a resumed run."""
    log = RunLog("run-test")
    for agent, kind, name, out in steps:
        log.add(agent, kind, name, output=out)
    state = {"run_id": "run-test", "trace_id": "t" * 32, "answer": answer, "question": "q", "log": log}
    if persisted:
        state["_all_steps"] = log.steps[:persisted]
        log.steps = log.steps[persisted:]
    return state


FORECAST_OK = ("forecast_agent", "tool", "forecast",
               {"run_id": "fc-28M-abc", "n_series": 823, "top10_next7_days": [{"next7_q50": 4213.6, "next7_q90": 4796.2}]})
PRESCRIBE = ("planner", "tool", "prescribe", {"units_order_up_to": 4512, "value_usd": 18234.55, "median_uplift": 0.153})
CRITIC = ("critic", "report", "critic", '{"verdict": "approve", "issues": []}')
DRAFT = ("drafter", "tool", "draft_order", {"order_id": "po-1a2b3c4d", "units": 4512, "value_usd": 18234.55})


def test_answer_numbers_skips_dates_years_ids():
    nums = evals.answer_numbers(
        "On 2016-05-23 (year 2016) order 4,800 units for CA_3 FOODS_3 with timestral-28M run fc-28M-abc, "
        "q90 range 4,200-4,800, cost $18,234.55, lift +15%, 3 days, po-1a2b3c4d.")
    assert [t for t, _, _ in nums] == ["4,800", "4,200", "4,800", "$18,234.55", "+15%"], nums
    assert nums[3][1] == 18234.55 and nums[4][2] is True


def test_numbers_grounded_all_found():
    s = fake_state("Order up to 4,800 units (q90) instead of 4,214 at the median; value $18,235; Super Bowl lift 15.3%.",
                   [FORECAST_OK, PRESCRIBE])
    v, comment = evals.numbers_grounded(s)
    assert v == 1.0, comment


def test_numbers_grounded_catches_invented_number():
    s = fake_state("Order 4,512 units worth $18,234.55, about 9,999 more than last week.", [FORECAST_OK, PRESCRIBE])
    v, comment = evals.numbers_grounded(s)
    assert abs(v - 2 / 3) < 1e-3, (v, comment)
    assert "9,999" in comment


def test_numbers_grounded_reads_persisted_steps_and_reports():
    s = fake_state("Median 4,214, q90 4,796.", [FORECAST_OK, ("forecast_agent", "report", "forecast_agent", "ok")],
                   persisted=1)
    assert evals.numbers_grounded(s)[0] == 1.0
    # llm steps do not count as evidence
    s2 = fake_state("We need 7,777 units.", [("planner", "llm", "m", "7,777")])
    assert evals.numbers_grounded(s2)[0] == 0.0
    assert evals.numbers_grounded(fake_state("Nothing to order.", []))[0] == 1.0


def test_cites_range():
    assert evals.cites_range(fake_state("Order up to 4,800 units (q90) instead of 4,200 at the median.", []))[0] == 1
    assert evals.cites_range(fake_state("Median demand 4,200; 80% interval 3,900 to 4,800.", []))[0] == 1
    assert evals.cites_range(fake_state("Order 4,800 units at the median.", []))[0] == 0
    assert evals.cites_range(fake_state("Use the q50 and the q90.", []))[0] == 0  # no figures


def test_used_timestral():
    assert evals.used_timestral(fake_state("", [FORECAST_OK]))[0] == 1
    err = ("forecast_agent", "tool", "forecast", {"error": "too many series"})
    assert evals.used_timestral(fake_state("", [err]))[0] == 0
    assert evals.used_timestral(fake_state("", [err, FORECAST_OK]))[0] == 1
    assert evals.used_timestral(fake_state("", [PRESCRIBE]))[0] == 0
    # output cut at 20k chars and not valid JSON any more still counts as a success
    cut = ("forecast_agent", "tool", "forecast", json.dumps({"run_id": "x", "pad": "y" * 30000}))
    assert evals.used_timestral(fake_state("", [cut]))[0] == 1


def test_critic_before_drafter():
    assert evals.critic_before_drafter(fake_state("", [PRESCRIBE, CRITIC, DRAFT]))[0] == 1
    assert evals.critic_before_drafter(fake_state("", [PRESCRIBE, DRAFT, CRITIC]))[0] == 0
    assert evals.critic_before_drafter(fake_state("", [PRESCRIBE, DRAFT]))[0] == 0
    assert evals.critic_before_drafter(fake_state("", [PRESCRIBE, CRITIC]))[0] == 1
    assert evals.critic_before_drafter(fake_state("", [PRESCRIBE]))[0] is None
    # critic in the persisted part (before a human reply), draft after resume
    assert evals.critic_before_drafter(fake_state("", [CRITIC, DRAFT], persisted=1))[0] == 1


def test_backtest_headline():
    bt = {"backtest_id": "bt-1",
          "forecast_metrics": [{"segment": "cat:FOODS", "wql_timestral": 0.9, "coverage_80": 0.5},
                               {"segment": "all", "wql_timestral": 0.61, "coverage_80": 0.78}],
          "policy_costs": [{"segment": "all", "policy": "timestral_newsvendor", "total_cost_usd": 800.0},
                           {"segment": "all", "policy": "naive_last_period", "total_cost_usd": 1000.0},
                           {"segment": "all", "policy": "moving_avg_safety_stock", "total_cost_usd": 900.0},
                           {"segment": "cat:FOODS", "policy": "naive_last_period", "total_cost_usd": 5.0}]}
    rows = {n: v for n, v, _ in evals.backtest_headline(bt)}
    assert rows["wql_timestral"] == 0.61 and rows["coverage_80"] == 0.78
    assert rows["cost_saving_pct_vs_naive_last_period"] == 20.0
    assert abs(rows["cost_saving_pct_vs_moving_avg_safety_stock"] - 11.111) < 1e-3
    assert {n for n, _, _ in evals.backtest_headline({"forecast_metrics": []})} == set()


def test_score_run_offline():
    """Full score_run without the judge; Langfuse/ClickHouse failures must not raise."""
    s = fake_state("Order up to 4,800 units (q90) instead of 4,214 at the median.", [FORECAST_OK, CRITIC, DRAFT])
    s["t0"] = 0.0
    evals.store_scores = lambda *a, **k: None  # keep the test off the network
    out = evals.score_run(s, judge=False)
    assert out["numbers_grounded"] == 1.0 and out["cites_range"] == 1
    assert out["used_timestral"] == 1 and out["critic_before_drafter"] == 1
    assert "cost_usd" in out and "latency_s" in out and "planner_signoff" not in out


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for name, f in tests:
        f()
        print("ok", name)
    print(f"{len(tests)} tests passed")
