"""Offline tests for aot.server: no ClickHouse, Langfuse or Mistral needed.

    uv run python tests/test_server.py          # plain runner (pytest is not a dependency)
    uv run --with pytest pytest tests/          # also works
"""
from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
from fastapi.testclient import TestClient

from aot import server

client = TestClient(server.app)


class FakeDB:
    """Stands in for aot.db.q / aot.db.client: answers by matching a substring of the SQL."""

    def __init__(self, answers: dict[str, pd.DataFrame]):
        self.answers = answers
        self.calls: list[tuple[str, dict]] = []
        self.inserts: list[tuple[str, pd.DataFrame]] = []

    def q(self, sql, **params):
        self.calls.append((sql, params))
        for key, df in self.answers.items():
            if key in sql:
                return df.copy()
        return pd.DataFrame()

    def client(self):
        fake = self

        class C:
            def insert_df(self, table, df):
                fake.inserts.append((table, df))
        return C()


def with_db(fake: FakeDB):
    server.db.q, server.db.client = fake.q, fake.client


# ------------------------------------------------------------------ static + validation
def test_index_served():
    r = client.get("/")
    assert r.status_code == 200 and "Ahead of Time" in r.text and "/api/runs/" in r.text


def test_meta():
    r = client.get("/api/meta").json()
    assert "CA_3" in r["stores"] and r["default_dept"] == "FOODS_3"


def test_bad_ids_rejected_before_sql():
    fake = FakeDB({})
    with_db(fake)
    bad = [
        "/api/runs/x'; DROP TABLE orders --",
        "/api/runs/RUN-abc",
        "/api/prescriptions/rx-1' OR 1=1",
        "/api/series?forecast_run_id=fc-1&store_id=CA_9&item_id=FOODS_3_001",
        "/api/series?forecast_run_id=fc-1&store_id=CA_3&item_id=FOODS_3_001'--",
        "/api/series?forecast_run_id=bad id&store_id=CA_3&item_id=FOODS_3_001",
        "/api/backtest/latest?backtest_id=bt-1;x",
        "/api/orders?status=a'b",
    ]
    for path in bad:
        assert client.get(path).status_code == 422, path
    assert client.post("/api/orders/po-1'--/approve").status_code == 422
    assert client.post("/api/weekly", json={"store": "CA_3'", "dept": "FOODS_3"}).status_code == 422
    assert client.post("/api/weekly", json={"store": "CA_3", "dept": "FOODS_9"}).status_code == 422
    assert client.post("/api/ask", json={"question": ""}).status_code == 422
    assert client.post("/api/runs/run-abc/reply", json={"answer": ""}).status_code == 422
    assert fake.calls == [], "no SQL may run for invalid input"


def test_unknown_live_run_reply_404():
    assert client.post("/api/runs/run-deadbeef/reply", json={"answer": "yes"}).status_code == 404


# ------------------------------------------------------------------ pure helpers
def test_run_ids_in_steps():
    steps = [
        {"name": "forecast", "output": '{"run_id": "fc-209M-2016-05-22-1a2b3c4d", "sql": "SELECT"}'},
        {"name": "prescribe", "output": '{"prescription_run_id": "rx-00000001"}'},
        {"name": "prescribe", "output": '{"prescription_run_id": "rx-0000abcd", "truncated...'},
        {"name": "draft_order", "output": '{"order_id": "po-12345678", "status": "pending_approval"}'},
        {"name": "report", "output": "drafted po-12345678 from rx-0000abcd"},
    ]
    r = server.run_ids_in_steps(steps)
    assert r == {"rx_run_id": "rx-0000abcd", "forecast_run_id": "fc-209M-2016-05-22-1a2b3c4d",
                 "order_ids": ["po-12345678"]}
    assert server.run_ids_in_steps([]) == {"rx_run_id": None, "forecast_run_id": None, "order_ids": []}


def backtest_rows():
    base = {"backtest_id": "bt-1", "made_at": "2026-12-05", "forecast_run_id": "fc-28M-2016-04-24-aaaa0000",
            "cutoff": "2016-04-24", "model": "timestral-28M"}
    rows = [("coverage_80", "all", 0.78), ("wql_timestral", "all", 0.61), ("wql_timestral", "cat:FOODS", 0.55),
            ("total_cost_usd", "all|timestral_newsvendor", 800.0), ("total_cost_usd", "all|timestral_median", 950.0),
            ("total_cost_usd", "all|naive_last_period", 1300.0), ("total_cost_usd", "all|moving_avg_safety_stock", 1000.0),
            ("fill_rate", "all|timestral_newsvendor", 0.93), ("total_cost_usd", "cat:FOODS|naive_last_period", 700.0)]
    return pd.DataFrame([{**base, "metric": m, "segment": s, "value": v} for m, s, v in rows])


def test_pivot_backtest():
    b = server.pivot_backtest(backtest_rows())
    h = b["headline"]
    assert h["best_baseline"] == "moving_avg_safety_stock"   # the median is ours, not a baseline
    assert h["saving_usd"] == 200.0 and abs(h["saving_pct"] - 0.2) < 1e-9
    assert h["coverage_80"] == 0.78 and h["coverage_nominal"] == 0.8
    assert b["forecast_metrics"][0]["segment"] == "all"
    first_all = [r for r in b["policy_costs"] if r["segment"] == "all"][0]
    assert first_all["policy"] == "timestral_newsvendor" and first_all["fill_rate"] == 0.93
    assert server.pivot_backtest(pd.DataFrame())["headline"] is None


def test_decided_order_row_wins_replacing_merge_tree():
    cur = {"order_id": "po-1", "created_at": datetime(2026, 1, 1, tzinfo=timezone.utc), "status": "pending_approval",
           "decided_by": "", "decided_at": None}
    now = datetime(2026, 1, 2, tzinfo=timezone.utc)
    row = server.decided_order_row(cur, "approved", "human-ui", now)
    assert row["status"] == "approved" and row["decided_by"] == "human-ui" and row["decided_at"] == now
    assert row["created_at"] > cur["created_at"] and cur["status"] == "pending_approval"


# ------------------------------------------------------------------ endpoints on a fake DB
def test_backtest_endpoint():
    with_db(FakeDB({"argMaxIf": pd.DataFrame([{"with_cost": "bt-1", "newest": "bt-2"}]),
                    "FROM backtest_results WHERE": backtest_rows()}))
    r = client.get("/api/backtest/latest")
    assert r.status_code == 200, r.text
    assert r.json()["headline"]["saving_usd"] == 200.0


def test_orders_approve_flow():
    pending = pd.DataFrame([{c: None for c in server.ORDER_COLS}])
    pending.loc[0, ["order_id", "status", "trace_id"]] = ["po-12345678", "pending_approval", ""]
    pending["created_at"] = pd.Timestamp("2026-12-05T10:00:00Z")
    fake = FakeDB({"FROM orders FINAL": pending})
    with_db(fake)
    r = client.post("/api/orders/po-12345678/approve")
    assert r.status_code == 200, r.text
    table, df = fake.inserts[0]
    assert table == "orders" and df["status"].iloc[0] == "approved" and df["decided_by"].iloc[0] == "human-ui"
    assert list(df.columns) == server.ORDER_COLS
    assert "FINAL" in fake.calls[0][0] and fake.calls[0][1] == {"oid": "po-12345678"}
    # already decided -> 409
    done = pending.assign(status="approved")
    with_db(FakeDB({"FROM orders FINAL": done}))
    assert client.post("/api/orders/po-12345678/reject").status_code == 409
    with_db(FakeDB({}))
    assert client.post("/api/orders/po-00000000/reject").status_code == 404


def test_prescription_and_series():
    by = pd.DataFrame([{"store_id": "CA_3", "cat_id": "FOODS", "lines": 2, "units_median": 100.0, "units_q90": 140.0,
                        "units_order_up_to": 120, "value_usd_median": 300.0, "value_usd": 360.0,
                        "critical_ratio": 0.714, "flagged_lines": 1}])
    head = pd.DataFrame([{"forecast_run_id": "fc-209M-2016-05-22-1a2b3c4d", "order_date": "2016-05-22",
                          "protection_days": 10, "policy": "timestral_newsvendor_rho0.3"}])
    top = pd.DataFrame([{"store_id": "CA_3", "item_id": "FOODS_3_090", "cat_id": "FOODS", "units_median": 50.0,
                         "units_q90": 70.0, "order_up_to": 60, "value_usd": 180.0, "flags": ["event_in_window"]}])
    with_db(FakeDB({"GROUP BY store_id, cat_id": by, "any(forecast_run_id)": head, "LIMIT 25": top}))
    p = client.get("/api/prescriptions/rx-0000abcd").json()
    assert p["totals"]["units_order_up_to"] == 120 and p["forecast_run_id"].startswith("fc-")
    assert p["top_items"][0]["item_id"] == "FOODS_3_090"

    fc = pd.DataFrame({"date": pd.to_datetime(["2016-05-23", "2016-05-24"]), "horizon": [1, 2],
                       "q10": [1.0, 1.5], "q50": [3.0, 3.5], "q90": [6.0, 7.0],
                       "cutoff": pd.to_datetime(["2016-05-22"] * 2), "model": ["timestral-209M"] * 2})
    hist = pd.DataFrame({"date": pd.to_datetime(["2016-05-21", "2016-05-22", "2016-05-23"]), "units": [2, 4, 5]})
    with_db(FakeDB({"FROM forecasts": fc, "FROM m5_sales": hist}))
    s = client.get("/api/series", params={"forecast_run_id": "fc-209M-2016-05-22-1a2b3c4d",
                                          "store_id": "CA_3", "item_id": "FOODS_3_090"}).json()
    assert s["cutoff"] == "2016-05-22" and len(s["history"]) == 2 and s["actuals_after_cutoff"][0]["units"] == 5
    assert s["forecast"][0] == {"date": "2016-05-23", "horizon": 1, "q10": 1.0, "q50": 3.0, "q90": 6.0}


def test_clickhouse_down_is_503():
    def boom(*a, **k):
        raise ConnectionError("host secret-host.example")
    server.db.q = boom
    r = client.get("/api/prescriptions/rx-0000abcd")
    assert r.status_code == 503 and "secret-host" not in r.text
    r = client.get("/api/runs")
    assert r.status_code == 200 and r.json()["error"]


def test_budget_error_hides_message():
    import types
    fake = types.SimpleNamespace(summary=lambda: {"status": "error", "error": "OperationalError: host secret-host"})
    saved = sys.modules.get("aot.budget")
    sys.modules["aot.budget"] = fake
    import aot
    saved_attr = getattr(aot, "budget", None)
    aot.budget = fake
    try:
        r = client.get("/api/budget")
        assert r.status_code == 503 and "OperationalError" in r.text and "secret-host" not in r.text
        fake.summary = lambda: {"status": "ok", "total_cost_usd": 0.1}
        assert client.get("/api/budget").json()["total_cost_usd"] == 0.1
    finally:
        if saved is not None:
            sys.modules["aot.budget"] = saved
        if saved_attr is not None:
            aot.budget = saved_attr


if __name__ == "__main__":
    orig_q, orig_client = server.db.q, server.db.client
    failed = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("ok  ", name)
            except Exception as e:
                failed += 1
                print("FAIL", name, type(e).__name__, e)
            finally:
                server.db.q, server.db.client = orig_q, orig_client
    sys.exit(1 if failed else 0)
