"""Sealed forecast receipts: prove a forecast was written before anyone saw the answer.

`seal` asks ClickHouse for a SHA-256 over every quantile of a forecast run (sorted, so the
digest does not depend on storage order), writes receipts/<run_id>.json and commits it to git.
The commit time on GitHub is the public timestamp. `verify` recomputes the digest later, for
example at judging time after the holdout is opened, and checks it still matches.

    uv run python -m aot.receipt seal --forecast-run fc-209M-2016-05-22-xxxx [--push]
    uv run python -m aot.receipt verify --forecast-run fc-209M-2016-05-22-xxxx
"""
from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime, timezone

from . import config, db

RECEIPTS = config.ROOT / "receipts"


def digest_sql(run_id: str) -> str:
    return f"""
SELECT
  count() AS rows,
  uniqExact(store_id, item_id) AS series,
  min(target_date) AS first_day, max(target_date) AS last_day,
  any(model) AS model, any(cutoff) AS cutoff, min(made_at) AS made_at,
  lower(hex(SHA256(arrayStringConcat(arraySort(groupArray(
      concat(store_id, '|', item_id, '|', toString(target_date), '|',
             arrayStringConcat(arrayMap(x -> toString(round(x, 3)), q), ','))
  )), '\\n')))) AS sha256
FROM forecasts WHERE run_id = {run_id!r}"""


def compute(run_id: str) -> dict:
    df = db.q(digest_sql(run_id))
    r = df.iloc[0].to_dict()
    if not r["rows"]:
        raise ValueError(f"no rows for {run_id}")
    return {k: (str(v) if not isinstance(v, (int, float)) else v) for k, v in r.items()}


def seal(run_id: str, push: bool = False) -> dict:
    rec = {"forecast_run_id": run_id, **compute(run_id), "sealed_at": datetime.now(timezone.utc).isoformat(),
           "how_to_verify": f"uv run python -m aot.receipt verify --forecast-run {run_id}"}
    RECEIPTS.mkdir(exist_ok=True)
    path = RECEIPTS / f"{run_id}.json"
    path.write_text(json.dumps(rec, indent=2, default=str))
    subprocess.run(["git", "add", str(path)], cwd=config.ROOT, check=True)
    subprocess.run(["git", "commit", "-m", f"Seal forecast {run_id}: sha256 {rec['sha256'][:16]}",
                    "-m", "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"],
                   cwd=config.ROOT, check=True)
    if push:
        subprocess.run(["git", "push", "-q"], cwd=config.ROOT, check=True)
    rec["commit"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=config.ROOT, capture_output=True,
                                   text=True).stdout.strip()
    return rec


def verify(run_id: str) -> dict:
    sealed = json.loads((RECEIPTS / f"{run_id}.json").read_text())
    now = compute(run_id)
    return {"forecast_run_id": run_id, "sealed_sha256": sealed["sha256"], "current_sha256": now["sha256"],
            "match": sealed["sha256"] == now["sha256"], "sealed_at": sealed["sealed_at"], "rows": now["rows"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["seal", "verify"])
    ap.add_argument("--forecast-run", required=True)
    ap.add_argument("--push", action="store_true")
    a = ap.parse_args()
    out = seal(a.forecast_run, a.push) if a.cmd == "seal" else verify(a.forecast_run)
    print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
