# Ahead of Time

An inventory desk for the 10 Walmart stores of M5. Timestral forecasts demand, Mistral Large 4 runs a
small team of agents that turns the forecast into an order, and a person approves it before anything
goes out. Built for the Mistral x ClickHouse "Ahead of Time" hackathon (Paris, 5 December 2026).

See [docs/PROJECT_DESCRIPTION.md](docs/PROJECT_DESCRIPTION.md) for the short pitch.

## Results

<!-- RESULTS:START -->
Backtest at cutoff 2016-04-24 (28 days the model never saw), focus scope CA_3 / FOODS_3, 823 series,
Timestral-28M on history only:

| | Timestral | Empirical 28-day quantiles | Seasonal naive |
|---|---|---|---|
| Weighted quantile loss (10/50/90) | 0.334 | 0.361 | |
| wMAPE of the median | 0.521 | 0.559 | 0.662 |
| 80% interval coverage | 0.834 | | |

Dollars lost over the 10-day protection period (stockout margin plus overstock cost, against what
actually sold):

| Ordering policy | Cost (USD) | Fill rate |
|---|---|---|
| Timestral + newsvendor (rho = 0) | 2,536 | 0.96 |
| Timestral median | 2,544 | 0.89 |
| Last period repeated | 2,886 | 0.90 |
| 28-day moving average + safety stock | 2,919 | 0.94 |

That is 13% fewer dollars lost than the moving-average rule, at a higher fill rate.
<!-- RESULTS:END -->

How the numbers were chosen, so nothing is tuned on the scored days:

- The copula correlation rho (how much a high-demand day predicts the next one) was fitted on an
  earlier origin, 2016-03-27, and only then applied to 2016-04-24 (`aot.calibration`, run
  `cal-38626f63`). We pick it by the pinball loss at the critical ratio, because the order-up-to level
  is exactly that quantile. rho = 0 hits 73% against a 71.4% target for FOODS.
- Price as a covariate improved the quantile loss from 0.360 to 0.355 but changed the dollar cost by
  $1 and took 1.6x longer, so live runs leave it off. Calendar covariates (SNAP, events) stay on for
  the agent's focus forecasts; the full 30,490-series catalog runs on history alone (10x faster, WQL
  0.359 vs 0.355 on the focus scope).

## What it does

1. **Forecast.** `aot.forecasting` pulls two years of daily history per series straight from
   ClickHouse (one `groupArray` per series), runs Timestral on CPU and writes all 21 quantiles per day
   back to the `forecasts` table, with the run id, model size and the time it was made.
2. **Prescribe.** `aot.policy` sums the daily quantiles over lead time + review period (3 + 7 days)
   with a Gaussian copula and orders up to the newsvendor quantile Cu / (Cu + Co). Food spoils, so its
   critical ratio is lower (0.71) than household goods (0.90). Lines get flags: event in window, new
   item, intermittent, price drop, jump vs last period.
3. **Backtest.** `aot.backtest` scores forecasts (WQL over 21 levels, coverage, wMAPE) and the four
   ordering policies in dollars, all in SQL inside ClickHouse (`ARRAY JOIN` over policies,
   `GROUPING SETS` for the per-category and per-store breakdowns).
4. **Agents.** `aot.agents`: Mistral Large 4 writes a JSON plan, then delegates to a data agent (SQL),
   a forecast agent (Timestral), a planner (newsvendor), a critic (Large 4, checks past event uplift
   and flags) and a drafter that writes a *pending* purchase order. Whenever the critic is unsure, the
   order is above $25,000 for one store, or a tool keeps failing, the orchestrator stops and asks the
   human. Orders are only approved from the UI.
5. **Observability.** Every LLM call is a Langfuse generation with tokens and cost; every tool call is
   a Langfuse tool span and an `agent_steps` row in ClickHouse. `aot.evals` scores each run (numbers
   grounded in tool outputs, range cited, Timestral used, critic before drafter, LLM-judged planner
   sign-off, cost, latency) and pushes the scores to the trace.
6. **Budget controller (track 5).** `aot.budget` exports the Langfuse observations to ClickHouse,
   forecasts the agent team's own spend per 10-minute bucket with Timestral-5M, and recommends model
   switches or caps. Recommendations wait for a human too.

## The parts we think are new

- **Time machine.** `aot.timemachine` creates parameterized views (`m5_sales_asof(as_of=...)`). In a
  replay, every SQL the agents write is rewritten to read through them, and tables that only exist in
  the future are refused, so an agent replayed four days before the 2016 Super Bowl cannot peek.
- **Sealed receipt.** `aot.receipt seal` hashes the sorted production forecast (SHA-256 computed in
  ClickHouse) and commits the hash to this repo before the holdout is opened. `aot.holdout` keeps an
  append-only log of when the holdout was first loaded and refuses to score a forecast written after it.
- **Decision-point experiments.** `aot.experiments` stores 10 past decision points (NBA Finals,
  Thanksgiving, Super Bowl, Mother's Day, ...) as a Langfuse dataset and runs each model size on them,
  with dollars saved as the evaluator. That is how we chose 28M for the catalog and 209M for focus runs.
- **Agent SQL is parsed, not pattern-matched.** `tools.run_sql` asks ClickHouse for the query's AST
  and refuses table functions, other databases, the sealed tables and `SETTINGS` clauses.

## Run it

Requirements: Python 3.12, [uv](https://docs.astral.sh/uv/), a ClickHouse Cloud service, a Mistral API
key and a Langfuse project. Copy `.env.example` to `.env` and fill it in.

```bash
uv sync
uv run python -m aot.db                           # tables
uv run python -m aot.ingest                       # M5 into ClickHouse (59M sales rows)
uv run python -m aot.forecasting --no-covariates  # 30,490 series, Timestral-28M
uv run python -m aot.policy --forecast-run fc-...
uv run python -m aot.backtest --forecast-run fc-... --prescription-run rx-...
uv run uvicorn aot.server:app --port 8011         # the desk, http://localhost:8011
```

Holdout, in this order:

```bash
uv run python -m aot.forecasting --cutoff 2016-05-22 --store CA_3 --dept FOODS_3 --model 209M
uv run python -m aot.receipt seal --forecast-run fc-209M-2016-05-22-... --push   # commit + push the hash
uv run python -m aot.holdout load [jury_file.csv]
uv run python -m aot.holdout score --forecast-run fc-209M-2016-05-22-... --prescription-run rx-...
```

Tests run offline: `uv run --with pytest pytest -q tests/`.

## Built during the event

Everything in this repository was written on 5 December 2026. Timestral and the M5 data are the only
inputs we did not make.
