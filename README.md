<p align="center">
  <img src="web/logo.svg" width="88" alt="Ahead of Time logo: a price tag with a clock">
</p>

<h1 align="center">Ahead of Time</h1>

<p align="center">
  An inventory desk that decides how much each Walmart store should order, explains why,<br>
  and waits for a person to approve it.
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#what-you-can-do">What you can do</a> ·
  <a href="#results">Results</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="docs/DEMO.md">3-minute demo</a>
</p>

---

<p align="center">
  <a href="docs/ahead-of-time.mp4">
    <img src="docs/ahead-of-time-thumb.jpg" width="720" alt="Watch the 3-minute film: Ahead of Time">
  </a>
  <br>
  <sub><a href="docs/ahead-of-time.mp4">Watch the 3-minute film</a> (made with HyperFrames, voice by ElevenLabs)</sub>
</p>

A forecast tells a buyer "4,200 units, maybe 4,800". The buyer still has to pick a number to order.
Ahead of Time picks it.

It runs on the 10 Walmart stores of the [M5 dataset](https://www.kaggle.com/competitions/m5-forecasting-accuracy)
(30,490 item-store series). **Timestral** forecasts daily demand straight from **ClickHouse**, a small
team of **Mistral** agents turns the forecast into a purchase order, and every step is traced in
**Langfuse**. Nothing is ordered until someone clicks approve.

Built for the Mistral × ClickHouse "Ahead of Time" hackathon, Paris, 5 December 2026.

## What you can do

Open the desk at `http://localhost:8011` after the [quick start](#quick-start).

**Ask the desk a question.** Type something like *"How much FOODS_3 should CA_3 order for the next
10 days?"*, or pick a store and department and click **Plan this week's order**. The left panel
shows the agents' plan, then each step as it runs: the SQL they wrote, the forecast they called, the
order they sized.

**Read the decision.** The answer comes with a ruler showing the median forecast, the 90th
percentile and the quantity chosen between them, plus the order lines and a forecast chart per item.
Lines that need a second look (an event coming up, a new item, a price drop) are flagged.

**Step in when asked.** A critic agent checks every order. If the total is more than 1.3× the
90th-percentile forecast or 1.5× last period's sales, or a flagged line has no explanation, the desk
stops and asks you. Answer in the box and it carries on.

**Replay a past day.** Pick a date such as the week before the 2016 Super Bowl and click **Replay
that day**. The agents work as if it were that morning: ClickHouse hides every later sale from them.
When they are done, **Reveal what actually sold** prices their order against the real sales.

**Check the track record.** The **Backtest** tab compares our orders with three simpler ordering
rules on days the model never saw, in dollars lost and share of demand served. **Agent spend** shows
what the agents cost per run and per day; **Past runs** lists every run with its trace.

## Results

<!-- RESULTS:START -->
Backtest at cutoff 2016-04-24 (28 days the model never saw), CA_3 / FOODS_3, 823 series,
Timestral-28M on history only.

**Dollars lost over the 10-day protection period** (lost margin from stockouts plus the cost of
leftover stock, against what actually sold):

| Ordering policy | Lost (USD) | Demand served |
|---|---:|---:|
| **Timestral + newsvendor (ours)** | **2,536** | **96%** |
| Timestral median | 2,544 | 89% |
| Reorder last period's sales | 2,886 | 90% |
| 28-day average + safety stock | 2,919 | 94% |

Our orders lose 13% fewer dollars than the moving-average rule while serving more of the demand.
Ordering the plain median costs about the same, but leaves an empty shelf on 11% of demand against 4%
for ours.

**Forecast quality:**

| | Timestral | Empirical 28-day quantiles | Seasonal naive |
|---|---:|---:|---:|
| Weighted quantile loss (10/50/90) | 0.334 | 0.361 | |
| wMAPE of the median | 0.521 | 0.559 | 0.662 |
| 80% interval coverage | 0.834 | | |
<!-- RESULTS:END -->

Nothing was tuned on the scored days:

- The correlation between consecutive days (rho in the Gaussian copula) was fitted on an earlier
  date, 2016-03-27, then applied to 2016-04-24 (`aot.calibration`, run `cal-38626f63`). It is chosen
  by pinball loss at the critical ratio, since the order level is exactly that quantile. rho = 0 hits
  73% against a 71.4% target for food.
- Price as a covariate improved the quantile loss from 0.360 to 0.355 but moved the dollar cost by
  $1 and ran 1.6× slower, so live runs leave it off. Calendar covariates (SNAP days, events) stay on
  for focus forecasts; the full catalog runs on history alone, 10× faster.

## Quick start

You need Python 3.11+, [uv](https://docs.astral.sh/uv/), a ClickHouse Cloud service, a Mistral API key
and a Langfuse project.

1. Copy `.env.example` to `.env` and fill in the ClickHouse, Mistral and Langfuse keys.
2. Install, load the data and build a first forecast:

   ```bash
   uv sync
   uv run python -m aot.db                           # create the tables
   uv run python -m aot.ingest                       # load M5 into ClickHouse (59M sales rows)
   uv run python -m aot.forecasting --no-covariates  # 30,490 series with Timestral-28M
   uv run python -m aot.policy --forecast-run fc-...
   uv run python -m aot.backtest --forecast-run fc-... --prescription-run rx-...
   ```

   The forecast prints its `run_id` (`fc-...`) and the policy step its `prescription_run_id` (`rx-...`); pass them to the next command.
3. Start the desk and open http://localhost:8011:

   ```bash
   uv run uvicorn aot.server:app --port 8011
   ```

Tests run offline, without any key: `uv run --with pytest pytest -q tests/`.

## How it works

```
 question or weekly trigger
            │
            ▼
   Mistral Large 4 writes a plan ──► data agent      SQL on ClickHouse
            │                       forecast agent  Timestral quantiles
            │                       planner         newsvendor order
            │                       critic          checks, may ask you
            │                       drafter         pending purchase order
            ▼
   you approve in the desk  ◄── every step traced in Langfuse and ClickHouse
```

1. **Forecast.** `aot.forecasting` pulls two years of daily history per series from ClickHouse in one
   query, runs Timestral on CPU and writes 21 quantiles per day back to the `forecasts` table, tagged
   with the run id, model size and creation time.
2. **Size the order.** `aot.policy` adds up the daily quantiles over lead time plus review period
   (3 + 7 days) with a Gaussian copula, then orders up to the newsvendor quantile Cu / (Cu + Co). Food
   spoils, so its target service level is 71%; household goods get 90%.
3. **Score it in dollars.** `aot.backtest` computes forecast accuracy and the cost of each ordering
   policy entirely in ClickHouse SQL, with breakdowns per category and per store.
4. **Agents.** `aot.agents` runs the plan above. The critic escalates on relative rules only, so a
   big store placing a big order goes through, and an order that jumps without a reason stops.
   Orders are approved only from the desk.
5. **Observe.** Every LLM call is a Langfuse generation with tokens and cost; every tool call is a
   Langfuse span and a row in ClickHouse. `aot.evals` scores each run (numbers grounded in tool
   outputs, range cited, critic consulted before drafting, cost, time spent working) and attaches the
   scores to the trace.
6. **Watch the agents' own spend.** `aot.budget` copies Langfuse observations into ClickHouse,
   forecasts the team's spend per 10 minutes with Timestral, and suggests model switches or caps for a
   person to accept.

### What we think is new

- **A time machine for agents.** `aot.timemachine` creates parameterized views such as
  `m5_sales_asof(as_of=...)`. During a replay every query the agents write is rewritten to read
  through them, and anything dated later is refused.
- **A sealed forecast.** `aot.receipt seal` hashes the production forecast with SHA-256 inside
  ClickHouse and commits the hash to [`receipts/`](receipts) before the holdout is opened.
  `aot.holdout` logs when the holdout was first loaded and refuses to score any forecast written
  after that.
- **Experiments on real decision days.** `aot.experiments` stores 10 past dates (Super Bowl,
  Thanksgiving, NBA Finals, Mother's Day…) as a Langfuse dataset and runs each model size on them,
  scored in dollars saved. That is how we picked 28M for the full catalog and 209M for focus runs.
- **Agent SQL is parsed.** `tools.run_sql` asks ClickHouse for the query's syntax tree and refuses
  table functions, other databases, sealed tables and `SETTINGS` clauses before anything runs.

### Holdout procedure

Run in this order, so the hash is public before the answers are loaded:

```bash
uv run python -m aot.forecasting --cutoff 2016-05-22 --store CA_3 --dept FOODS_3 --model 209M
uv run python -m aot.receipt seal --forecast-run fc-209M-2016-05-22-... --push
uv run python -m aot.holdout load [jury_file.csv]
uv run python -m aot.holdout score --forecast-run fc-209M-2016-05-22-... --prescription-run rx-...
```

## Project layout

| Path | What is in it |
|---|---|
| `aot/server.py`, `web/` | the desk: FastAPI backend and the single-page UI |
| `aot/agents.py`, `aot/tools.py`, `aot/llm.py` | orchestrator, sub-agents and the tools they call |
| `aot/forecasting.py`, `aot/policy.py`, `aot/backtest.py` | forecast, order sizing, scoring |
| `aot/timemachine.py`, `aot/receipt.py`, `aot/holdout.py` | replays, sealed forecast, holdout |
| `aot/evals.py`, `aot/budget.py`, `aot/experiments.py` | run scores, spend forecast, experiments |
| `docs/` | [pitch](docs/PROJECT_DESCRIPTION.md), [demo script](docs/DEMO.md), API notes |

## Credits

Everything here was written on 5 December 2026. The only inputs we did not make are
[Timestral](https://github.com/mistralai/timestral) and the M5 data from Walmart.
