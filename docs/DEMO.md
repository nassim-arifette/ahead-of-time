# Demo script (3 minutes)

The demo runs at http://localhost:8011 with the Langfuse project open in a second tab. Numbers in `{{...}}` are filled in on the day from the latest backtest and run.

Before going on stage:
- Run one fresh order for CA_3 / FOODS_3 so the Langfuse trace is recent, and keep its trace id: `{{TRACE_ID}}`.
- Open the Backtest tab once so the bars have loaded.
- Pick "Super Bowl, 2016-02-07" in the replay select but don't click yet.

---

## 0:00 – 0:20 · The problem

> A Walmart store manager orders stock every week. Order too little and the shelf is empty on game day. Order too much and food goes in the bin. Ahead of Time is a desk of Mistral agents that places that order, shows its reasoning, and lets a human step in when the numbers look odd.

Point at the logo and the desk. Nothing to click yet.

## 0:20 – 0:45 · Step 1: the trigger

Choose **CA_3** and **FOODS_3**, then click **Plan this week's order**.

> The trigger can be a person asking a question, or the weekly schedule. Same desk, same tools.

## 0:45 – 1:10 · Steps 2 and 3: the plan, then live steps

The plan checklist appears on the left and the step log fills in as the agents work.

> The planner writes a plan first. Then each step is a real tool call: SQL against the M5 Walmart sales in ClickHouse, a Timestral quantile forecast, and the newsvendor order. Every SQL query is parsed before it runs, so the agents can only read.

Open one SQL step so the jury sees the actual query.

If the critic stops to ask a question, answer it in the box:

> The critic escalates when the order is more than 1.3 times the q90 forecast, or more than 1.5 times last period's sales. A big store ordering big is fine; a jump it can't explain is not.

## 1:10 – 1:40 · Step 4: the decision

The answer card shows the total order and the ruler with median, q90 and our pick.

> We order {{ORDER_UNITS}} units for the next 10 days. The median forecast says {{MEDIAN_UNITS}}, the 90th percentile says {{Q90_UNITS}}. We sit between the two because running out of food costs more than having a few cases left over, and the newsvendor ratio prices exactly that.

Scroll to the item table and the forecast chart for one line.

## 1:40 – 2:05 · Step 5: the trace

Switch to the Langfuse tab and open `{{TRACE_ID}}`.

> Every run is one trace: the planner, each sub-agent, each tool call with its input and output, tokens and cost. This run cost {{RUN_COST_USD}} and took {{RUN_LATENCY_S}} seconds of agent time. Time spent waiting for a human is excluded. The scores on the trace are written by the desk itself: plan followed, SQL valid, forecast used, order within bounds.

Back in the app, the **Agent spend** tab shows the daily budget and what each run consumed.

## 2:05 – 2:40 · The time machine: Super Bowl replay

Click **Replay that day**.

> Here the desk goes back to the week before the 2016 Super Bowl. ClickHouse parameterized views hide every sale after that date, and a guard refuses any query that tries to look past it. The agents genuinely don't know what happened next.

When the run finishes, click **Reveal what actually sold**.

> Now we score that order against the real sales. Our order lost {{SUPERBOWL_OURS_USD}} in stockouts and leftovers; reordering last period's sales would have lost {{SUPERBOWL_BASELINE_USD}}.

## 2:40 – 3:00 · The backtest, told straight

Open the **Backtest** tab.

> Across {{BACKTEST_DAYS}} days the model never saw, our orders lost {{OURS_USD}}, against {{BASELINE_USD}} for the best rule of thumb: {{SAVING_PCT}} less. We also show the plain median forecast, because it lands at about the same cost ({{MEDIAN_USD}}). The difference is the shelf: the newsvendor serves {{OURS_FILL}} of demand, the median {{MEDIAN_FILL}}. Same money, far fewer empty shelves.

Close on the bars.

---

## If something breaks

- **Mistral is slow or down:** open **Past runs** and show a finished run; its trace and decision are stored.
- **ClickHouse is slow:** the Backtest tab reads stored results and stays fast.
- **A question about the median:** it is shown on purpose. At equal cost, fill rate is what a store manager feels.

## Placeholders

| Placeholder | Where it comes from |
| --- | --- |
| `{{TRACE_ID}}` | Langfuse, the fresh CA_3 / FOODS_3 run |
| `{{ORDER_UNITS}}`, `{{MEDIAN_UNITS}}`, `{{Q90_UNITS}}` | decision card of that run |
| `{{RUN_COST_USD}}`, `{{RUN_LATENCY_S}}` | `cost_usd` and `latency_s` scores of that trace |
| `{{SUPERBOWL_OURS_USD}}`, `{{SUPERBOWL_BASELINE_USD}}` | reveal card after the replay |
| `{{BACKTEST_DAYS}}`, `{{OURS_USD}}`, `{{BASELINE_USD}}`, `{{SAVING_PCT}}` | Backtest tab headline |
| `{{MEDIAN_USD}}`, `{{OURS_FILL}}`, `{{MEDIAN_FILL}}` | Backtest tab bars (currently $2,536 vs $2,544, 96% vs 89%) |
