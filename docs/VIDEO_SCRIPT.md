# Video voice-over (about 3 minutes, ~430 words)

Read it as written. Short sentences, a pause at each paragraph break. What to show is in *italics*.

---

**1. The problem** *(desk on screen, nothing clicked yet)*

Every week, a store manager at Walmart has to decide how much to order. Too little, and the shelf is
empty on the day people come for it. Too much, and the food ends up in the bin.

Forecasting tools help, but they stop halfway. They give you a range: "about 27,000 units, maybe
36,000". Someone still has to turn that range into one number on a purchase order. That is where
the money is lost, and that is the part we built.

**2. What Ahead of Time is** *(click "Plan this week's order" for CA_3, FOODS_3)*

Ahead of Time is an inventory desk run by a small team of Mistral agents. All the sales data from
the M5 Walmart dataset, 59 million rows across 10 stores, lives in ClickHouse.

Mistral Large 4 writes a plan. Then each agent does one job. One queries the sales history in SQL.
One forecasts demand with Timestral. One turns the forecast into an order. A critic checks that order
against past events, and only then does a drafter write it up.

*(open one SQL step)* Every number comes from a real tool call. You can open any step and read the
exact query.

**3. The decision** *(the decision card and its ruler)*

Here the desk orders 31,884 units for the next ten days. The median forecast says 27,600, the
pessimistic end says 36,800. We sit in between on purpose. Running out of food costs a store more
than a few leftover cases, and the order size follows from that trade-off, category by category.

The order is only a draft. A person approves it. And if the critic sees something it can't explain,
it stops and asks before going further.

**4. Proof it works** *(Backtest tab)*

We measure in dollars: lost sales plus wasted stock, against what really sold.

On the full catalog, 30,490 products over four weeks the model never saw, our orders lose 13% less
money than the usual rule of thumb, a moving average plus safety stock. And shelves are stocked more
often.

Then the hard test. Before looking at the final four weeks of data, we committed a fingerprint of our
forecast to GitHub. Only after that did we open the real sales. On those sealed weeks we still lose
7.5% less, and serve 92.5% of demand.

**5. No cheating, and no hidden cost** *(Super Bowl replay, then "Reveal what actually sold")*

We can also send the desk back in time, here to the week before the 2016 Super Bowl. ClickHouse hides
every sale after that day, so the agents can't peek. Then we reveal what actually sold:
{{SUPERBOWL_LINE}}

*(Langfuse trace)* Every run is traced in Langfuse. This one cost three cents and took under two
minutes. A last agent watches what the other agents spend and forecasts it, with Timestral again.

**6. Close**

A forecast gives you a range. Ahead of Time gives the store manager the order, the reason behind it,
and the receipts.

---

## Numbers used, and where they come from

| Said in the video | Source |
|---|---|
| 31,884 / 27,600 / 36,800 units | agent run `run-5c541d6c`, prescription `rx-2d78a882` |
| 13% less money, full catalog | backtest `bt-33961b6a`: $57,281 vs $65,683 |
| 7.5% less, 92.5% served, sealed weeks | `aot.holdout score` on `fc-209M-2016-05-22-0bb4f139`: $2,973 vs $3,212 |
| three cents, under two minutes | Langfuse trace of `run-5c541d6c`: $0.032, 108 s |
| Super Bowl line | filled from the replay results |
