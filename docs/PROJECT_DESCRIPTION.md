A forecast tells a buyer "4,200 units, maybe 4,800". The buyer still has to decide what to order. We built the part that decides.

Ahead of Time runs an inventory desk for the 10 Walmart stores in M5. Timestral forecasts daily demand for 30,490 item-store series, reading its history directly from ClickHouse. Mistral Large 4 plans the work and hands it to smaller agents: one pulls data with SQL, one runs the forecast, one sizes the order, a critic checks it against past events like the Super Bowl, and a drafter writes the purchase order. Nothing is sent until a person approves it.

Order sizes come from the newsvendor rule. Food spoils, so it gets a lower service level than household goods, and the agents say why next to the number.

We measure in dollars: lost margin from stockouts plus the cost of leftover stock, against what actually sold, compared with two common ordering rules. You can also replay the desk on any past day. A ClickHouse view hides everything after that date, so the agent can't peek. Before we opened the holdout, we committed a SHA-256 of our forecast to GitHub.

Every agent run is traced in Langfuse with its cost, and every forecast is stored with the date it was made and the model size that made it.
