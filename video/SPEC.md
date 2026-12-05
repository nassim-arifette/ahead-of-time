# SPEC: Ahead of Time, the film

GOAL:   a hackathon judge ends the film knowing one thing: "it turns a forecast range into the order a
        buyer signs, and it proved it saves money on weeks nobody had seen". They trust it because every
        number on screen is real.
OUTPUT: HyperFrames, 1920 x 1080, 30 fps.
TIME:   168 s x 30 = 5040 frames. The narrator (assets/audio/voice.mp3, 164.6 s) is the clock: text lands
        on the word that says it. Word timings: assets/audio/words.json (GLOBAL seconds, `w`,`s`,`e`).
        Scene-local time = global time - scene start.

## Storyline (picked): "One shelf tag carries the number"

Device: one object travels the whole film, the yellow shelf tag from the product's logo. It starts
blank on an empty shelf, gets a question mark when the forecast gives only a range, gets the number
31,884 when the desk decides, becomes the seal on the receipt, and lands as the logo at the end.
Form: object-to-object chain; each scene ends on the thing that opens the next.

## LOOK (taken from the product's own CSS, web/index.html)

- Ground world A "concrete": #eceee9 flat with 2% fibre noise (an SVG feTurbulence at opacity .05).
  Panels: #ffffff, radius 12 px, 1 px border #d6dad3, shadow 0 18px 40px rgba(23,36,41,.10).
- Ground world B "slate": #172429 (the product's header colour), ink #eceee9. Used for the reveal
  (s03), the sealed test (s09), and the end card (s12). Never a plain void: always a full-frame object.
- Ink #172429, secondary #33444b, muted #5f6d72, lines #d6dad3.
- ACCENT shelf-tag yellow #ffd23f with ink #3a2e00: ONLY the tag/the order quantity, the payoff
  number, and the end card. One yellow thing per frame.
- Data colours from the product: forecast band #2f6db5 (soft rgba(47,109,181,.16)), stockout
  #c2412d, leftover stock grey #8c9a9e, good #2b7a57.
- Type: display "Archivo Black" (bundled), sizes 96-180 px, tracking -2%. Body "Inter" 400/700,
  30-44 px. Numbers: Inter 900 with font-variant-numeric: tabular-nums. Code: "JetBrains Mono" 26-30 px.
  Text meant to be read >= 30 px. Max 6 words per title line.
- The tag shape (from web/logo.svg): rounded rectangle with a pointed right end, a slate hole/clock
  on the left. Use assets/logo.svg, or redraw it as inline SVG with exactly the same path:
  M5 6.5h15.2a2 2 0 0 1 1.5.7l7.1 7.9a1.4 1.4 0 0 1 0 1.8l-7.1 7.9a2 2 0 0 1-1.5.7H5a2.5 2.5 0 0 1-2.5-2.5V9A2.5 2.5 0 0 1 5 6.5z (viewBox 0 0 32 32).
- Real UI: screenshots in assets/screens/a (run-5c541d6c, the run the narrator quotes) and
  assets/screens/b (run-e28b48c5, the run that stopped to ask a human). They are 2x (3200x1800 for
  full views). Show them big: the hero UI piece fills >= 40% of the frame, text in it >= 26 px after
  scaling. Never tilt UI in 3D. Never a small window floating in an empty canvas.
- Real data: assets/data/real.json (history, forecast_209M daily q10/q50/q90, holdout_actual,
  superbowl_actual, trace_steps, sql_samples).

## MOTION

- enter: "power3.out" 0.45 s; move/camera: "expo.inOut" 0.6 s; exit: "power2.in" 0.3 s.
- Numbers count up with a snap ending (gsap onUpdate writing textContent, rounded, tabular-nums).
- Bars grow from their baseline (scaleX from 0, transform-origin left) over 0.6 s, staggered 0.12 s.
- Lines draw with stroke-dashoffset over 0.8-1.2 s.
- One hero move per shot; secondary moves travel 50-70% as far and start 0.1-0.2 s later.
- Something new every 2-4 s. Titles land and STAY still while read.
- Every scene's end state lands >= 0.1 s before the scene's end; a scene may hold its last frame.

## SHOTS (global seconds; scene file compositions/<id>.html, root id = <id>)

| id | slot | narration | hero move |
|---|---|---|---|
| s01-shelf | 0.00-10.70 | store manager, too little / too much | A real-feeling store shelf (drawn: metal shelf edge, rows of identical cans as simple flat shapes in slate/grey), a blank yellow shelf tag on the edge. On "too little" the shelf empties to a gap, a red "Out of stock" strip; on "too much" cans stack over and tip into a bin. Big type "Too little" / "Too much" on their words. |
| s02-range | 10.70-27.50 | tools stop halfway, a range, 27k maybe 37k, one number, money lost | A real chart: CA_3 FOODS_3 daily sales (history, slate line) then the Timestral band (forecast_209M q10-q90 blue, q50 line) draws to the right. On "twenty-seven thousand" and "thirty-seven thousand" the two 10-day totals 27,602 and 36,794 pin to the band. On "one number" a yellow tag with "?" drops onto a purchase-order line. On "money is lost" the "?" shakes once. |
| s03-reveal | 27.50-33.30 | "This is Ahead of Time. An inventory desk, run by a team of Mistral agents." | World B slate. The tag swings in, its clock hand winds once, the wordmark "Ahead of Time" wipes in beside it (Archivo Black 150 px). Under it "an inventory desk run by Mistral agents" (Inter 40 px). |
| s04-team | 33.30-57.80 | ClickHouse 59M rows, Large 4 plans, data / forecast / planner / critic / drafter | Counter "59,181,090 rows" on "fifty-nine million" with "ClickHouse" label. Then the real plan panel (screens/a/el_plan.png) at 1.6x; each of the five agent lines (Data, Forecast, Planner, Critic, Drafter) is highlighted in turn on its spoken word ("reads"/"SQL", "Timestral", "order", "critic", "drafter") with a yellow-free highlight (slate 8% fill + 4 px left rule in the agent's colour: Data teal #1f8a8a, Forecast #2f6db5, Planner #7a4fd0, Critic #c2412d, Drafter #2b7a57). |
| s05-query | 57.80-64.00 | every number from a real tool call, read the exact query | A real step row ("Critic queries ClickHouse", from el_steps) expands into the real SQL (sql_samples[0]) typed line by line in JetBrains Mono 30 px on a white panel filling 70% of the frame. |
| s06-decision | 64.00-82.90 | orders 31,884; more than median, less than worst case; trade-off by category | The real decision ruler rebuilt at 2x from the UI (median 27,602 at left, q90 36,794 at right, the band blue-soft). The yellow tag "Order 31,884" slides along the ruler and lands between them on "thirty-one thousand...". On "category by category" three tags drop: FOODS 0.71, HOUSEHOLD 0.90, HOBBIES 0.89 (critical ratios), each with a one-word reason under it ("spoils", "keeps", "keeps"). Then cut to the real desk screenshot screens/a/desk_run.png with the answer card. |
| s07-human | 82.90-91.30 | only a draft, a person approves, critic stops and asks | The real "Orders waiting for a buyer" panel (screens/a/el_orders.png) big; a large cursor enters and clicks "Approve"; the row turns green. Then a question card rebuilt from the real run-e28b48c5 question, short: "Critic: reported on-hand is 303,606 units, which would mean no order is needed. Verify first, or proceed?" with "Reply" button; label "The desk stops and asks". |
| s08-dollars | 91.30-110.20 | count in dollars; full catalog 30k products, 4 unseen weeks, 13% less, shelves full more often | Rebuild the real backtest bars from screens/a/view_backtest.png at 2x: Our order $57,281 (94% served), 28-day average + safety stock $65,683 (92%), Timestral median only $74,135 (86%), Reorder last period $89,461 (83%). Stacked red (stockout) + grey (leftover). On "thirteen percent" a big "-12.8%" lands (the yellow payoff). Small caption: "30,490 item-store series, 28 unseen days, backtest bt-5804c1f2". |
| s09-sealed | 110.20-123.80 | the hard test: fingerprint committed to GitHub, then looked, 7.5% less | World B slate. A receipt prints downward (white paper strip, JetBrains Mono): "forecast fc-209M-2016-05-22-0bb4f139 / sha256 81a0c5bf926eb360... / sealed 12:34:24 UTC / commit 3a7a1c0". The yellow tag stamps on it as a seal. Then a timeline line: "forecast written 12:19:51 UTC" -> "holdout opened 12:34:56 UTC" with a green check "written before opened". Then the result: "-7.5%" vs moving average ($2,973 vs $3,212), "92.5% served". |
| s10-timemachine | 123.80-147.50 | back in time, 4 days before Super Bowl 2016, ClickHouse hides every sale after, reveal, $4,141 vs $2,800, a third less | A calendar strip of days rolls back fast from 2016-05-22 to 2016-02-03 (tabular numerals flipping). The real daily sales (superbowl_actual) draw up to Feb 3; everything after is covered by a slate wall labelled "m5_sales_asof(as_of = 2016-02-03)". On "reveal" the wall lifts and the real sales after Feb 3 draw (incl. the Super Bowl day 2016-02-07, marked). Then two bars: "Repeat last week $4,141 / 79% served" vs "Ahead of Time $2,812 / 90% served", "a third less". |
| s11-trace | 147.50-157.40 | traced in Langfuse, three cents, one more agent watches spend | A trace tree rebuilt from trace_steps (real agents, models, tokens, costs), rows cascading in, total "$0.032 · 108 s" lands. Then the real Agent spend screen (screens/a/view_spend.png) slides in with label "Timestral forecasts the agents' own spend". |
| s12-end | 157.40-168.00 | "A forecast gives you a range. Ahead of Time gives the order, the reason, and the receipts." | Concrete world: the range band from s02 (blue) appears small, then collapses into the yellow tag which becomes the logo mark; wordmark wipes in; under it "Forecast with Timestral. Decide with Mistral." and "github.com/nassim-arifette/ahead-of-time". Hold from 163 s to 168 s. |

## BANNED

Dark void with small floating elements; glow, bloom, neon, particles, lens flares; purple/blue
gradients, glass cards; cream paper + serif + mono caps labels + pill chips; everything centred;
everything fading and sliding up; text moving while read; corner labels/brackets/HUD; three cards in a
row; a title over a dimmed screenshot; the logo docked in a corner; emoji; invented numbers or
invented UI; Date.now / Math.random / timers; CSS transform on GSAP-animated elements; tweening
display/visibility on .clip elements.

## QA

Frames at each scene's midpoint and at each anchor word: the number said is on screen, legible
(>= 30 px), nothing clipped outside the 90% action-safe box, one yellow thing at most.
