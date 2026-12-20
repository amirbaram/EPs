# The Plain-English Guide to Gil Morales's OWL Trading System

This guide translates Gil Morales and Dr. Chris Kacher's **O'Neil Disciple / OWL** trading methodology (from all four books, the 2020 & 2022 Gilmo Report Almanacs, and Morales's `2023–2026` *The OWL Trader* subscription posts including *OWL Handbook 2 – Short Selling* and *Glossary & Trading Methods*) into clear, human-readable rules. Every concept, percentage, moving average, setup, stop-loss, and trade-management nuance is explained in plain trader English—with no code.

---

## 1. The Big Picture: What Is OWL & Why Did It Evolve?

**OWL** stands for **O'Neil – Wyckoff – Livermore**, Gil Morales's modern synthesis of William J. O'Neil (*How to Make Money in Stocks*), Richard D. Wyckoff (accumulation, distribution, and Springs), and Jesse Livermore (pivotal points, leading issues, and cutting losses).

### Why Traditional Breakouts Stopped Working Like the 1990s
- **The Old World (1950s–1990s):** Mutual funds accumulated leaders slowly over weeks and months, steadily pushing clean base breakouts higher. O'Neil's classic rule—buy new-high breakouts and use a fixed `7%–8%` stop-loss—thrived in those smooth uptrends.
- **The Post-2008 QE / Buyback / Algo World:** Quantitative Easing (QE), Zero Interest-Rate Policy (ZIRP), massive corporate debt-funded stock buybacks (dominant by 2018), and algorithmic ETF rebalancing (**the ETF Effect**) turned even strong uptrends into **mean-reverting chop**. Obvious breakouts at new highs routinely get sold into by algorithms, shaking out breakout buyers at `-7%` to `-8%` right before the stock rebounds from lower support.
- **The OWL Solution ("Think Like an Algo and Trade the Trader"):**
  - **Buy quietness and shakeouts near concrete support**, rather than chasing obvious strength extended above support.
  - **Replace wide `7%–8%` (or Livermore `10%`) stops** with tight **`1%–3%` stops** anchored right under a nearby moving average or prior price low, capping typical losses at **`3%–5%` max**—and stay mentally flexible enough to **re-enter immediately** if shaken out and the setup re-triggers.
  - **Stay 360-degree flexible:** Have no ego about being bullish or bearish. Follow only the "right side" of the tape—sometimes the best short is a stock you were just long (and vice versa).
  - **Focus on "Big Stocks":** Trade liquid institutional leaders and active themes (Livermore's rule: focus on issues consistently among the most actively traded), avoiding penny stocks (`< $10`) and thinly traded names.

---

## 2. Core Concepts & Glossary (Every Term Explained Clearly)

### A. The Five Moving Averages (and the #1 Trap to Avoid)

On daily charts, Gil Morales uses **four primary moving averages**, **one deeper secondary line**, and **two fast momentum/new-IPO lines**:

| Name in Reports | Exact Calculation | Chart Color | Role in OWL |
|---|---|---|---|
| **`3-dema` / `6-dema`** | 3-day / 6-day **Exponential** Moving Average (`EMA`) | Custom | **2025–2026 addition:** Used for **brand-new IPOs (`< 10` days old)** before `10-dma` exists, and for **blistering momentum / Century Mark sprints** when already `5%–6%+` above `10-dma`. |
| **`10-dma`** | 10-day **Simple** Moving Average (`SMA`) | Magenta | Fast trend guide for strong leaders, Continuation Pocket Pivots, and the 7-Week Rule. |
| **`20-dema`** | 20-day **Exponential** Moving Average (`EMA`) | Green | **CRITICAL:** Whenever Morales writes *"20-day moving average"* or *"20-day line"* (from 2020 onward), he **always** means the **20-day EMA** (not SMA!). His preferred deeper pullback support line. *(Note: the 2015 Short-Selling book used a 20-day SMA before this shift.)* |
| **`50-dma`** | 50-day **Simple** Moving Average (`SMA`) | Blue | Intermediate institutional trend line (`10-week` MA on weekly charts). |
| **`65-dema`** | 65-day **Exponential** Moving Average (`EMA`) | Black | Secondary **"final support"** line used occasionally when a healthy leader dips slightly through the `50-dma` on drying volume and holds the `65-dema`. |
| **`200-dma`** | 200-day **Simple** Moving Average (`SMA`) | Red | Long-term institutional line (`40-week` MA on weekly charts). Major resistance in bear markets and major floor in bottoms. |

> **The "Fuzzy Zones" Principle:** Moving averages are **not** razor-thin concrete walls. Treat them as the center of a **fuzzy support or resistance zone**—and when the `10-dma` and `20-dema` run parallel close together, the entire band between them acts as one combined support zone.

---

### B. VooDoo / Volume Dry-Up (`VDU`) — Exact Definition & Volume Percentage

**What "VooDoo" (`VDU`) means:** Named after Bill O'Neil's chart notation `VDU` (*Volume Dry-Up*), a VooDoo day happens when a stock pulls back quietly (for longs) or bounces weakly (for shorts) into a key moving average and **volume evaporates**, proving that sellers (on a pullback) or buyers (on a bear rally) have disappeared.

**Is VDU defined as less than a specific percentage of average volume?**
- **In *The OWL Handbook* (2024):** Morales deliberately avoids printing a single rigid mechanical cutoff, describing it as *"extreme volume dry-up"* relative to the **50-day average daily volume**. His textbook long-side chart examples show **`-45%`**, **`-58%`**, and **`-64.84%` below 50-day average volume** (e.g., if 50-day average volume is `1,000,000` shares, a `-58%` VDU day trades `420,000` shares).
  - **New IPO Exception:** If a recent IPO has fewer than `50` trading days (no 50-day average yet), compare today's volume directly against **all prior daily volume since the IPO**—look for the lowest (or near-lowest) daily volume in the stock's brief history.
- **In the Short-Selling Book & 2020–2026 Gilmo / OWL Posts (Explicit `-35%` Theoretical Cutoff):**
  - Across *Trade Like an O'Neil Disciple* and *Short-Selling with the O'Neil Disciples*, short-side VooDoo rallies into resistance are described as **`-35%` to `-40%+` (roughly `1/2` to `1/4` or less) below average daily volume**, with `In the Trading Cockpit` citing **`>= 45%` below average**.
  - Across **44 quantified VooDoo calls** in the 2020/2022 Gilmo Reports and explicitly stated in `Pause Button` (`2025-10-04`), Morales confirms **`-35%` below the 50-day average volume** (`<= 65%` of 50-day average) as **"the theoretical `-35%` threshold"**—while preferring deeper **`-40%` to `-74%`** prints in practice:
    - **Qualified as Voodoo:** `-35.1%`, `-35.2%`, `-35.9%`, `-38.6%`, `-39%`, `-46.7%`, `-56%`, `-74.37%`.
    - **Explicitly rejected as *"not low enough to qualify as voodoo"*:** `-32.8%`, `-31.8%`, `-26.1%`, `-24.5%`, `-17.9%`, `-2.4%`.
  - *(Note: On `2025-08-19`, Morales notes he tracks live intraday volume run-rate via **MarketSurge** and **HGS Investor Software** rather than manual time-of-day eyeballing.)*

> **Key Rule — Same Signature, Opposite Meaning:**
> - **Long VDU:** Price pulls back or pauses tightly **down into support** (`10-dma`, `20-dema`, `50-dma`, `65-dema`, `200-dma`) on `<= -35%` (ideally `-45%` to `-65%`) volume -> **Buyable low-risk entry**.
> - **Short VDU:** Price wedges or bounces weakly **up into overhead resistance** (`10-dma`, `20-dema`, `50-dma`, `200-dma`, or right shoulder peak) on `<= -35%` (ideally `-45%`+) volume -> **Shortable exhaustion entry**.

---

### C. Down-Volume Days & Pocket Pivot Volume (`10-Day` vs. `5-Day`)

To verify a **Pocket Pivot** without needing `+50%` above the 50-day average volume (the old breakout requirement):
1. Look back over the **prior `10` trading days** (not including today).
2. Identify **only the days that closed DOWN** (lower than the previous day's close). Ignore any giant up-volume days in that window—big up-volume days are healthy!
3. Find the **single highest daily volume** among those down days.
4. Today (an **up-closing day**) must have **volume strictly greater than (`>`) that highest prior 10-day down-volume** *(though beating it even by a tiny amount, like `1,204,400` vs `1,204,300` shares, counts)*.
   - **Example:** Suppose over the past 10 days the biggest up-day traded `3.0M` shares, and the biggest down-day traded `1.1M` shares. If the stock pops off the `10-dma` today on `1.25M` shares—even if the 50-day average is `1.5M`—it passes the Pocket Pivot volume rule!
   - **Choppy-Volume Extension:** If the stock's volume swings wildly day-to-day, expand the lookback window from `10` days to **`11–15` days** so you aren't fooled by a temporary lull.
   - **5-Day Pocket Pivot:** Uses the exact same rule over just the **prior `5` trading days**—used primarily as an early **"percolation" alert** (especially when `2` or more 5-day PPs cluster inside a tight sideways range) rather than a mechanical chase signal.

---

### D. What a Moving Average "Violation" Actually Means (The 2-Step Rule)

Beginners get shaken out because they sell the instant a stock closes a penny below a moving average. In Morales's system, **a single close below a moving average is NOT a violation.**

1. **Step 1 (Warning / Armed):** On Day 1, the stock **closes below** the moving average (e.g., `10-dma`, `20-dema`, or `50-dma`). **Do NOT sell yet**—note Day 1's intraday low (say `$48.50`).
2. **Step 2 (Confirmed Violation):** Only if a **subsequent day trades below `$48.50`** (Day 1's intraday low) is the moving average officially **violated**. If the stock instead holds `$48.50` and climbs back above the MA, no violation occurred!
3. **The Two Big `50-DMA` Exceptions:**
   - **Heavy-Volume Slice (`50-dma` Immediate Sell):** If Day 1 slices down through the `50-dma` on **appreciably heavier-than-average volume**, **sell immediately** without waiting for a break of Day 1's intraday low.
   - **Major Horizontal Support Hold:** Even if a `50-dma` violation triggers on mild volume, you can hold if the stock lands directly on obvious major horizontal price support (prior base lows).
4. **Short-Side Mirror:** When trailing a winning short with the `20-dema` (or `50-dma`), a single close *above* the MA is only a warning; the trailing stop confirms if a subsequent day trades *above* that Day-1 bar's intraday high—**UNLESS** the move up through the MA is a **Pocket Pivot**, which is an **immediate mandatory cover**.

---

### E. Porosity (`0%`, `1%`, `2%`, `3%`) — How Much Wiggle Room to Give Stops

Because algorithms intentionally probe a few pennies or `1%` past obvious lows and moving averages to trigger crowd stop-orders, levels act with **porosity** (leakiness). Morales offers two clear ways to handle porosity around any selling guide (`MA`, `prior low`, `BGU intraday low`, or `Century Mark`):

1. **Tight / Morales Default (`0%` to `1%` Porosity):** Place your stop right at the selling guide or at most **`1%` beyond it** (e.g., if `50-dma` is `$50.00`, stop at `$49.50`). If stopped out and the stock immediately turns back above `$50.00`, **re-enter without ego**.
2. **Wider Volatility-Adjusted (`2%` to `3%` Porosity + Smaller Size):** On wild, fast-moving stocks, allow **`2%–3%` porosity**, *compensated by taking a smaller initial position size* so your dollar risk stays tiny.
3. **Zero Porosity (`0%` Strictly):** Mandatory whenever **(a)** you took a small test buy on a flawed/extended Buyable Gap-Up, OR **(b)** a BGU ran higher for several days in a **strong general market** and then gave up the entire move back down to the BGU intraday low.

---

### F. The Seven-Week Rule (How to Trail Big Winners)

How do you know whether to sell a big winner when it violates the fast `10-dma` versus waiting all the way for the `50-dma`?

1. **Start the Clock:** Start counting trading days from your initial **base breakout**, **base/bottom pocket pivot**, or **Buyable Gap-Up (`BGU`)**. *(Continuation Pocket Pivots do **not** reset the clock!)*
2. **Three Mandatory `50-DMA` Overrides (Skip the `10-dma` automatically if ANY apply):**
   - The stock habitually violated its `10-dma` in less than `7 weeks` during its prior uptrend.
   - The stock is in **Semiconductors**, **Retailers**, or **Commodities** (oils, gold/silver, metals).
   - The stock's market capitalization is **over `$5 Billion`**.
3. **The 7-Week (`35` Trading-Day) Decision:**
   - **If it holds `>= 7 weeks` without a `10-dma` violation (and no override applies):** Switch your active trailing stop to the **`10-dma`**. When it finally commits its first confirmed `10-dma` violation, **sell `50%` to `100%`** (Morales leans toward selling `100%`, keeping cash ready to re-enter on a lower-risk Pocket Pivot; if selling `50%`, trail the rest with the `50-dma`).
   - **If it violates the `10-dma` in `< 7 weeks`:** Ignore the `10-dma` as a sell signal and switch your active trailing stop to the **`50-dma`**.
4. **Resetting the Clock:** Once you trigger a 7-week `10-dma` exit, the clock resets to zero only after the stock either **bases sideways for at least `3 weeks`** OR **touches its `50-dma` at least once**.
5. **Modern OWL `20-dema` Refinement & 2025 Diminished Utility Update:** In 2020–2024 markets, if a leader respects both `10-dma` and `20-dema` for 7+ weeks, Morales uses the tighter `10-dma` (or a nearby Century Mark) if the `20-dema` sits far below, or trails intermediate swings along the `20-dema`. **Important 2025 update (`Pause Button`, Oct 2025):** Morales explicitly states he finds the Seven-Week Rule **less useful** in the 2020s because common `1–3` day MA shakeouts frequently turn right around as **`MAU&R` buy signals** instead of ending the trend! Likewise, modern FOMO leaders can stretch **`+40%+` past `10-dma`** (updating his older `+20%` profit-taking rule).
6. **Note on O'Neil's 8-Week Hold Rule:** Only applies to **proper `>= 5–6` week base breakouts** that surge **`>= +20%` within `3 weeks`** (hold `8` weeks unless the original buy point breaks). Do **not** apply O'Neil's `20%–25%` profit-taking rule to Pocket Pivots—let the Seven-Week Rule trail them.

---

### G. The 5-Minute `620-Chart` (Intraday Precision Tool)

Used heavily in the 2020–2022 Gilmo Reports (though omitted from the long-only 2024 *OWL Handbook* except for using 5-minute charts to find volatile BFBGU lows):
- **Setup:** A **5-minute candlestick chart** (including pre-open and after-hours data in ALL indicator math; dark gray background = extended hours, jet-black = regular session) displaying two exponential moving averages—**`6-period EMA` (orange)** and **`20-period EMA` (blue)**—plus **MACD set to `(6, 20, 9)` or `(6, 20, 10)` on Close** (fast orange line, slow blue signal line). Morales explicitly warns **never to tweak or optimize these settings**.
- **Rule 1 — Daily Chart Comes First ("Tool, Not a Standalone System"):** Never trade random `620` crosses in mid-air. Wait until the daily chart reaches a key level (`10-dma`, `20-dema`, `50-dma`, `200-dma`, Century Mark, prior low/peak).
- **Rule 2 — Trigger Immediately on the MACD Cross:** Don't wait for the lagging `6/20` EMA cross (which lags `~30–60` minutes)—enter as soon as the **fast orange MACD crosses the slow blue MACD** right at the daily chart inflection. When the `6/20` EMA subsequently crosses in the same direction, that confirms a **"full `620` / double-cross"** trend. *(Or, if 5-min candles form an unmistakable double-top with long upper wicks right at daily resistance, enter on price after a tiny `~0.2%` reversal off the touch without waiting for MACD.)*
- **Rule 3 — Use the `6/20` EMA to Stay in Winners (and Re-Enter):** Once you have a decent profit cushion, **ignore noisy opposite MACD crosses as long as the `6-EMA` stays on the right side of the `20-EMA`** (above `20-EMA` for longs; below `20-EMA` for shorts). On parabolic surges riding the `6-EMA` (`~8%–12%`), take partial/full profits when the fast orange MACD bends—and if price dips below the `20-EMA` *without* the `6-EMA` crossing below `20-EMA` and MACD stretches & turns bullish again, that's a fresh **re-entry**!
- **Rule 4 — MACD "Stretch" & "Stretch-and-Cross":** After a vertical sprint, when the orange MACD line **stretches far away from the blue MACD line** and begins to flatten/turn, **take half or full profits proactively** instead of waiting for the lagging cross. Conversely, a downward MACD stretch right as price taps daily `20-dema`/`50-dma` support is an early long trigger (and an upward stretch right into daily `50-dma`/`DTSS` resistance is an early short trigger).
- **Rule 5 — Extended Hours & OpEx Discipline:** Morales actively buys and shorts in **pre-open (`4:00 a.m. PST`+) and after-hours** on liquid names—starting **small** in thin pre-open tape. On **Quadruple-Witching OpEx days**, never chase morning run-ups; wait for intraday rundowns into daily `50-dma` / intraday lows + a `620` turn.

---

### H. Key Morales Shorthand Terms (Mini-Glossary)

- **`360-Degree Flexibility` & `Flip-Points`:** Keeping a focused watchlist of liquid leaders and "playing them as they lie" around a concrete **Flip-Point** (`10-dma`, `20-dema`, `50-dma`, `200-dma`, `Century Mark`, `BGU low`, `left-side peak`, or `prior U&R low`). Hold = long; break below = flip short; quick reclaim = flip back long.
- **`Earnings Roulette`:** Holding an un-cushioned position into an earnings announcement (or a key supplier/peer's earnings!). Morales refuses to gamble on earnings without a meaningful **profit cushion** (`~10%–15%+` or tiny `<= 5%–10%` position size). Within `1–2` weeks of earnings, either pass or treat trades strictly as short-term **"hit & run"** swings exited *before* the report—then put the stock on an **Earnings Watch List** to trade the clean post-earnings `BGU`, `BFBGU`, `SGU`, `SGD`, or `620` move once the numbers are out.
- **`No-Man's-Land`:** Price sitting far below overhead MAs/resistance AND already far below prior breakdowns. Never chase shorts or try to catch falling knives in No-Man's-Land—wait for a rally back to resistance or a concrete `U&R`.
- **`Piggy Sense` / `Pigged Out`:** Remembering not to get greedy on the short side (`"Respect the Pig!"`). In choppy/bear markets, harvest rapid **`10%–20%`** short windfalls when gains pile up fast rather than holding blindly for `-50%`.
- **`Windowsill`:** The exact bottom edge (or gap-day high) of a prior gap-down ("falling window")—acts as a natural upside bounce target for longs and overhead resistance to short against.
- **`Axis-Line`:** A horizontal price level where support and resistance repeatedly flip back and forth (`e.g., $60`).
- **`Wedging`:** Price drifting upward over several days while volume steadily shrinks—a **disqualifier** for long Pocket Pivots, and a **prime entry trigger** for short rallies into resistance.
- **`V-Shaped` / `SUFB` ("Straight Up From the Bottom"):** A stock plunging steeply and snapping straight back up without pausing to build tight sideways consolidation. Failure-prone for long breakouts (`DTSS`/`POD` trap).
- **`DBOV` ("Down Big on Volume"):** A heavy-volume washout that flushes weak hands—never bought blindly on its own, only bought if followed by a concrete OWL setup (`U&R`, `MAU&R`, `BFPP`).
- **`Overhead Supply`:** Heavy prior trading congestion above the current price (especially after a climax crash) where trapped buyers sell into every bounce.
- **`Black Cross`:** Bearish crossover where the `50-dma` (`10-wma`) drops below the `200-dma` (`40-wma`). Often appears on the weekly chart *before* the daily chart.
- **`Rule of Three` *(Debunked in 2025)*:** Formerly an O'Neil rule (1st/2nd breakouts shake out before 3rd succeeds), Morales explicitly rejected it in Feb 2025 as **"mostly bunk"** (citing `SPOT` clearing `$500` on its 7th attempt)—trade present price/volume action instead.
- **`Ledge` & `HLF` (High, Loose Flag):** A **`Ledge`** is a bear flag lasting **`>= 2` weeks**; an **`HLF`** is a flag consolidation **`> 25%` deep** after a rapid run (too loose to be an HTF—watch for `20-dema` LSFB break).
- **`Reverse Pocket Pivot`:** A short-side relative-volume clue where light volume spikes sharply higher on a downside break (e.g., through `20-dema`). Useful as short confirmation—**never** used as a long entry.
- **`"U&R Happy"`:** Error of forcing `U&R` anchors onto tiny 1–2 day uptrend pullbacks or ignoring weak market context.
- **`HGS Bingo`:** An extreme oversold indicator bar (from HGS Investor Software) on `SPY`/`QQQ` or beaten-down leaders signaling capitulation—alerts traders to watch for `U&R`/`BFPP` turns (never buy blindly until the price trigger fires).

---

## 3. Every Long Setup Explained Simply (`L1`–`L14`)

### Group A: Core Trend & Base Entries

#### 1. Standard Pocket Pivot (`PP`)
- **What It Is:** Stealth institutional buying inside a constructive base *before* the obvious new-high breakout.
- **How to Spot It:** Stock is fundamentally strong, trading `>= $10` (`>= 350k–500k` shares/day), sitting **above its `50-dma`** (or bouncing directly off `200-dma` support in a constructive base), and moves **up** on the day closing in the **upper half** of its range (or mid-bar if the daily range is very tight) on volume **`>` the highest down-volume day over the prior `10` trading days** (expand to `11–15` days if volume is choppy). The bar must start **at or just below the `10-dma`** (or bounce off `20-dema`/`50-dma`, or coincide with a base breakout).
  - *Bonus:* If it coincides with a new-high base breakout, it doesn't even need `+50%` above average volume to be valid!
- **When to Skip It (Disqualifiers):**
  - Extended above the `10-dma` (the day's low—or prior close if gapping up—never touches/nears the `10-dma`), unless it's an exact base breakout or tight sideways drift.
  - Stock is in a **multi-month downtrend (`>= 5` months)**, **below `50-dma`/`200-dma`** (unless bottom-fishing via `BFPP`), or in the **lower `1/3` of a cup base**.
  - **V-shaped** plunge-and-snapback, **upward wedging** on shrinking volume, **wide-and-loose** sloppy base, closing near the day's low, or Day `1–3` of an IPO.
  - A random giant down-volume spike in the past 10 days blocks the volume check (take the purist approach and skip).
  - Extended `>= 80%` above the `200-dma` (elevated risk).
- **How & When to Enter:** Buy **near the closing bell** once it's clear daily volume beats the 10-day max down-volume (or intraday when volume alerts fire and price holds in the upper half). Never chase **`> 3%`** past the PP close (`5%` max for ultra-strong leaders). Use half-size if closing mid-bar or straight-up-from-bottom.
- **Stop-Loss:** Supporting MA (`10-dma`, `20-dema`, or `50-dma`) with **`1%` default porosity** (`2%–3%` max with smaller size), never exceeding `3%–5%` OWL (`7%–8%` legacy) max loss.
- **How to Handle & Exit:** Starts/resets the **Seven-Week Rule** clock if emerging from a base. Rotate out if stagnant for **`1–2` weeks** in a healthy bull market. Exit `>= 50%` immediately on peak reversals/mini gap-downs, or `100%` at the open on any **`> 15%` gap-down**.

#### 2. Continuation Pocket Pivot (`CPP`)
- **What It Is:** A Pocket Pivot occurring **already up and out of a base** along the **`10-dma`**, used to add ("pyramid") to winners or enter strong trends without chasing `+2%` breakouts.
- **How to Spot It:** Stock broke out previously, paused/pulled back quietly for `2–15` days to meet a rising `10-dma`, and fires a 10-day Pocket Pivot off/through the `10-dma` (closing in upper half).
- **When to Skip It:** Extended visibly above the `10-dma` (unless preceded by ultra-tight sideways drifting along the `10-dma`), upward wedging, or V-shaped dips.
- **How & When to Enter:** Near the close on the `10-dma` bounce, within `3%` of `10-dma`/pivot.
- **Stop-Loss:** If this is your *initial* entry, use a **`10-dma` violation** (`1%–2%` porosity). If it is an *add-on* to an existing winner, put an explicit tight stop on the added shares (`10-dma` or add-day low) so an add failure cannot turn a winning trade into a loss.
- **How to Handle & Exit:** **Does NOT reset** the Seven-Week Rule clock. Hold without rigid price targets (*"until the trend bends at the end"*).

#### 3. Five-Day Pocket Pivot (`5-Day PP`)
- **What It Is:** Identical to a Standard PP, except today's volume only needs to beat the highest down-volume day over the **prior `5` trading days**.
- **How to Spot It:** Highlighted to spot **"percolation"** inside tight bases or during weak market patches—especially when **`2` to `5` five-day PPs cluster within `~8` days**.
- **When to Skip It:** Never chase a single 5-day PP mechanically on a one-day spike in weak tape; same V-shape/wedging/extended disqualifiers apply.
- **How & When to Enter:** Treat a 5-day PP primarily as an **alert to stalk a quiet `1–4` day VDU pullback** to the `10-dma`, `20-dema`, `50-dma`, or `65-dema`—OR enter/add on the **2nd+ consecutive 5-day PP** clearing the `10-dma`/`50-dma` (a cluster can substitute for a 10-day PP).
- **Stop-Loss & Exit:** Use the underlying MA support (`10-dma`, `20-dema`, `50-dma`, or `65-dema`) with `1%–3%` porosity; transition into Seven-Week Rule trailing as the trend develops.

#### 4. VooDoo Pullback (`VDU`) & Slingshot
- **What It Is:** Buying **extreme quietness** right at support when selling dries up completely—giving you a lower entry price and tighter stop than waiting for a breakout or Pocket Pivot. *(The **Slingshot** variant occurs after a sharp upside push pulls right back to the `10-dma` or `20-dema` on VDU volume like a pulled-back rubber band.)*
- **How to Spot It:** Stock is in an uptrend or constructive base (even better if preceded by 5-day/10-day PP percolation and a strong theme), pulling back tightly into the **`10-dma`, `20-dema` (Morales's preferred pullback line), `50-dma`, `65-dema`, or `200-dma`** on **`<= -35%` (ideally `-45%` to `-65%`) below 50-day average volume** (or lowest volume since IPO if `< 50` days old).
- **When to Skip It:** Volume isn't truly dry (e.g., `-25%` to `-32%` is not low enough); stock is in a downtrend bouncing *up* into overhead resistance (that's a short VDU!); or it slices through the MA on heavy volume.
- **How & When to Enter:** Enter directly on the VDU day right at the MA (`~1%–2%` proximity) near the close once low volume is clear (or intraday using a `5m 620` downward MACD stretch/cross as price taps the MA). No breakout confirmation needed!
- **Stop-Loss:** Supporting MA minus **`1%` default** (`2%–3%` max with smaller size) porosity—capping losses at **`3%–5%` max**.
- **How to Handle & Exit:** Add on the subsequent Pocket Pivot or base breakout; trail with the Seven-Week Rule.

#### 5. Buyable Gap-Up (`BGU`)
- **What It Is:** A massive-volume institutional gap-up (often on earnings or a major catalyst) launching a strong leader higher.
- **How to Spot It:**
  1. Liquid leader (`>= $10`, `>= $5M/day` 50-day average dollar volume), **not in a downtrend**.
  2. **Gap size `>= 0.75 ×` the 40-day Average True Range (`ATR40`)**—and visually obvious on a daily chart. *(Hybrid exception: a smaller gap `< 0.75 × ATR40` still counts marginally if it's a clean base breakout within `5%` of the base top opening near its low and closing near its high.)*
  3. **Volume strictly `>= 1.50×` (`150%`) of the 50-day average volume** (`1.48×` is rejected!).
- **When to Skip It:** Volume `< 1.50×`; second gap-up within 2 weeks or parabolic exhaustion gap; gap-up reversing to close near its intraday lows; "spasm" gap-up inside a broken former leader; or BGU intraday low is `> 7%–8%` below your entry (unless pre-approved smaller size).
- **How & When to Enter:**
  - **Three ways:** (1) **Early intraday** right after the opening `5–15` min low is established (best cost basis close to the stop), (2) **Split `50%` open / `50%` close**, or (3) **Near close / `1–3` day VDU pullback** testing the BGU intraday low or `10-dma`/`20-dema`.
- **Stop-Loss (Built-In Selling Guide = BGU Intraday Low):**
  - Standard constructive BGU: **`1%–2%` porosity** below the BGU intraday low (`3%` max with smaller size).
  - Flawed/extended BGU, OR a BGU that runs up for days in a **strong market** and then gives back the whole gain: **`0%` porosity** (sell immediately on any break of the BGU low).
- **How to Handle & Exit:** **Always resets the Seven-Week Rule clock.** Beware **time decay**: the longer a BGU stalls sideways (`2–4` weeks dead money), the higher the chance it fails. In choppy/bear markets, a clean break below the BGU low flips into a `360-degree` short (`SGD`/`DTSS`).

#### 6. Standard Base Breakout / Re-Breakout
- **What It Is:** Classic O'Neil new-high breakout out of a `>= 5–6` week base (or **Re-Breakout** after a first breakout shakes out). In modern OWL markets, breakouts are treated primarily as **adds** to earlier `PP`/`VDU` entries or dual `PP + Breakout` confirmations.
- **How to Spot It:** Breaks above prior base/handle high within `5%` of pivot on **`>= 1.50×` 50-day avg volume**—OR on `< 1.50×` volume **only if** the bar qualifies as a `Pocket Pivot`.
- **When to Skip It:** Volume fails *both* `1.50×` avg and `10-day PP`; chased `> 5%` past pivot; `SUFB` (straight up off deep lows with no handle/tightness); choppy/bear market where breakouts turn into `DTSS` traps.
- **How & When to Enter / Stop / Exit:** Buy as price crosses the pivot (preferring prior `PP`/`VDU` cushion). Stop at `10-dma`/`20-dema`/`50-dma` (`1%–3%` porosity; max `7%–8%`). If a proper `>= 5–6` week base surges `>= +20%` in `<= 3` weeks, hold `8` weeks; otherwise use the Seven-Week Rule.

#### 6B. Gap-Up Pocket Pivot (`GUPP` / "Guppy", formerly `BPPGU`) *(New 2026 Setup)*
- **What It Is:** A gap-up move occurring on **Pocket Pivot volume** (`>` prior 10-day max down-volume) that **does NOT meet** the `>= 1.50×` 50-day avg volume requirement of a full `BGU`.
- **Entry & Stop:** Buy **at or very near the GUPP level** (don't chase once extended). If near a moving average (`10-dma`/`20-dema`/`50-dma`), use the MA as your stop; **if NOT near an MA, use the GUPP day's intraday low as your tight selling guide** (`1%–2%` porosity), just like a BGU. Remember: **Century Mark setups overshadow GUPPs, BGUs, and PPs.**

---

### Group B: Bottom-Fishing / "Ugly Duckling" Entries

> **What Is an "Ugly Duckling"?** It isn't a single pattern—it's Morales's name for **buying deeply beaten-down, ugly-looking charts strictly when they flash a concrete OWL trigger** (`U&R`, `MAU&R`, `BFPP`, `BFBGU`, `LUie`, or `Wyckoffian Retest`), with tight `1%–3%` risk, instead of waiting for pretty new-high breakouts.

#### 7. Price Undercut & Rally (`U&R`)
- **What It Is:** **Wyckoff's Spring**—and the **most common** OWL Ugly Duckling setup (replacing O'Neil/Livermore's old `Shakeout+3` rule, which exposed traders to `7%–8%` risk). A stock dips below a **prior meaningful low** (shaking out weak stops) and rallies back above that low.
- **How to Spot It:** Stock undercuts a prior low—from **`5–15` days ago (`Mini-U&R`)**, **`15–65` days ago (`Standard U&R`)**, or **months ago (`Macro-U&R`)**—and moves/closes back **above that prior low by any amount** (a penny, a dime, a dollar). Takes `1` day or `2–5` days (**`Slow-Motion U&R`**).
  - **NO volume minimum** and **NO fixed lookback period**! When multiple prior lows sit close together, prefer the earlier/lower low for better risk/reward.
  - **Index Synchronization:** Major market bottoms (like Dec 2018, Mar 2020, Oct 2023) appear as U&Rs/MAU&Rs across `QQQ`/`SPY` and beaten-down leaders long before any Follow-Through Day.
- **When to Skip It:** Chasing `> 3%–5%` above the prior low; closing back *below* the prior low at the bell; **"U&R Happy"** errors (**never** use a brief `1–2` day uptrend pullback low—minimum is a `2–3` week flag low, base low, or IPO issue price—and **invalidate any anchor if the stock dropped `> 20%` below it**; high IV `> 150%` does *not* widen U&R rules!); or **"U&R Happiness"** (staying blindly long when the bar is also a `Shortable Gap-Down` or hitting overhead MA resistance in a bear market).
- **How & When to Enter:** Buy **as close as possible to the prior low itself** as price crosses back above it (start with smaller size on fast index turns).
- **Stop-Loss:** The **prior low itself**, with **`0%–1%` tight default** (or `2%–3%` with smaller size). If stopped out and it immediately reclaims that same low, **re-enter immediately**.
- **How to Handle & Exit:**
  - **Bull / Market Bottom Turn:** Hold and trail up through `10-dma`/`20-dema`/`50-dma` as an intermediate trend.
  - **Bear Market:** Treat strictly as a **quick swing bounce (`1–3` days / "one-day wonder")**—sell into overhead `20-dema`/`50-dma`/`Windowsill` resistance, and **flip short** if the U&R fails back below the prior low!

#### 8. Moving Average Undercut & Rally (`MAU&R`)
- **What It Is:** Same concept as a Price U&R, except the stock shakes out **below a key moving average** (`20-dema`, `50-dma`, `65-dema`, or `200-dma`, or `10-dma`) and reclaims back above that line (**must be a quick `1–2` day shakeout feel**, or `1–5` days max—reclaiming an MA after living beneath it for ~1 month is NOT an MAU&R, only `BFPP`/`BFBGU`). Also watch for **secondary-offering `MAU&Rs`** (reclaiming `20-dema` on volume exceeding the offering share count) and skip **inert 2nd-day bounces** that fail back below `10-dma`/`20-dema` (those are short entries!).
- **When to Use It Over a Price U&R:** If a Price U&R triggers while an overhead MA sits right above your head, wait for the stock to reclaim the MA and enter as an `MAU&R` instead.
- **Entry / Stop / Exit:** **NO volume requirement.** Enter right at the MA (`<= 1%–2%`, "at the point of impact") as price crosses back above it; use the MA minus `1%–3%` porosity as your selling guide. Flip short on failure in choppy/bear regimes.

#### 9. Bottom-Fishing Pocket Pivot (`BFPP`)
- **What It Is:** A Pocket Pivot (`> max 10-day down-volume`) occurring **near the absolute lows of a beaten-down pattern, well below the `50-dma` and `200-dma`**.
- **How to Spot It:** Prior deep drop (`>= 25%–30%` to `-80%`), followed by **stabilization / contracting selling volume** (or `U&R`/`VDU`/`HGS Bingo` oversold washout), then a Pocket Pivot reclaiming/bouncing off the **`10-dma` or `20-dema`**. Strongly dependent on a **general market turn**—**NEVER buy BFPPs in an ongoing bull market** (where a stock below its `50-dma` is just a broken laggard).
- **When to Skip It:** Stock is still in a freefall with zero stabilization; bull-market laggard; brand-new IPO; or bouncing inside a bear flag with no market turn.
- **How & When to Enter:** Near the close on the BFPP day (or 1–2 day `VDU` retest). If the BFPP clears both `10-dma` and `20-dema`, upgrade your stop to the higher `20-dema`.
- **Stop-Loss:** Reclaimed `10-dma`/`20-dema` (`1%–3%` porosity).
- **How to Handle & Exit:** Because the `50-dma` and `200-dma` sit overhead, **sell `50%` (partial profits) into fast surges hitting `50-dma` resistance** (e.g., `+20%` in 2 days) and look to re-enter on a ~50% `VDU` pullback to the `20-dema`—or hold if a 2nd PP blasts cleanly through the `50-dma`.

#### 10. Roundabout Pocket Pivot (`RAPP`)
- **What It Is:** Like a `BFPP`, except the stock has already stopped falling and spent **weeks rounding sideways with a slight upward bias**, carving out a saucer/cup bottom before firing a Pocket Pivot through the `20-dema`, `50-dma`, or `200-dma`.
- **When to Skip It:** V-shaped spike within `< 2 months` of a violent crash without closing `> 50-dma`; active downtrend making lower lows.
- **Entry / Stop / Exit:** Buy on the RAPP (or `1–2` day `VDU` retest if day 1 stalls at `50-dma`/`200-dma` confluence). Stop at cleared MA minus `1%–3%` porosity; resets Seven-Week Rule clock once above `50-dma`.

#### 11. Bottom-Fishing Buyable Gap-Up (`BFBGU`)
- **What It Is:** Same exact math as a standard `BGU` (`Gap >= 0.75 × ATR40`, `Volume >= 1.50 × 50-day avg`, `$5M+/day` liquidity), occurring **at pattern lows** (below `50-dma`/`200-dma`) on a concrete catalyst (earnings, Fed/macro pivot, legislation/subsidy, or group turn—ideally confirmed by sympathy peers).
- **Nuances & Execution:**
  - **Use a 5-Minute Chart on Wild Openers:** If an earnings BFBGU whips around at the open (like `PLTR` May 2023), check the 5-minute chart to pinpoint the true intraday low, or wait for a `1–4` day `VDU` pullback toward `bfbgu_low` or newly cleared `20-dema`/`50-dma`/`200-dma`.
  - **Avoid "Flash-in-the-Pan" Traps:** Skip gap-ups reversing at left-side resistance to close near lows (`One-Day Wonders`). Analyst-upgrade BFBGUs tend to have shorter lifespans than earnings/macro catalysts.
- **Stop-Loss & Management:** `bfbgu_low` (or cleared `50-dma`/`200-dma`) minus `1%–3%` porosity. Expect initial chopping against left-side overhead congestion; once it clears the `50-dma`, raise your stop to the **`50-dma`** to lock in a floor.

#### 12. `LUie` ("L" into "U") Upside Resolution
- **What It Is:** A sharp drop followed by a **flat horizontal shelf (`"L"`)** hugging the `10-dma` or `20-dema`. Because it looks like a Bear Flag, short-sellers crowd in—then a `VDU` hold or Pocket Pivot launches it upward into a **`"U"`**.
- **Entry / Stop / Flip:** Buy along the `10-dma`/`20-dema` base of the `"L"` on a `VDU` day or upside `5-day`/`10-day` PP. Stop `1%` below the `10-dma`/`20-dema`/shelf low—and if it breaks *down* instead of up, **360-degree flip short** as a Bear Flag!

#### 13. Wyckoffian Retest ("Test for Supply") *(and Why `U&R` Replaced `Shakeout+3`)*
- **What It Is:** A stock sets a low, bounces on strong volume, and pulls back toward that low **without quite reaching/undercutting it** while **volume dries up sharply (`VDU`)**, proving selling supply is gone (often landing right on `10-dma`, `20-dema`, or `200-dma`).
- **Entry / Stop:** Buy on the quiet `VDU` higher-low retest; stop `1%` below that prior low (or supporting MA).
- *(Historical note: Morales retired O'Neil/Livermore's old **`Shakeout+3`**—buying `3` points above a prior base low—because waiting `+3` points forces `7%–8%` stop risk. Use `U&R` right at the prior low instead.)*

---

### Group C: Round-Number Momentum

#### 14. Livermore Century Mark Rule (Long)
- **What It Is:** When a fresh leading stock clears a **`$100` multiple** (`$100, $200, $300, ..., $900`, or the **`$1,000` "Millennial Mark"**; **NOT `$50`**) decisively, momentum often carries it `10–20+` points quickly—and **Century Marks overshadow GUPPs, BGUs, and PPs**. *(Note: repeated stock splits obscure old names; skip already-extended vertical sprints or pre-earnings moves without cushion.)*
- **Crucial Rule:** **Volume is NOT required** to trigger a Century Mark buy!
- **Entry & Stop:** Buy within **`~2%` above** the Century Mark (even on the 5th–7th attempt if clean), using the **Century Mark itself with `~1%` porosity** as your stop (or `3-dema`/`6-dema` on blistering FOMO runs that stretch `+40%+` past `10-dma`). If it reverses back below `$100`, immediately **360-degree flip short** (`Century Mark in Reverse`)—and flip right back long if it reclaims `$100`!

---

## 4. Every Short Setup Explained Simply (`S1`–`S10`)

### Non-Negotiable Rules Before Shorting Anything
1. **Never Short on Valuation ("High P/E") Alone:** Expensive stocks can double or triple further while an uptrend is intact. Wait for visible distribution and a trend break.
2. **Don't Wait for "-20% Bear Market" Headlines (or Cover on FTDs):** In 2025 (*OWL Handbook 2*), Morales officially discarded both the 2004 "short only in bear markets" rule AND the old rule to cover all shorts on a Follow-Through Day. Former leaders routinely top during normal `7%–19%` bull corrections (hierarchy from earliest to latest: **`DTSS` → `LSFB` → `H&S`**)—and major bear markets unfold in **`3–4` downward waves**. Also **never start fresh reactionary shorts after an index already slices `50-dma`/`100-dma` into congestion**.
3. **Liquidity Minimum:** Target former **"Big Stock" leaders** trading **`>= 1M–2M` shares/day** (`2M–5M+` preferred) so you can cover in a few mouse clicks. If forced to short `< 1M/day`, cap position at **`0.5%` of average daily volume** or **`5%` of account equity** (whichever is smaller).
4. **The `1%` Max Equity Risk Sizing Formula:** Never let any short position's stop-loss risk more than **`1%` of your total account equity**:
   - *Formula:* `Max Position Size = (1% × Account Equity) ÷ Stop %`
   - *Example (`$100,000` account, `$1,000` max risk):* A **`4%` stop** allows a **`25%` (`$25,000`) position**; a **`10%` stop** allows only a **`10%` (`$10,000`) position**.
5. **Tight `3%–5%` Stops & Reverse-Layering:** Default upside stop is **`3%–5%`** (`3%` if rallying against you on heavy volume). Optionally peel off in thirds (**`1/3` at `+3%`, `1/3` at `+5%`, `1/3` at `+7%`**).
6. **Mandatory Pocket Pivot Cover Rule:** Regardless of your `%` stop, **if a stock you are short flashes a valid upside Pocket Pivot, COVER IMMEDIATELY.**
7. **Avoid `No-Man's-Land` & 3rd-Leg Exhaustion:** Never chase obvious downside breakouts or short far below resistance (`> 3%–5%` below overhead MAs), and never short a 3rd-leg earnings gap-down slamming into major base support.

---

### Core Short Setups (`S1`–`S10`)

#### 1. Double-Top Short-Sale (`DTSS`) *(Morales's Primary Modern Short)*
- **What It Is:** The bearish mirror of a `U&R`. A stock pokes up to or slightly above a **prior left-side peak** (or failed breakout / `SUFB` double-bottom midpoint) and reverses back below that peak, trapping breakout buyers.
- **How to Spot It:** Look for a clean prior swing high (`mini-double-top` if `< 15` days prior; standard if weeks/months prior), often preceded by `Doji` / `Spinning Top` churning candles at highs.
- **How & When to Enter:** Short the moment price **reverses back below the left-side peak** (on daily or intraday `5m 620-chart` peak).
- **Stop-Loss & Flip:** Use the **left-side peak itself** (or intraday reversal high if `< 1%` higher) **`+ 1%` porosity** as your covering guide. If it blasts cleanly back above the peak, cover (and consider flipping long in bull tape).
- **How to Handle & Exit:** Take quick swing covers at `20-dema`/`50-dma` support or prior-low `U&Rs`, or trail `20-dema` if major MAs crack underneath.

#### 2. Moving Average Resistance Short / Bear Flag & Bear Flag Shake-In
- **What It Is:** Instead of shorting obvious breakdowns into support, short **weak rallies into overhead resistance** (`10-dma`, `20-dema`, `50-dma`, `200-dma`, or a prior gap-down **`Windowsill`**) or tight Bear Flags (`"L"` shapes / pennants).
- **Three Classic Triggers:**
  - **VooDoo Wedging Rally:** Stock drifts up `2–5+` days into an overhead MA or flag top on **`<= -35%` (ideally `-45%+`) below-average volume**—buyers have run out of gas.
  - **Bear Flag Shake-In:** Stock pokes slightly *above* the top of a Bear Flag (and/or overhead `50-dma`/`200-dma`) and immediately reverses back inside the flag.
  - **Heavy-Volume Stalling / Outside Reversal:** Rallies up into resistance on big volume and reverses to close near the low.
- **Proximity Rule (Crucial!):** Aim to enter **`<= 1%` from the overhead moving average** (`2%–3%` max). Note that rallies can occasionally overshoot an MA by `2%–5%` into prior congestion—wait for the reversal or a `5m 620` bearish MACD cross/stretch right at the MA.
- **Stop-Loss & Exit:** Resistance line **`+ 1%` default** (`2%–3%` max porosity). Cover at prior-low `U&Rs`, rapid `10%–20%` drops (`Piggy Sense`), or `620` MACD stretch; trail sustained downtrends using the **`20-dema`** (or **`10-dma`** in waterfall crashes).

#### 3. Head-and-Shoulders (`H&S`) Top *(and Fractal / Rolling Variants)*
- **What It Is:** Classic multi-month institutional topping pattern (`8–12+` weeks past peak; `6` weeks for fast movers, `6+` months for mega-caps). Includes variants with **ascending or flat necklines**, **two heads (`Hydra`)**, **narrow 2-week heads (`Pinhead / Zippy`)**, **nested `Fractal` H&S** inside the head/right shoulder, **`Rolling Top / Mountain Range`** descending channels, and compressed **`Squat`** H&S tops.
- **How to Spot It:** Strong prior uptrend -> heavy-volume break off the peak slicing `50-dma` -> weak `VDU` right-shoulder rally (`>= 2` weeks) into `20-dema`, `50-dma`, or `200-dma`. Look for a **weekly `Black Cross`** (`10-wma < 40-wma`), which often leads the daily Black Cross.
- **How & When to Enter:** **Do NOT chase the crowd's neckline breakdown!** Short **weak/VDU rallies into the upper right shoulder** (or fractal H&S inside the head) near `20-dema`/`50-dma`/`200-dma`. Optionally split into `3+` tranches ("massaging in").
- **Stop-Loss & Exit:** `3%–5%` stop (`+1%–3%` above MA/right shoulder peak); immediate cover on any Pocket Pivot. Target `15%–30%` (`10%–20%` in 2022 chop), covering into `U&Rs` of prior lows/`200-dma` and re-shorting dead-cat bounces (**campaigning**).

#### 4. Late-Stage Failed Base (`LSFB`), `HLFs` & "Walking the Plank"
- **What It Is:** A late-stage (`3rd–5th+` stage) **OR "Later-Stage"** (`1st/2nd`-stage FOMO IPO `2–3` week flag or **`HLF` High, Loose Flag `> 25%` deep** after a rapid run) breakout fails back inside the base and **breaks below the `20-dema`** (the modern OWL confirmation of an LSFB-in-progress) and `50-dma`.
- **How & When to Enter:** Aggressive early short on **`10-dma` break** -> confirmed short on **`20-dema` break** (especially on a `Reverse Pocket Pivot`) -> first tactical cover / bear-flag floor at **`50-dma`** -> re-short on **`50-dma` break** or `VDU` bounce into `50-dma`, OR add on a **"walking the plank"** 3-day tight flag (or `>= 2`-week **`Ledge`**) on VDU volume.
- **Stop-Loss & Exit:** `20-dema` / `50-dma` / failed pivot `+ 1%–2%` (`3%–5%` max). If `10-dma` is only `~2%` above `20-dema`, either allow porosity or cover at `20-dema` and re-short higher. In choppy bears, use **short campaigning** (cover near EOD or trim to a tiny overnight "sleeping point" to dodge `+16%` gap-up squeezes).

#### 5. Punchbowl of Death (`POD`)
- **What It Is:** An oversized, violent `LSFB` in a former hot momentum stock showing a "Dr. Jekyll to Mr. Hyde" shift into wide, erratic swings: a crash of **`>= 45%–50%+`** (typically `45%–63%`) followed by a **steep, V-like right-side rush** straight back near old highs (`15–28` weeks total; `8–26` weeks in hot IPOs).
- **The #1 Rule (`20-dema` Gate):** **A deep punchbowl is NOT a POD until it BREAKS BELOW its `20-dema` on heavy volume!** Do *not* short weak pullbacks inside the right-side handle prematurely (before the `20-dema` breaks, only the exact left-side peak is shortable as a `DTSS` or `Century Mark`).
- **How & When to Enter:**
  1. Heavy-volume reversal off the right-side climax slicing **`20-dema`**.
  2. Low-volume (`VDU`) rally back into the underside of `20-dema` or `50-dma`.
  3. **Ultra-V Bounce Trap:** Violent bounce off `50-dma` that pops back *above* `20-dema` and dies on a `VDU` day.
- **Stop-Loss & Exit:** `20-dema` `+ 1%–3%` porosity (`3%–5%` max). Expect initial pause/support at `50-dma` before breaking lower; trail `20-dema`.

#### 6. Shortable Gap-Down (`SGD`)
- **What It Is:** Inverse of a `BGU`—a heavy-volume (`>= 1.50×` avg) earnings/news gap-down (`>= 0.75 × ATR40`) slicing below `50-dma`, `200-dma`, or an H&S neckline on the *right side* of a topping pattern.
- **When to Skip It (Crucial!):** **NEVER short an SGD if the stock was already in a `>= 3-week` downtrend or 3rd down-leg landing on major base support** (exhaustion bounce risk!).
- **How & When to Enter & Stop:**
  - *If gap lands near (`1%–2%`) below a breached MA (`50-dma`/`200-dma`):* Short immediately using `MA + 1%–2%` porosity as stop.
  - *If gap lands far below MAs (`~7%+`):* Wait `10–30` minutes (or watch `5m 620-chart`) until the **intraday high (`sgd_high`)** is established, then short near `sgd_high` using `sgd_high` as your stop. Weak rallies back toward `sgd_high` over the next several days remain shortable.

#### 7. Shortable Gap-Up (`SGU`) / Gap-Up Reversal
- **What It Is:** A broken/downtrending stock gaps up (earnings, upgrade, or hype) into overhead resistance (`50-dma`, `200-dma`, `DTSS` peak, `Windowsill`, or `Century Mark`) or on weak non-BGU volume (`< 1.50×` avg) and fails.
- **How & When to Enter:** Use the **`5m 620-chart`** (pre-open or first `5–30` minutes bearish MACD cross or intraday double-top candle wicks) to catch the failure off the morning peak—or flip short on a `360-degree` break below an attempted `BGU`'s opening low.
- **Stop-Loss & Exit:** **SGU intraday high** or overhead MA/resistance `+ 1%–2%`. Cover at prior-low `U&Rs`, `10%–20%` gain, or `620` MACD stretch.

#### 8. Livermore Century Mark Rule in Reverse
- **What It Is:** When a stock stalls right at or fails back below a **`$100` multiple** (`$100, $200, $300, ..., $1,000`) for the first time (especially out of an `LSFB`/`POD`), it often plunges `-40%` to `-50%+`.
- **Entry / Stop / Flip:** Short as price drops back below the Century Mark (with `10-dma` break as an aggressive secondary confirm). Stop `1%` above the Century Mark—and if it re-clears the Century Mark, immediately **360-degree flip long**.

#### 9. Exploding Rocket Stock Short *(Quantitative Climax Setup)*
- **What It Is:** A stock launches from a `> 2×` volume breakout and surges **`>= 4.5×` (`+350%+`) in `4 weeks` or less (`<= 20` trading days)**. *(If it bases sideways tightly for `> 2 weeks`, the launch price resets to that base's high. Moves taking `> 4` weeks do NOT qualify.)*
- **Track Record (1991–2008):** `95.7%` profitable; `84.2%` fell **`>= 50%` from peak** (`94.8%–98.5%` for `>= 6.5×` moves). Caveat: borrow is available on only `~50%` of cases.
- **How & When to Enter:** Wait for the absolute peak; identify the **first down-close day off the peak**, and short on a stop-order **below that first down-day's intraday low**. **Size smaller than normal** (because `15.8%` of rockets bounced `> 17%` adversely before collapsing).
- **Stop-Loss & Exit:** Hard stop at the **absolute pattern peak high** (only `4.3%` hit it). Cover **`50%–100%` at `-50%` off the peak**, where violent dead-cat bounces erupt.

#### 10. Blanket Inverse ETF `620` Shorts (`SQQQ`, `SOXS`, `TZA`, `SPXU`, `UVXY`) & Special Shorts
- **Proxy ETF Shorting:** When Big-Stock NASDAQ (`QQQ`), Semis (`SMH`/`SOXX`), Russell 2000 (`IWM`), or S&P 500 (`SPY`) hit daily overhead resistance synchronously—or borrows are scarce—buy **`SQQQ`**, **`SOXS`**, **`TZA`**, **`SPXU`**, or **`PSQ`** directly on a **`5m 620-chart` bullish MACD cross** when the underlying index rejects resistance.
  - **No Pyramiding on 3x Inverse ETFs:** Size full at the first optimal entry! Hold Leg 1 through minor `20-EMA` leakage unless it returns to entry—OR bag partial/full profits on `~8%–12%` vertical `6-EMA` surges when orange MACD bends, and re-enter if `20-EMA` dips without `6-EMA < 20-EMA` + MACD stretch & cross. On `SQQQ` probes, cap risk at **`$0.10/share`**.
  - **VIX-Low `UVXY` Rotation:** When `VIX` sits near lows (`~15`) eyeing a broader crash cascade, back off `SOXS` size and rotate a smaller stake into `UVXY`.
- **Flameout IPOs & Rumor Spikes:** Short hot IPOs `8–13` weeks post-launch breaking `20-dema`/`50-dma` back toward IPO price, or morning buyout-rumor spikes inside broken charts that stall and close below the `200-dma`.

---

## 5. How Market Regime Changes Everything

Never trade a setup in a vacuum—the exact same pattern plays out completely differently depending on the market tape:

### Reading the Market: Classic `MDM` vs. Modern `OWL`
- **Classic Dr. K Market Direction Model (`MDM`):**
  - **Distribution Days (Counted ONLY on NASDAQ):** Volume `>` prior day AND (`close <= -0.1%`, OR flat/slightly up `< +0.1%` closing in the **lower `25%`** of its range, OR wide-range high-volume churning—excluding pure OpEx/rebalance skews unless down wide). **`5` DDs in `20` trading days** triggers *Sell Signal Standby*; breaking that day's intraday low triggers *Sell*.
  - **Follow-Through Days (`FTD` on NASDAQ or S&P 500):** Days `4–7+` (Day `3` only in rare 3-up-rising-vol or tight-3-week cases) gaining `>= ~1.5%` (volatility-scaled `1.0%–2.1%`) on higher volume than the prior day.
- **Modern OWL Regime Overlay (2020–2024):**
  - Morales **no longer relies on FTDs** (calling them lagging in QE/algo markets). Instead, major bottoms are spotted via **Index-Synchronized `U&Rs` / `MAU&Rs`** (e.g., `QQQ`/`IXIC` undercutting a prior low or `200-dma` while `3+` leaders print `U&Rs` alongside extreme bearish **AAII**, **NAAIM**, **put-buying**, or **HGS Bingo** readings).
  - Judge regime live by **tape feedback**: are breakouts/PPs holding (`Target-Rich Bull`), failing quickly (`Target-Scarce / Choppy`), or are `U&Rs` bouncing only 1–3 days into overhead MAs (`Bear Market`)?

| Setup | In a `Bull Market` (e.g., 2020 Q2–Q4) | In a `Choppy / Sideways Market` (e.g., 2011) | In a `Bear Market` (e.g., 2022 Q1–Q4) |
|---|---|---|---|
| **Pocket Pivots & BGUs** | Full sizing; add via `CPPs`; trail with **Seven-Week Rule** (`10-dma`/`20-dema`/`50-dma`). | Half/smaller sizing; tighter `10-dma`/`20-dema` exits; rotate stagnant `1–2 wk` PPs. | Avoid standard PPs; only trade catalyst `BFBGU`/`BFPP` off deep lows as quick swings. |
| **U&R / MAU&R** | Launches sustained multi-week/month uptrends; hold and pyramid. | Swing trade to prior range highs; respect `1%` porosity and re-enter if shaken out. | **Short-covering signal & 1–3 day ("one-day wonder") bounce** into overhead MAs—take profits fast and flip short on failure! |
| **Short Setups** | Skip (except isolated 2–3 day tactical hedges or decoupled leaders). | Quick `10%–15%` hit-and-run; cover immediately at first `U&R`. | Main campaign (`DTSS`, `MA/Bear Flag`, `POD` post-`20-dema` break, `SGD`/`SGU`); take `10%–20%` (`Piggy Sense`) or `15%–30%` and campaign `U&Rs`. |

---

## 6. Pre-Trade, In-Trade & Exit Checklist

1. **Before Entering:**
   - **Thematic Watchlists Over Blind Screens (`2026`):** Don't run blind setup scans or filter out low `EPS`/`RS` stocks—curate focused thematic/group watchlists and scroll them in real time.
   - **Earnings Roulette Check:** Is earnings (or a key supplier/peer's earnings) within **`1–2` weeks**? If yes, pass or trade strictly hit-and-run to close *before* the release. Never hold full size across earnings without a **`10%–15%+` profit cushion**.
   - **Liquidity & Price Check:** Longs `>= $10` and `>= 350k–500k` shares/day (`$5M+/day` for BGUs); shorts `>= 1M–2M+` shares/day.
   - **Stop Distance & Size:** Define your exact selling guide (`MA`, `prior low`, `BGU low`, `Century Mark`) + porosity (`0%–3%`) **before** clicking buy/short. For shorts, enforce `<= 1%` max equity loss.
2. **While in the Trade:**
   - **Never Average Down**—only pyramid upward on valid `CPPs`, `5-day PPs`, `VDUs`, or `BGUs` (**never pyramid 3x inverse ETFs**; for 2x commodity ETFs like `AGQ`, chart the 1x underlying `SLV` and scale `0.75×` per `+10%`).
   - **Long & Short Campaigning:** In high-ATR choppy markets, trim extended longs/shorts down to a tiny overnight "sleeping point" before the close and rebuild next morning.
   - **Force-Feed Capital:** When out of cash and a stronger leader triggers, trim/sell your weakest laggard.
   - **No-Target Discipline (Longs):** Don't sell healthy bull winners at arbitrary `%` targets—let MA/Century Mark selling guides and `MAU&R` behavior manage the trend.
3. **Emergency & Exit Rules:**
   - **`> 15%` Gap-Down Open:** Sell immediately at the open, no questions asked.
   - **High-Volume `50-DMA` Slice:** Sell immediately without waiting for Day-1's low break.
   - **Parabolic Climax:** Sell on massive-volume stalling gap-ups after `8+` straight up-days / multi-month runs.
   - **Short Mandatory PP Cover:** Cover any short immediately if it flashes an upside Pocket Pivot.

---

## 7. Quick-Reference Cheat Sheet (All 25 Setups)

| Setup | Side | Simple Trigger | Stop / Selling Guide | #1 Trap to Avoid | Best Market Regime |
|---|---|---|---|---|---|
| **Standard Pocket Pivot (`PP`)** | Long | Up day (upper half), vol `>` max down-vol of prior 10d, off `10-dma`/`50-dma` | `10-dma`/`20-dema`/`50-dma` (`1%–3%` porosity) | Extended above `10-dma`, V-shape, wedging, under `50-dma` | Bull / Recovery |
| **Gap-Up Pocket Pivot (`GUPP`)** | Long | Gap-up on 10d PP vol (`< 1.50×` BGU vol) | Nearby MA, or **GUPP intraday low** (`1%–2%`) | Chasing extended past GUPP range | Bull / Recovery |
| **Continuation PP (`CPP`)** | Long | 10d PP along rising `10-dma` after base breakout | `10-dma` (or add low); **does NOT reset 7W clock** | Extended above `10-dma` without tight pause | Bull |
| **Five-Day PP (`5-Day PP`)** | Long | Vol `>` max down-vol of prior 5d (cluster of 2–5) | `10-dma`/`20-dema`/`50-dma`/`65-dema` (`1%–3%`) | Mechanically chasing single 1-day spike | Bull / Choppy |
| **VooDoo Pullback (`VDU`) & Slingshot** | Long | Pullback/pause to MA on `<= -35%` (ideal `-45%` to `-65%`) avg vol | Supporting MA (`1%` default, `2%–3%` smaller size) | `-25%` to `-32%` volume (not dry enough); downtrend bounce | Bull / Recovery / Choppy |
| **Buyable Gap-Up (`BGU`)** | Long | Gap `>= 0.75 × ATR40` & vol `>= 1.50×` avg (non-downtrend) | **BGU intraday low** (`1%–2%` porosity; `0%` if flawed/extended) | Vol `< 1.50×` (`1.48×` fails); sideways stall decay | Bull / Recovery |
| **Base Breakout / Re-Breakout** | Long | Breaks base high (`<= 5%` past) on `>= 1.50×` avg vol or PP vol | `10-dma`/`20-dema`/`50-dma` (max `7%–8%`) | Chasing `> 5%` late or buying `SUFB` in chop | Bull |
| **Price U&R (`Mini`/`Macro`/`Slow`)** | Long | Undercuts prior meaningful low & reclaims it (any vol) | **Prior low** (`0%–1%` default, `2%–3%` small size) | Holding blindly into bear overhead MA (`U&R Happiness`) | Recovery (trend) / Bear (bounce) |
| **MA Undercut & Rally (`MAU&R`)** | Long | Undercuts `20-dema`/`50-dma`/`65-dema`/`200-dma` & reclaims MA | **Reclaimed MA** (`1%–3%` porosity) | Entering extended `> 2%–3%` above MA | Recovery / Bull / Choppy |
| **Bottom-Fishing PP (`BFPP`)** | Long | 10d PP near deep lows (`< 50/200-dma`) after stabilization | Reclaimed `10-dma`/`20-dema`; **trim `50%` at `50-dma`** | Buying in an ongoing bull market or active freefall | Recovery Turn (market sync) |
| **Roundabout PP (`RAPP`)** | Long | 10d PP off rounding saucer base through `20-dema`/`50-dma`/`200-dma` | Cleared MA (`1%–3%` porosity) | V-shaped spike `< 2` mos after crash below `50-dma` | Recovery / Bull |
| **Bottom-Fishing BGU (`BFBGU`)** | Long | `BGU` math (`>= 0.75× ATR40`, `>= 1.50×` vol) at deep lows | **BFBGU intraday low** (`1%–3%`), then upgrade to `50-dma` | One-day wonder reversing at left-side congestion | Recovery / Bear Bounce |
| **`LUie` ("L" into "U")** | Long | Sharp drop -> flat `"L"` shelf on `10-dma`/`20-dema` -> `VDU`/`PP` up | `10-dma`/`20-dema` / shelf low (`360` flip short if breaks) | Buying before `VDU`/`PP` fires | Recovery / Choppy |
| **Wyckoffian Retest** | Long | Bounce on big vol -> higher-low retest near prior low on `VDU` | Prior low / supporting MA (`1%` porosity) | Heavy-volume retest or undercut without reclaim | Recovery / Post-BFBGU |
| **Century Mark Long** | Long | Clears `$100` multiple (`$100..$1,000+`; **no vol needed**) | **Century Mark** (`~1%` porosity; buy within `~2%`) | Treating `$50` as Century Mark or chasing `> 2%` | Bull |
| **Double-Top Short (`DTSS`)** | Short | Pokes above/at left-side peak & reverses back below it | **Left-side peak** `+ 1%` (or intraday reversal high) | Shorting strong high-vol bull breakouts holding highs | Bear / Choppy / Tops |
| **MA Resistance / Bear Flag & Shake-In** | Short | `VDU` wedge or flag shake-in `<= 1%` (`2%–3%` max) from MA/`Windowsill` | Overhead MA / flag high `+ 1%–3%` | Shorting in `No-Man's-Land` far below MAs | Bear / Choppy |
| **Head & Shoulders (`H&S`) Top** | Short | Weak `VDU` rally into right-shoulder / `50-dma` / `200-dma` (`8–12w+` post-peak) | Right shoulder / MA `+ 1%–3%` (`3%–5%` max) | Chasing obvious neckline breakdowns | Bear Waves 1–2 / Corrections |
| **Late-Stage Failed Base (`LSFB`)** | Short | Late/HLF breakout fails `<` pivot & **`20-dema`** (or 3d `"plank"` / 2w `Ledge`) | Failed pivot / `20-dema` / `50-dma` `+ 1%–2%` | Ignoring quick reclaim + Pocket Pivot cover | Bear / Market Top |
| **Punchbowl of Death (`POD`)** | Short | Deep `>= 45%–50%+` cup, steep right rush, **heavy-vol break `< 20-dema`** | **`20-dema`** `+ 1%–3%` | **Shorting before `20-dema` actually breaks** | Bear Rally Reversals |
| **Shortable Gap-Down (`SGD`)** | Short | Heavy gap-down slicing `50-dma`/`200-dma`/neckline on right side | **`SGD intraday high`** (or breached MA if `1%–2%` away) | Shorting after `>= 3-week` downtrend / 3rd leg at support | Bear Waves 1–2 |
| **Shortable Gap-Up (`SGU`)** | Short | Weak/broken stock gaps up into resistance or `< 1.50×` vol & reverses (`620`) | **SGU intraday high** or overhead MA/peak | Shorting valid high-vol `BGU`/`BFBGU` holding lows | Bear / Choppy |
| **Century Mark Short** | Short | Stalls at or fails back below `$100..$1,000+` mark | **Century Mark** `+ 1%` (`360` flip long on reclaim) | Holding short after reclaim above Century Mark | Bear / Late-Stage Tops |
| **Exploding Rocket Short** | Short | `>= 4.5×` in `<= 4 wks` from `> 2×` vol launch -> break `<` 1st down-day low | **Absolute pattern peak high** (smaller size; cover `-50%`) | Shorting moves that took `> 4 wks` or before 1st down-day low break | Any Regime (Climax) |
| **Proxy ETF `620` (`SQQQ`/`SOXS`)** | Short Proxy | `QQQ`/`SMH` daily at overhead resistance + inverse ETF `5m` MACD cross up | **`$0.10` max probe stop** on `SQQQ` (or `20-EMA` 5m) | Holding 3x ETFs through chop without daily resistance | Bear / Choppy |
