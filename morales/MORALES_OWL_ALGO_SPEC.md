# Gil Morales (O'Neil Disciple / OWL) Algorithmic Setup & Execution Specification

**Canonical Source:** Full 12-PDF corpus in `/Users/amirbaram/Documents/code/EPs/morales/` (4 books + 8 quarterly Gilmo Report Almanacs, 2010–2024) **PLUS** authenticated member posts from `https://theowltrader.com/market-feed/` (`May 25, 2023 – December 14, 2026`, including *Glossary & Trading Methods*, *OWL Handbook 2 – Short Selling*, *Education*, and *Trading Methods & Psychology*).  
**Purpose:** Machine-actionable, deterministic specification of every Gil Morales / Chris Kacher setup, entry rule, initial stop, position-sizing rule, trade-management state machine, and exit/flip protocol—structured so downstream Python scanners and live execution-suggestion engines can implement them directly.

---

## Section 0 — Corpus Provenance, Chronological Evolution & Specification Conventions

### 0.1 Source Corpus Inventory

| ID | File | Authors & Year | Pages | Role in Specification |
|---|---|---|---:|---|
| `[OWL24]` | `The-OWL-Handbook-April-2024-Revised-Edition.pdf` | Gil Morales (2024) | 106 | **Primary modern long-side canon.** Formalizes 10-day PP, CPP, BGU, 5-Day PP, VDU, BFPP, RAPP, BFBGU, Price U&R, MAU&R, `65-dema`, `1–3%` porosity, and post-QE/ETF chop adaptations. |
| `[TLOD10]` | `Trade_Like_an_ONeil_Disciple_-_Gil_Morales.pdf` | Gil Morales & Chris Kacher (2010) | 470 | **Original O'Neil Disciple foundation.** Exact PP 10-day max down-volume rule, BGU `>= 0.75 * ATR40` & `>= 1.5 * Vol50` formula, 7-Week Rule, MA Violation rule, Exploding Rocket Stocks, and Dr. K's Market Direction Model (MDM). |
| `[COCKPIT13]` | `In_the_Trading_Cockpit_with_the_ONeil_Disciples_-_Gil_Morales.pdf` | Gil Morales & Chris Kacher (2013) | 591 | **Edge-case & disqualifier bible.** 40 PP exercises, 32 BGU exercises, FSLR/APKT simulations, 70 FAQs, 1–2% vs 0% BGU porosity rules, >15% gap-down open dump rule, and 2011 choppy-market adaptations. |
| `[SHORT15]` | `Short-Selling_with_the_ONeil_Disciples_-_Chris_Kacher.pdf` | Gil Morales & Chris Kacher (2015) | 441 | **Short-side foundation.** Revised 6 Golden Rules, H&S (and fractal/Hydra/Pinhead/Rolling/Squat variants), LSFB, POD, Livermore Century Mark Reverse, VDU rallies, Bear Flags, Shortable Gap-Downs, U&R covering, and 91 Templates of Doom. |
| `[G20Q1]`–`[G20Q4]` | `Gilmo_Almanac_2020_Q1.pdf` .. `Q4.pdf` | Gil Morales (2020) | 1,816 | **Live 2020 crash + V-bottom + QE-bull reports.** Establishes `20-dema` (EMA), `65-dema`, 5-minute `620-chart` rules, `U&R`/`MAU&R` live entries, `LUie`, `Wyckoffian Retest`, `Slingshot`, `Axis-Line`, `Earnings Roulette`, and `360-degree` flipping. |
| `[G22Q1]`–`[G22Q4]` | `Gilmo_2022_Q1-1.pdf` .. `Q4-2.pdf` | Gil Morales (2022) | 2,031 | **Live 2022 rising-rate bear-market reports.** Codifies post-2015 shift to `DTSS`, `POD` (`20-dema` break gate), `SGD`, `SGU`, `Bear Flag Shake-Ins`, `Windowsill`, `Piggy Sense`, `No-Man's-Land`, `U&Rs` as bear cover-points, and `SQQQ`/`SOXS`/`UVXY` 620-probing. |
| `[OWL_FEED]` | `theowltrader.com/market-feed/` (`2023-05-25` to `2026-12-14`) | Gil Morales (2023–2026) | ~3,750 posts | **Live 2023–2026 subscription canon & *OWL Handbook 2*.** Codifies `GUPP`/`GUPPy` (`L15`), exact `620-chart` MACD `(6,20,9/10)` settings, `3-dema`/`6-dema` momentum/IPO lines, `-35%` theoretical VDU floor, `LSFB` `20-dema` break gate, `HLF` (`>25%`), `Ledge`, `Reverse Pocket Pivot`, `U&R`/`MAU&R` 1–2d & `-20%` boundary guards, 7-Week Rule diminished utility, `Rule of Three` rejection, anti-blind-screening thematic watchlists, and 3x inverse ETF `620` campaigning/rotation. |

### 0.2 Chronological Evolution: 2010–2015 "O'Neil Disciple" -> 2020–2026 "OWL"

Downstream scripts must account for four explicit methodological shifts stated by Morales across `[G20Q1]`–`[G22Q4]`, `[OWL24]`, and `[OWL_FEED]`:

1. **Market Structure Shift (`[OWL24] pp. 4–7`):** Post-2008 QE/ZIRP, 2018+ corporate debt-funded buybacks, and algorithmic ETF rebalancing (**the ETF Effect**) converted smooth mutual-fund uptrends into mean-reverting chop. Traditional CAN SLIM new-high base breakouts fail frequently; OWL targets **early, low-risk inflection points** (`PP`, `VDU`, `U&R`, `MAU&R`, `BFPP`, `BFBGU`) near support.
2. **Stop-Loss & Timing Shift (`[OWL24] pp. 9–10, 88, 101, 105–106`; `[G20Q2] p. 47, 56`; `[G22Q1] p. 229`):**
   - **Stops:** O'Neil's fixed `7%–8%` breakout stop and Livermore's `10%` stop are **rejected** in favor of tight `0%–1%` (default) or `2%–3%` (smaller-size) porosity around concrete MAs or prior lows, capping losses at `3%–5%` max.
   - **Market Timing:** O'Neil's Follow-Through Day (`FTD`) is de-emphasized/rejected as lagging (`[OWL24] p. 101`; `[G22Q1] p. 229`) in favor of **index-synchronized U&Rs/MAU&Rs** paired with sentiment extremes (AAII, NAAIM, put buying) and stock-level setups.
   - **Short-Side Shift (`[G20Q1] pp. 90–91`; `[G22Q3] p. 268`):** Waiting for full H&S neckline breakdowns is largely replaced by early **Double-Top Short-Sales (`DTSS`)**, cascading **`10-dma` / `20-dema` / `50-dma`** failures, `SGU`/`SGD`, and `Bear Flag Shake-Ins`, plus **360-degree flipping** at key reference levels.
3. **20-Day MA Definition Shift (`[G20Q1]`–`[G22Q4] p. 5`; `[OWL24] p. 33`; `[OWL_FEED 2024-07-18 MASS]`):**
   - In `[COCKPIT13]` and `[SHORT15]`, the rare 20-day line was an **SMA** (`sma20`), and `[SHORT15] p. 165` explicitly ignored the `10-dma`.
   - From **2020 onward (`[G20Q1]`–`[G22Q4]`, `[OWL24]`, `[OWL_FEED]`)**, Morales uses four primary MAs + secondary MAs: **`10-dma` (SMA)**, **`20-dema` (EMA)**, **`50-dma` (SMA)**, **`200-dma` (SMA)**, **`65-dema` (EMA)**, plus **`3-dema` / `6-dema` (EMA)** for blistering momentum & `< 10`-day IPOs. Whenever Morales says *"20-day moving average"* or *"20-day line"* in 2020–2026, it is **strictly the 20-day EMA (`ema20`)**.
4. **2023–2026 OWL Live Refinements (`[OWL_FEED 2023–2026]`):**
   - **Seven-Week Rule Diminished (`2025-10-04`):** `1–3` day MA shakeouts commonly resolve as `MAU&R` long entries rather than true violations, making the 7-Week Rule *"less useful"* in the 2020s; likewise, modern FOMO runs stretch **`+40%+` past `10-dma`** (updating the old `+20%` profit-take heuristic, `2026-09-21`).
   - **Discarded Legacy Rules (`2023-06-28`, `2025-02-11`, `2025-08-03`):** Officially drops covering all shorts on a Follow-Through Day, ignores Distribution Days, rejects O'Neil's `Rule of Three` (*"mostly bunk"*), and rejects blind screens / `EPS` / `SMR` / `RS` rank filters in favor of curated **thematic/group watchlists** (`2026-02-21`).
   - **New Setup & Terms:** Adds **`GUPP` / "Guppy" (`L15`)** (`2026-04-09/10`), **`HLF`** (`> 25%` deep flag, `2026-07-24`), **`Ledge`** (`>= 2`-week bear flag), and **`Reverse Pocket Pivot`** (short-side volume confirmation only, `2025-08-03`).

### 0.3 Rule Tagging Convention

- **`[CANON]`** — Exact rule, formula, numerical threshold, or qualitative principle explicitly stated in the 12 PDFs (always accompanied by source citation).
- **`[ALGO PROXY]`** — Deterministic mathematical proxy designed to operationalize a qualitative Morales "chart-eye" rule (e.g., "tight sideways action", "wedging", "V-shaped", "meaningful prior low", "MACD stretch") for automated Python screening. Every `[ALGO PROXY]` parameter is isolated in Section 5.3 for calibration/backtesting.

---

## Section 1 — Canonical Data Model, Indicators & Primitives

### 1.1 Bar Schemas & Moving Average Identity

> **CRITICAL REPO ALIGNMENT WARNING (`EPs/indicators.py`):**  
> As of this writing, `indicators.py` computes `ema10` (10-day **EMA**) and `sma20` (20-day **SMA**). In Gil Morales's OWL system (`[G20Q1]`–`[G22Q4] p. 5`, `[OWL24] pp. 13–35`), the 10-day line is **SMA (`sma10`)** and the 20-day line is **EMA (`ema20`)**. Any Morales detector module MUST compute `sma10` and `ema20` explicitly rather than reusing `indicators.py`'s `ema10`/`sma20` columns blindly.

#### Daily Bar Inputs (`1D` OHLCV, split/dividend-adjusted as appropriate)
For bar index `t` (`0` = oldest, `t` = current/evaluation bar):
- `open[t]`, `high[t]`, `low[t]`, `close[t]`, `volume[t]`
- `prev_close[t] = close[t - 1]`
- `range[t] = high[t] - low[t]`
- `close_pos[t] = (close[t] - low[t]) / max(range[t], eps)` (range `[0, 1]`; `0` = low of day, `1` = high of day)
- `gap_abs[t] = open[t] - prev_close[t]`
- `gap_pct[t] = (open[t] / prev_close[t] - 1.0) * 100`
- `chg_pct[t] = (close[t] / prev_close[t] - 1.0) * 100`
- `dollar_vol[t] = close[t] * volume[t]`

#### Exact Moving Averages (`[G20Q1]`–`[G22Q4] p. 5`, `[OWL24] pp. 13–35`, `[COCKPIT13] p. 174`, `[OWL_FEED 2025–2026]`)
- `ema3[t]`, `ema6[t]` = `EMA(close, 3)` and `EMA(close, 6)` (`3-dema`, `6-dema` — used on **brand-new IPOs `< 10` days old** before `sma10` exists `[OWL_FEED 2026-12-02]`, and on blistering momentum / Century Mark sprints `[OWL_FEED 2025-08-12, 2026-09-21]`) `[CANON]`
- `sma10[t]` = `SMA(close, 10)` (`10-dma`, magenta on Morales charts) `[CANON]`
- `ema20[t]` = `EMA(close, 20)` (`20-dema`, green on Morales charts) `[CANON]`
- `sma50[t]` = `SMA(close, 50)` (`50-dma`, blue on Morales charts) `[CANON]`
- `ema65[t]` = `EMA(close, 65)` (`65-dema`, black on Morales charts; secondary "final support" below `50-dma`) `[CANON]`
- `sma200[t]` = `SMA(close, 200)` (`200-dma`, red on Morales charts) `[CANON]`
- `w_sma10`, `w_sma40` = Weekly 10-week SMA (~`sma50`) and 40-week SMA (~`sma200`) `[CANON]`
- *(Note: Custom HGSI chart views in `[OWL_FEED 2025-09-12]` also display `18-dema` and `100-dema`, while `2025-08-14` reaffirms `sma10` + `ema20` remain standard for most traders.)*
- *Legacy 2015 Short-Book Compatibility Flag:* `use_legacy_sma20` (`SMA(close, 20)`) may be enabled as a config flag if reproducing `[SHORT15]` backtests verbatim, but `ema20` is canonical for OWL `[CANON]`.

#### Volatility & Volume Primitives
- `tr[t] = max(high[t] - low[t], abs(high[t] - prev_close[t]), abs(low[t] - prev_close[t]))` `[CANON: TLOD10 p. 218]`
- `atr40[t] = SMA(tr, 40)` (used by BGU/BFBGU exact `0.75 * ATR40` formula) `[CANON: TLOD10 p. 218, OWL24 p. 25]`
- `atr14[t] = SMA(tr, 14)` (used as `[ALGO PROXY]` volatility normalizer)
- `vol_avg50[t] = SMA(volume, 50)` (baseline for BGU `1.5x`, VDU `-35%`, and liquidity filters) `[CANON: OWL24 p. 25, G20Q2 p. 306]`
- `rvol[t] = volume[t] / vol_avg50[t]`
- `dollar_vol_avg50[t] = SMA(close * volume, 50)` (`>= $5M/day` minimum for BGU `[CANON: TLOD10 p. 217]`)

#### 5-Minute Intraday Bar Primitives (`5m`, including pre-market & after-hours data in ALL indicator calculations `[OWL_FEED Glossary; 2025-02-23]`)
- `ema6_5m[k]` = `EMA(close_5m, 6)` (orange line on 620-chart) `[CANON]`
- `ema20_5m[k]` = `EMA(close_5m, 20)` (blue line on 620-chart) `[CANON]`
- `macd_line_5m[k]`, `macd_signal_5m[k]` = **`MACD(6, 20, 9)` or `MACD(6, 20, 10)` on Close** `[CANON: OWL_FEED Glossary; Tools of the Trade 2023-05-25]` *(fast orange line `EMA(6) - EMA(20)`, slow blue signal `EMA(9)` or `EMA(10)`; `(8,24,9)` and `(12,26,9)` behave similarly, while `(6,20,9/10)` triggers earlier; never optimize/tweak `[OWL_FEED 2026-07-24]`)*.

### 1.2 Formal Down-Volume & Pocket Pivot Volume Lookback

- **Down-Volume Day Classification (`is_down_day[i]`):**
  - `[CANON]` Morales & Kacher compare PP volume against *"the highest down-volume day in the pattern over the prior 10 days"* (`[TLOD10] p. 176, 196`, `[OWL24] p. 13`), without stating a formal percentage cutoff for single stocks (whereas index DDs use `-0.1%` or lower-25% reversal).
  - `[ALGO PROXY]` `is_down_day[i] := (close[i] < close[i - 1])` (strictly negative close-to-close).  
  - *Churning/Reversal Edge Case `[ALGO PROXY]`:* Optionally flag a `pseudo_down_day` when `close[i] >= close[i-1]` AND `close[i] < open[i]` AND `close_pos[i] <= 0.25` AND `rvol[i] >= 1.5` (heavy-volume stalling reversal), emitting a quality warning rather than silently accepting it.
- **Lookback Windows:**
  - `max_down_vol(t, W) = max({volume[i] : i in [t - W, t - 1] and is_down_day[i]}, default=0.0)`
  - Standard PP / CPP / BFPP / RAPP: `W = 10` (`[CANON: TLOD10 p. 176, OWL24 p. 13]`).
  - Choppy-volume expansion: `W = 11..15` (`[CANON: TLOD10 pp. 176–177]`).
  - Five-Day PP: `W = 5` (`[CANON: OWL24 p. 32]`).
  - *Strict Comparison (`[CANON: TLOD10 p. 196, COCKPIT13 p. 21]`):* `volume[t] >= max_down_vol(t, 10)` (`[TLOD10]` uses `>=` on LDK beating by 100 shares; `[COCKPIT13]` & `[OWL24]` write `>` / "larger than"). Use `volume[t] > max_down_vol(t, W)` as default strict canon, or `>=` with a tie flag.
  - *Zero Prior Down-Days Edge Case `[ALGO PROXY]`:* If zero down-days occurred in `[t-W, t-1]` (e.g., 10 straight up-days), the bar is almost certainly extended or V-shaped; reject unless `volume[t] >= 1.2 * vol_avg50[t]` AND tight MA anchor holds.
- **Intraday Volume Projection (Live Execution):**
  - `[CANON]` Morales advises checking early volume surges in the first `5, 15, 30` minutes for BGUs (`[COCKPIT13] p. 490`) and waiting until **near the market close** when it is clear daily volume will beat `max_down_vol(t, 10)` for PPs (`[TLOD10] p. 186`), setting real-time volume alerts at `max_down_vol(t, 10)` (`[COCKPIT13] p. 195`).
  - `[ALGO PROXY]` Intraday U-curve volume pace estimator at elapsed regular-session minutes `m in [15, 390]`:  
    `projected_vol(t, m) = cum_vol(t, m) / cumulative_intraday_vol_curve[m]` (or linear pace `cum_vol * (390 / m)` after 14:30 ET; never trigger mechanical PPs solely on <60 min linear extrapolation because morning volume is naturally front-loaded).

### 1.3 Moving Average "Fuzzy Zones" & The Two-Step MA Violation State Machine

- **Fuzzy Zone Concept (`[CANON: OWL24 p. 33, TLOD10 p. 122]`):** MAs are median anchors of support/resistance zones, not razor lines. When `sma10` and `ema20` run parallel and close together (`abs(sma10[t] - ema20[t]) / close[t] <= 0.025` `[ALGO PROXY]`), treat `[min(sma10, ema20), max(sma10, ema20)]` as a unified support zone.
- **Two-Step Long Moving Average Violation (`[CANON: TLOD10 pp. 123, 227–233; COCKPIT13 pp. 27–29, 180; SHORT15 p. 199]`):**  
  For a given moving average `MA` (`sma10`, `ema20`, `sma50`, `ema65`, `sma200`):
  ```python
  # State per (symbol, MA): NONE -> ARMED(ref_low, arm_bar) -> VIOLATED
  if state == "NONE":
      if close[t] < MA[t]:
          # 50-DMA High-Volume Immediate Exception [CANON: TLOD10 pp. 229, 232]
          if MA is sma50 and volume[t] >= 1.50 * vol_avg50[t]:  # [ALGO PROXY 1.50x for "appreciably greater"]
              emit_violation(t, immediate=True, reason="50dma_heavy_vol_slice")
          else:
              state = "ARMED"
              ref_low = low[t]
              arm_bar = t
  elif state == "ARMED":
      # Confirmed violation: subsequent bar trades below Day 1's intraday low
      if low[t] < ref_low:  # [CANON]
          # 50-DMA Horizontal Support Discretion [CANON: TLOD10 p. 233]
          # Tight-Channel Discretion [CANON: COCKPIT13 p. 422]
          emit_violation(t, immediate=False, trigger_price=ref_low)
          state = "VIOLATED"
      elif close[t] >= MA[t]:
          # Reclaimed MA cleanly without breaking Day 1's low -> reset [ALGO PROXY / FSLR p. 396]
          state = "NONE"
      else:
          # Subsequent close below MA without undercutting ref_low:
          # [CANON: COCKPIT13 Q18 p. 485] Contextual: keep ref_low if tight sideways;
          # tighter option: update ref_low = max(ref_low, low[t]) only if tightening, else keep original ref_low.
          pass
  ```
- **Short-Side Inverse MA Violation (Trailing Cover Signal) (`[CANON: TLOD10 p. 246]`):**
  - Mirror image: Bar `t` closes **above** the trailing MA (`ema20`, `sma50`, or `sma200`) -> `ARMED_SHORT(ref_high = high[t])`. Violation confirms only when a subsequent bar trades **above `ref_high`** (`high[u] > ref_high`), unless it is a heavy-volume upside **Pocket Pivot** through the MA, which forces an **immediate cover** (`[CANON: SHORT15 pp. 81–82]`).

### 1.4 Porosity Buffer Model

`[CANON: OWL24 pp. 79, 94, 105–106; COCKPIT13 pp. 26–27, 353, 385, 491; G20Q1–G22Q4 p. 5]`
For any reference selling/covering level `L` (MA, prior low, BGU intraday low, Century Mark):
- **Long Stop Price:** `stop_px = L * (1.0 - porosity_pct)`
- **Short Cover Stop Price:** `cover_px = L * (1.0 + porosity_pct)`
- **Canonical Porosity Tiers:**
  - `0.00` (**0% Zero Porosity**): (a) Defective/extended BGUs (`[COCKPIT13 pp. 353, 385]`), (b) BGU retraced back to BGU low after a multi-day advance **in a strong general market** (`[COCKPIT13 Q31 p. 491]`), (c) Morales's ultra-tight exact-line stop paired with immediate re-entry (`[OWL24 p. 105]`).
  - `0.01` (**1% Tight Default**): Morales's personal default max porosity beyond a selling guide (`[OWL24 pp. 94, 105]`), Century Mark porosity (`[G20Q4 p. 515]`), and ideal short proximity (`[G22Q2 p. 108]`).
  - `0.02` (**2% Standard BGU / Moderate**): Standard BGU porosity (`[COCKPIT13 pp. 345, 451, 491]`).
  - `0.03` (**3% Max Volatility-Adjusted**): Allowed **only** with **reduced initial position size** on high-volatility stocks (`[OWL24 pp. 105–106]`) or weak general markets (`[COCKPIT13 p. 491]`).
  - *Hard Ceiling:* Never allow stop distance from entry price to exceed `7%–8%` (`10%` max volatile exception in `[TLOD10]`/`[COCKPIT13]`) or **`3%–5%` max loss** in modern OWL (`[OWL24 p. 51]`), and never exceed **`1%` total account equity risk** on shorts (`[SHORT15 p. 83]`).

### 1.5 Meaningful Prior Swings, Base Geometry & Qualitative Primitives (`[ALGO PROXY]` + Repo Integration)

- **Meaningful Prior Swing Low / High (`swing_pivots.py` / `undercut_detectors.py` compatibility):**
  - `[CANON]` Morales requires no fixed lookback (`days, weeks, or months` `[OWL24 p. 90]`), distinguishing **Mini-U&R** (`5–15` trading days), **Standard U&R** (`15–65` trading days), and **Macro-U&R** (`> 65` trading days, up to 12+ months `[OWL24 pp. 90–94]`).
  - `[ALGO PROXY]` Use causal `swing_pivots.SwingPivots(tf="1D")` (zero lookahead) across 2–3 theta tiers (e.g., `theta_atr = 1.5` for Mini-swings, `3.0` for Standard base swings, `5.0` for Macro swings), plus raw structural anchor lows (e.g., 20-day / 63-day / 252-day lowest low preceding a bounce of `>= 1.5 * ATR14`).
- **Base Tightness / Constructive Action `[ALGO PROXY]`:**
  - `10-day tight range`: `max(high[t-9:t]) / min(low[t-9:t]) - 1.0 <= 0.12` (or `<= 2.5 * atr14 / close` average daily range contracting vs prior 20 days), with `>= 60%` of bars closing in upper half or tightly around median.
  - Constructive base duration `[CANON: TLOD10 p. 110, 362]`: `>= 6 weeks` (`30` trading days) for 1st-stage base (`4–5` down weeks on left side), `>= 5 weeks` (`25` trading days) for 2nd-stage base; `[OWL24]` relaxes rigid base labels for early setups (`5–15+` days tight action).
- **Upward Wedging `[ALGO PROXY]` (`[CANON: TLOD10 pp. 208–209, SHORT15 pp. 119–120]`):**
  - Over `k in [3, 10]` prior bars ending at `t - 1`: price slopes upward (`linreg_slope(close[t-k:t]) > 0` and `low[t-1] > low[t-k]`) WHILE volume slopes downward (`linreg_slope(volume[t-k:t]) < 0` and `mean(volume[t-3:t]) < 0.85 * vol_avg50[t]`).
  - *Context rule:* Disqualifier for **Long PPs** (`[OWL24 p. 14]`), **Primary Entry Trigger** for **Short MA/Resistance Rallies** (`[SHORT15 p. 119]`).
- **V-Shaped ("Straight-Down-and-Straight-Up") `[ALGO PROXY]` (`[CANON: OWL24 p. 14, TLOD10 pp. 207–208, 212]`):**
  - Within trailing `15` bars: peak-to-trough drop `>= 12%` (or `>= 3.5 * atr14`) in `<= 5` bars slicing below `sma10` or `sma50`, followed by recovery `>= 80%` of the drop in `<= 5` bars with `< 5` days of sideways basing along lows/MAs.
- **Overhead Supply / Windowsill / Axis-Line `[ALGO PROXY]`:**
  - **Overhead Supply Zone:** Any prior high-volume consolidation/peak price band `[P_low, P_high]` above `close[t]` within the past `252` days (especially post-climax crash congestion `[COCKPIT13 p. 141]`).
  - **Windowsill (`[CANON: G22Q3 pp. 179, 203, 257]`):** For any prior gap-down (`high[g] < low[g-1]`), `windowsill = low[g - 1]` (or `high[g]` / bottom of the falling window as Morales cites both the gap-down day's high and the bottom edge of the gap window). Acts as resistance target for long bounce exits and short entry resistance.
  - **Axis-Line (`[CANON: G20Q2 pp. 12, 27]`):** Horizontal price level tested `>= 3` times as both support and resistance within `+-1.5%` over `20–120` days.

---

## Section 2 — Cross-Cutting Tactical Systems

### 2.1 Market Direction & Regime Engine

Downstream scripts should compute **both** the classic systematic MDM (`[TLOD10 Ch. 7]`) and the modern OWL Regime Overlay (`[OWL24]`, `[G20Q1]`–`[G22Q4]`) and expose them as a `MarketRegime` state object.

#### A. Classic Dr. K Market Direction Model (`MDM`) (`[CANON: TLOD10 pp. 287–328]`)
- **Distribution Day (DD) — Counted ONLY on NASDAQ Composite (`IXIC`):**
  1. Require `volume[t] > volume[t - 1]`.
  2. Skip if calendar skew day (**OpEx** or **Russell/index reconstitution**) UNLESS `chg_pct[t] <= -0.1` with wide range (`range[t] > 1.2 * atr14[t]` `[ALGO PROXY]`).
  3. Trigger DD if ANY of:
     - `chg_pct[t] <= -0.1` (`[CANON: p. 291]`), UNLESS `chg_pct[t] > -0.1` AND (`close_pos[t] >= 0.50` OR `range[t] <= 0.5 * atr14[t]` `[ALGO PROXY]`).
     - `chg_pct[t] < +0.1` AND `close_pos[t] <= 0.25` (upper-tail stalling reversal `[CANON: p. 289–290]`).
     - Churning day: `volume[t] >= 1.25 * vol_avg50[t]` `[ALGO PROXY]` AND `abs(chg_pct[t]) < 0.25` AND `range[t] >= 1.15 * atr14[t]` `[ALGO PROXY]`, provided NOT (`chg_pct[t] > 0.1` AND `close_pos[t] >= 0.75`).
- **Follow-Through Day (FTD) — Evaluated on BOTH `IXIC` and `SPX`:**
  - **Day 1 (Rally Attempt Start):** First bar closing higher (`close[t] > close[t-1]`) after a new cycle low, OR a bar making a new intraday/closing low that reverses to close `close_pos[t] >= 0.50` on heavy volume (`>= 1.25 * vol_avg50` `[ALGO PROXY]`).
  - **Reset Rule:** Count resets ONLY if index undercuts the Rally Day 1 low (or drops `>= 6.0%` from post-Day-1 peak `[CANON: p. 300]`).
  - **Trigger Window:** `rally_day >= 4` (standard `4..7+`), OR `rally_day == 3` ONLY IF (`all 3 days up on rising volume` OR `prior 3 weeks tight`).
  - **Trigger Condition:** `volume[t] > volume[t-1]` AND `chg_pct[t] >= ftd_gain_threshold` (historically `1.0%` to `2.1%` scaled to market ATR; modern default `1.5%` or `max(1.2%, 1.0 * atr40_pct)` `[ALGO PROXY]`).
- **MDM State Transitions:**
  - `DD_count_20 = count(DD in IXIC[t-19 : t])`.
  - **Sell Signal Standby:** Triggers when `DD_count_20 >= 5`, EXCEPT **Post-Buy First-DD Protection**: cannot enter Standby on the **1st DD after a Buy signal** unless `low[t] < buy_signal_low` (`[CANON: p. 297–298]`).
  - **SELL:** Triggers intraday when `IXIC` breaks `< standby_day_low` (neutralized intraday if `IXIC > standby_day_high` or record-volume upper-half reversal).
  - **BUY:** Triggers on valid FTD on `IXIC` or `SPX` (neutralized intraday to `CASH` if `IXIC < min(buy_day_low, prior_close_if_gap_up)`; after `>= 5` days of new intraday highs, neutralization shifts to `< buy_day_close`).

#### B. Modern OWL Regime Overlay (`[CANON: OWL24 pp. 95, 101–103; SHORT15 pp. 48–68; G20Q1–G22Q4]`)
Because Morales treats FTDs as lagging in QE/algo markets, combine index structure with individual setup feedback:
- **Regime Classification (`BULL_TREND`, `RECOVERY_TURN`, `CHOPPY_ROTATION`, `BEAR_WAVE_1_2`, `BEAR_WAVE_3_4_WASH`):**
  1. **Index-Synchronized Bottom Turn (`RECOVERY_TURN`):** `IXIC` or `SPX` prints a **U&R** or **MAU&R** (e.g., at `sma200`) simultaneously with `>= 3` watched leaders printing `U&R`/`MAU&R`/`BFPP`/`BFBGU`, corroborated by contrarian sentiment extremes (AAII Bearish > Bullish extreme, NAAIM low exposure, high equity put/call) `[CANON: OWL24 pp. 101–103]`.
  2. **Bear Market Wave Counter (`[CANON: SHORT15 pp. 49–68]`):** Count weekly/monthly downside legs separated by multi-week bear rallies. Waves `1–2` = **optimal short campaigning**; Waves `3–4` = **late-cycle exhaustion risk** (cover fast, watch for washout bottoms).
  3. **Feedback Regime Diagnostic (`[CANON: G22Q2 p. 296; G22Q4 p. 21; G20Q2 p. 201]`):**
     - **Target-Rich Bull:** Breakouts/PPs follow through (`>= 60%` of recent PPs hold above entry after 5 days `[ALGO PROXY]`).
     - **Target-Scarce / Choppy:** Multiple breakouts/PPs stall ("one-day wonders"); U&Rs act only as 1–3 day bounces into overhead MAs -> **regime = `CHOPPY` or `BEAR`**.
     - **No-Man's-Land (`[CANON: G22Q1 p. 166; G22Q3 p. 34]`):** Index or stock is extended far below MAs/support AND far from overhead MAs -> **block new shorts and block knife-catch longs**.

| Regime | Long Size Multiplier | Long Hold & Profit Rule | Short Size Multiplier | Short Target & Cover Rule |
|---|---|---|---|---|
| `BULL_TREND` | `1.0x` (can pyramid/margin) | 7-Week Rule (`sma10`/`ema20`/`sma50`), no targets | `0.0x–0.25x` | Tactical 2–3 day hedges only (unless leader decoupled in 10–19% pullback) |
| `RECOVERY_TURN` | `0.5x–0.75x` starter | Start small on index U&R/MAU&R; trim at `sma50`/`sma200` if weak | `0.0x–0.25x` | Cover shorts immediately on index U&R |
| `CHOPPY_ROTATION` | `0.5x` (or Cash) | Tight `1%` porosity, `10-dma`/`20-dema` exits, 1–2 wk stagnation rotation | `0.5x` | Hit-and-run `10%–15%`, cover at first U&R |
| `BEAR_WAVE_1_2` | `0.25x` ("hit & run" U&R/BFBGU only) | Take profits quickly at overhead `20-dema`/`50-dma`/windowsill; flip short on fail | `1.0x` | `15%–30%` targets, trail `ema20`, campaign U&Rs |
| `BEAR_WAVE_3_4_WASH` | `0.25x–0.5x` on Bingo/U&R | Watch for climax washouts & index U&R | `0.25x–0.5x` | Quick `10%–15%` ("Piggy Sense"), never hold into 3rd-leg support gaps |

---

### 2.2 Position Sizing, Liquidity, Concentration & Pyramiding

1. **Universe & Liquidity Gates:**
   - **Universe & Watchlist Sourcing (`[OWL_FEED 2026-02-21 The Art of Sifting]`):** In live OWL trading, Morales does **NOT** run blind setup scans or require O'Neil `EPS Rank`, `SMR`, or `RS Rank` thresholds (Ugly Duckling setups occur by definition in weak/declining RS stocks). Instead, curate **thematic/group watchlists** (AI, quantum, space, metals, semis, etc.) and scan those focused lists.
   - **Long Minimum Liquidity:** `vol_avg50 >= 350,000–500,000` shares/day (`[CANON: TLOD10 p. 111]`), `dollar_vol_avg50 >= $5,000,000/day` for BGUs (`[CANON: TLOD10 p. 217]`), share price `>= $10` (avoid penny stocks `[CANON: COCKPIT13 p. 503]`). Strongly prefer Livermore's **"Big Stocks"** (`dollar_vol` top tier / most active leaders).
   - **Short Minimum Liquidity (`[CANON: SHORT15 pp. 80–81]`):** `vol_avg50 >= 1,000,000–2,000,000` shares/day (`2M–5M+` preferred). If `< 1,000,000`, cap position at `min(0.005 * vol_avg50 * close, 0.05 * account_equity)`.
   - **Max Ownership Cap (`[CANON: TLOD10 p. 57]`):** Never exceed `<= 5%` of `vol_avg50` (`<= 0.5%–1%` on shorts).
2. **Position Sizing & Max Equity Risk:**
   - **Standard Bull Book (`[CANON: TLOD10 pp. 28, 46, 57; OWL_FEED 2023-11-24]`):** Concentrated `15%–25%` initial equity positions (4–12 positions; beginners smaller `5%–10%` on shorts `[TLOD10 p. 286, OWL_FEED 2023-09-07]`), pyramiding into top 1–2 winners up to `200%` gross exposure (or up to `400%` experienced intraday short exposure `[OWL_FEED 2023-09-07]`) *only* when Window of Opportunity is wide open.
   - **3x Leveraged Inverse ETF Rule (`[CANON: OWL_FEED 2024-11-25 Playing the Edge]`):** **Do NOT pyramid 3x leveraged index ETFs** (`SQQQ`, `SOXS`, `TZA`, `SPXU`)—enter full desired size on the first optimal `620` signal and keep stops tight (for `2x` commodity ETFs like `AGQ`, chart `1x` `SLV`, halve nominal weight, and pyramid `0.75x` per `+10%` `[COCKPIT13 pp. 135–137]`).
   - **Overnight Campaigning (`[CANON: OWL_FEED 2025-08-03, 2025-12-08]`):** In high-ATR / volatile regimes, reduce overnight long or short exposure down to a small **"sleeping point"** size before the close and rebuild the next morning to avoid gap risk.
   - **Short Risk Cap Formula (`[CANON: SHORT15 p. 83]`):**  
     `max_position_dollars = (0.01 * account_equity) / stop_distance_pct`  
     *(Ensures max loss per short trade `<= 1.0%` of account equity; e.g., `4%` stop allows `25%` position, `10%` stop allows `10%` position.)*
   - **Long Risk Scaling (`[CANON: OWL24 pp. 105–106; COCKPIT13 pp. 59–60]`):**  
     If using `2%–3%` porosity instead of `0%–1%`, scale initial size down (`0.5x–0.75x`). For volatile themes (`5%–10%` daily swings), start with smaller size (`[OWL_FEED 2024-11-11, 2026-12-11]`). If `stop_distance_pct > 7%–8%`, either **skip** or cut position size proportionally.
3. **Pyramiding & Force-Feeding Rules:**
   - **Never average down; only average up** (`[CANON: TLOD10 pp. 24–25, OWL24 p. 9]`).
   - Add only on valid subsequent triggers (`CPP`, `5-day PP`, `VDU` at `sma10`/`ema20`, `BGU`) that do **not** raise average cost into danger of breaching the `7%–8%` portfolio rule (`[CANON: TLOD10 p. 239]`), typically tapering add size (`1.0x -> 0.5x -> 0.25x` `[ALGO PROXY]`).
   - **Force-Feeding Capital (`[CANON: TLOD10 p. 55, COCKPIT13 p. 476]`):** When fully invested and a stronger leader flashes a fresh PP/BGU, trim or sell the weakest/lowest-RS lagging position (`1–2 weeks` stagnant `[COCKPIT13 p. 482]`).
   - **50,000-Share Institutional Liquidity Red Flag (`[CANON: TLOD10 pp. 366, 368]`):** If executing large size (`>= 50k` shares) gets *filled easily* while price drops/stalls instead of pushing upward, dump immediately.

---

### 2.3 Earnings Roulette Algorithm (`[CANON: G20Q3 p. 160, 230; G20Q4 p. 93, 129; G22Q1 p. 114, 172; COCKPIT13 Q21 p. 486]`)

```python
def evaluate_earnings_gate(symbol, position, days_to_earnings, peer_days_to_earnings, unrealized_gain_pct, market_regime):
    # Check both company earnings AND key supplier/peer sympathy earnings [G20Q3 p. 160, G22Q4 p. 172]
    dte = min(days_to_earnings, peer_days_to_earnings)
    if dte <= 0:
        return "POST_EARNINGS_HV_WATCH"  # Eligible for BGU / BFBGU / SGU / SGD / 620-chart

    # Rule 1: Pre-earnings entry filter (within ~1-2 weeks -> 5-10 trading days) [G22Q1 p. 114, G22Q3 p. 126]
    if dte <= 10:
        # Rare PP-on-earnings-day exception [TLOD10 p. 186] allowed ONLY with tiny size
        mode = "HIT_AND_RUN_ONLY"  # Must close before report unless cushion built
    else:
        mode = "NORMAL"

    # Rule 2: Holding existing position across earnings release (dte <= 1)
    if position.is_open and dte <= 1:
        # Must have meaningful profit cushion OR tiny size where 20-30% gap <= acceptable hit [COCKPIT13 p. 486]
        # [ALGO PROXY]: cushion >= 10% in Bull, >= 15% in Choppy/Bear; never hold un-cushioned trade into earnings
        min_cushion = 0.10 if market_regime == "BULL_TREND" else 0.15
        if unrealized_gain_pct < min_cushion and position.equity_pct > 0.10:
            return "EXIT_BEFORE_EARNINGS"  # Close or trim to <= 5-10% equity before bell
    return mode
```

---

### 2.4 The Seven-Week Rule & Moving Average Trailing Engine (`[CANON: TLOD10 pp. 214, 220–239; COCKPIT13 pp. 30–31, 478; G20Q2 pp. 362–365]`)

This state machine governs **when** a long winner shifts between the tight `sma10` (or modern OWL `ema20`) trailing stop and the wider `sma50` trailing stop.

1. **Clock Start & Reset Triggers (`[CANON: COCKPIT13 Q8–Q9 p. 478; TLOD10 p. 238]`):**
   - **Starts / Resets to Day `0`:** On an initial **Base Breakout**, **Base/Bottom Pocket Pivot**, or any **Buyable Gap-Up (`BGU`)** (if already obeying `sma10` inside a prior drift leading into a BGU/follow-on PP, start from the bar where `sma10` adherence began).
   - **Does NOT Reset:** On **Continuation Pocket Pivots (`CPP`)** or minor add-ons.
   - **Post-Exit / Trend-Reset Rule (`[CANON: TLOD10 p. 238]`):** Once a 7-week `sma10` sell triggers, the 7-week clock resets ONLY after the stock either **(a) bases sideways `>= 3 weeks` (`15` trading days)** OR **(b) touches `sma50` at least once**.
2. **Three Mandatory `sma50` Overrides (Skip `sma10` Immediately) (`[CANON: TLOD10 p. 221]`):**
   - `Override 1`: Stock habitually violated `sma10` in intervals `< 7 weeks` (`< 35` trading days) in its prior trend history.
   - `Override 2`: Sector is **Semiconductors**, **Retailers**, or **Commodities** (including oils & precious metals).
   - `Override 3`: Market capitalization **> `$5 Billion`** (large-cap institutional leaders—note `[G20Q2 p. 364]` shows Morales still applies `sma10`/`ema20` discretion in parabolic 2020 tech runs).
3. **Evaluation Logic (`35` trading days = `7 weeks`):**
   - Track `days_held_without_10dma_violation` from `clock_start_bar`.
   - **Branch A (`days_without_10dma_violation >= 35` and NO Mandatory Override):**
     - **Active Guide = `sma10` violation** (2-step close-below + undercut Day-1 low).
     - On first `sma10` violation: **Sell `50%` to `100%`** (authors lean toward `100%` to wait in cash for next PP `[TLOD10 p. 222]`; if `50%` kept, trail remainder with `sma50` violation).
   - **Branch B (`sma10` violated at `< 35` trading days OR Mandatory Override active):**
     - **Ignore `sma10` as a sell signal; Active Guide = `sma50` violation** (or `ema20` in modern 2020–2024 OWL intermediate swings `[G20Q2 p. 364]`, or `ema65` if `sma50` dips on extreme VDU `[OWL24 p. 35]`).
   - **Modern OWL `20-dema` & 2025 Diminished Utility Update (`[CANON: G20Q2 p. 364; OWL_FEED 2025-10-04 Pause Button]`):** If a stock obeys *both* `sma10` and `ema20` for `7+` weeks, prefer `sma10` (or a nearby Century Mark) if `ema20` sits far below current price; otherwise `ema20` acts as the intermediate swing guide between `sma10` and `sma50`. **Crucial 2025 Evolution:** Morales explicitly notes he finds the Seven-Week Rule **less useful** in the 2020s because `1–3` day MA shakeouts commonly resolve as `MAU&R` long entries rather than trend-ending violations.
   - **O'Neil 8-Week Hold Rule Contrast (`[CANON: TLOD10 pp. 88, 110; COCKPIT13 Q39 p. 496]`):** Only applies to **proper base breakouts** (`>= 5–6` week base) rising `>= +20%` in `<= 3 weeks` (hold `8` weeks unless original buy point fails). **Do NOT apply** the O'Neil 20–25% profit-take or 8-week rule to standalone Pocket Pivots—use the Seven-Week Rule (or `MAU&R`/OWL trailing) instead (`[COCKPIT13 p. 496]`).

---

### 2.5 The 5-Minute 620-Chart Intraday Execution Engine (`[CANON: G20Q1]–[G22Q4]`)

> **Important Scope Distinction:** `[COCKPIT13]` (2013) advised position traders to ignore 5-min charts. By 2020–2022 (`[G20Q1]`–`[G22Q4]`), Morales adopted the **5-minute 620-chart** (`ema6_5m`, `ema20_5m`, `macd_5m`, including `4:00 a.m. PST` pre-open) as his primary *intraday execution tool*—while `[OWL24]` (long-side handbook) restricts 5-min usage mostly to locating BFBGU intraday lows. Always treat 620-chart as an **execution/timing lens anchored to daily chart levels**, never as a standalone system in mid-air (`[G20Q4 p. 164, 373]`).

1. **Mandatory Daily-Chart Anchor Gate (`[CANON: G22Q4 p. 111]`):** Only arm 620-chart triggers when `daily_price` is at or testing a valid daily reference: `sma10`, `ema20`, `sma50`, `ema65`, `sma200`, prior `U&R` low, `DTSS` left-side peak, `BGU`/`SGD`/`SGU` opening range, or Century Mark.
2. **Primary Entry Trigger — MACD Cross (`[CANON: G20Q1 p. 123]`):**
   - **Bullish:** `macd_line_5m` crosses **above** `macd_signal_5m` at daily support/reclaim -> enter immediately (do **not** wait for lagging `ema6_5m / ema20_5m` cross).
   - **Bearish:** `macd_line_5m` crosses **below** `macd_signal_5m` at daily resistance/failure -> short/exit immediately.
   - **Price-Action & Double-Top Reversal Filter (`[CANON: G22Q2 p. 122, 165; OWL_FEED 2023-08-06]`):** If 5-min bars print an obvious intraday double-top with long upper wicks at daily resistance (or clear reversal off opening low/high), enter on price without waiting for MACD—waiting for a tiny `~0.2%` reversal off exact double-top contact avoids blind top-ticking (`[OWL_FEED 2023-08-06]`).
3. **Full 620 / Double-Cross Confirmation:** `macd_5m` cross followed by `ema6_5m` crossing `ema20_5m` (`~30–60` min later `[OWL_FEED 2023-05-25]`) confirms trend momentum (`[G20Q1 p. 117, 123]`).
4. **Staying-Power Trailing Filter (`[CANON: G20Q2 p. 18, 32; G22Q2 p. 270; G22Q3 p. 106; OWL_FEED 2024-11-18, 2026-09-23]`):**
   - While in profit cushion: **ignore** opposite `macd_5m` crosses as long as `ema6_5m` stays on the right side of `ema20_5m` (`ema6_5m > ema20_5m` for longs; `ema6_5m < ema20_5m` for shorts).
   - **6-EMA Parabolic Ride vs. 20-EMA Re-Entry (`[OWL_FEED 2024-11-18, 2026-07-24, 2026-09-23]`):** When riding a steep thrust up the `ema6_5m`, bag partial/full profits on `~8%–12%` surge when orange MACD bends, or trail with `ema6_5m` break. If price briefly slices `ema20_5m` *without* `ema6_5m` crossing below `ema20_5m`, and MACD stretches & crosses bullishly again -> **re-enter**.
   - Tight alternative: trail intraday shorts with `ema20_5m`, or cover when `macd_5m` crosses up AND price closes above `ema6_5m` (`[G20Q4 p. 485]`).
5. **MACD "Stretch" & "Stretch-and-Cross" Rule (`[CANON: G22Q1 p. 162, 279; G22Q2 p. 27, 146]`):**
   - `[ALGO PROXY]` Define `macd_spread = abs(macd_line_5m - macd_signal_5m)` exceeding its `90th` trailing percentile over `78` five-min bars (`1` trading day) and flattening (`abs(delta(macd_line_5m))` shrinking).
   - **Profit-Take Use:** After a sharp vertical move, take `50%–100%` profit on MACD stretch/flattening *before* the lagging cross.
   - **Counter-Trend Entry Use:** If `macd_5m` stretches downward right as price taps daily `ema20`/`sma50` support -> early long entry; if `macd_5m` stretches upward right as price hits daily `sma50`/`DTSS` resistance -> early short entry.
6. **Pre-Open & After-Hours Execution (`[CANON: G22Q3 p. 105; OWL_FEED 2024-11-11]`):** Gil explicitly endorses pre-open (`4:00 a.m. PST`+) and after-hours execution on liquid names; start small (`0.25x–0.5x`) in thin pre-open tape.
7. **Quadruple-Witching OpEx Rule (`[CANON: OWL_FEED 2024-09-20 Tactics]`):** Never chase intraday run-ups on OpEx days; buy opportunistic intraday rundowns into daily MA support (`sma50`) or prior intraday lows + `620` MACD turn.

---

### 2.6 360-Degree Flexibility (Flip-Point Protocol) (`[CANON: G22Q1 p. 246; G22Q2 p. 313; G22Q3 p. 446]`)

A **Flip-Point `F`** is a shared inflection price (`sma10`, `ema20`, `sma50`, `sma200`, `Century Mark`, `BGU/BFBGU low`, `left-side peak`, or `prior U&R low`) on a finite watchlist of Big Stocks.

```python
# Conceptual 360-degree flip state machine at Flip-Point F
# Triggered only in CHOPPY / BEAR / rotational regimes (or at major topping inflections in BULL)
if position.side == "LONG" and price < F * (1.0 - porosity_pct):
    close_long(reason="flip_point_breach")
    if bear_or_choppy_context and not_extended_into_support(price):
        open_short(stop_ref=F, porosity=0.01, reason="360_flip_short_below_F")

elif position.side == "SHORT" and (price > F * (1.0 + porosity_pct) or is_pocket_pivot(t)):
    cover_short(reason="flip_point_reclaim_or_PP")
    if bull_or_bounce_context and not_into_immediate_overhead_ma(price):
        open_long(stop_ref=F, porosity=0.01, reason="360_flip_long_above_F")
```
*(In strong `BULL_TREND`, do NOT auto-flip long stop-outs into shorts unless a full topping setup—`DTSS`, `LSFB`, `POD`, or `SGU`—is present `[COCKPIT13 Q17 p. 484]`.)*

---

## Section 3 — Long Setups (Full Algorithmic Specifications)

Every long setup below uses a uniform 10-part contract. Unless stated otherwise, `MAs` are `sma10`, `ema20`, `sma50`, `ema65`, `sma200`, and `vol_avg50 = SMA(volume, 50)`.

---

### L1. Standard Pocket Pivot (`PP`)

1. **ID & Citations:** `L1_STANDARD_PP` | `[OWL24 pp. 13–20]`, `[TLOD10 pp. 171–214]`, `[COCKPIT13 pp. 19–23, 197–325, 471–490]`.
2. **Thesis & Regime Fit:** Detects stealth institutional accumulation inside constructive bases/right sides *before* obvious new-high breakouts (`[TLOD10 p. 171]`). Effective in `BULL_TREND`, `RECOVERY_TURN`, and selective `CHOPPY_ROTATION`; avoid in `BEAR_WAVE_1_2` unless explicitly switching to `L4_BFPP`.
3. **Preconditions & Context:**
   - **Fundamentals & Liquidity:** Big-stock leader or strong earnings/sales/ROE growth (`[OWL24 p. 13]`); `vol_avg50 >= 350k–500k` shares/day (`[TLOD10 p. 111]`; thinner `< $30M/day` stocks require tight `<5%` ADV caps), `close >= $10`.
   - **Constructive Base Context:** Within or emerging from a constructive base (`>= 5–6` weeks on weekly chart for early-stage leaders `[TLOD10 p. 110]`, or `>= 3` weeks tight for IPOs `[COCKPIT13 p. 229]`), showing tight weekly/daily closes and prior volume dry-up (`[OWL24 p. 13]`). Always inspect `>= 12` months of daily data (`[COCKPIT13 p. 320]`).
   - **Above Major MAs:** `close[t] >= sma50[t]` (and `>= sma200[t]` if `sma200` is defined `[OWL24 p. 14]`). *Exception:* permitted below `sma50` if sitting directly on/reversing off `sma200` support inside a constructive base (`[OWL24 p. 14]`, `[COCKPIT13 Ex. 22 p. 265]`).
4. **Exact Detection Algorithm:**
   ```python
   def detect_L1_standard_pp(df, t):
       # Lookback: 10 trading days (expand to 11..15 if prior volume is choppy) [TLOD10 p. 176]
       W = 15 if is_choppy_volume(df, t, window=15) else 10
       max_dn_vol = max_down_vol(df, t, W)  # max volume[i] where close[i] < close[i-1] in [t-W, t-1]

       # 1. Volume & Price Sign [CANON: OWL24 p. 13, COCKPIT13 p. 473]
       vol_ok = df.volume[t] > max_dn_vol and df.volume[t] > 0  # use >= if tie flag enabled
       price_up = df.close[t] > df.close[t - 1]
       # Close in upper half (ideal >= 0.50; excused at mid-bar if daily range is tight) [COCKPIT13 p. 473]
       close_ok = df.close_pos[t] >= 0.50 or (df.close_pos[t] >= 0.40 and is_tight_range(df, t))

       # 2. MA Proximity / Extension Gate ("starts at or just below 10-dma" or comes up through 10-dma/50-dma)
       # Mind's-eye gap extension: effective low includes prev_close if gapping up [COCKPIT13 p. 285, 477]
       eff_low = min(df.low[t], df.close[t - 1]) if df.open[t] > df.close[t - 1] else df.low[t]
       near_sma10 = eff_low <= df.sma10[t] * 1.015 and df.close[t] >= df.sma10[t] * 0.99  # [ALGO PROXY 1.5%/-1%]
       near_ema20_or_sma50 = (eff_low <= df.ema20[t] * 1.015 and df.close[t] >= df.ema20[t]) or \
                             (eff_low <= df.sma50[t] * 1.015 and df.close[t] >= df.sma50[t])
       at_base_breakout = df.close[t] >= rolling_base_high(df, t - 1) * 0.99  # [COCKPIT13 p. 258]

       ma_position_ok = (df.close[t] >= df.sma50[t] or at_sma200_support(df, t)) and \
                        (near_sma10 or near_ema20_or_sma50 or at_base_breakout)

       return vol_ok and price_up and close_ok and ma_position_ok
   ```
5. **Nuances & Quality Scoring:**
   - **Breakout Override (`[CANON: TLOD10 p. 178, COCKPIT13 p. 200]`):** If coinciding with a base breakout, PP passes even when `rvol < 1.50`. If both PP and `rvol >= 1.50` pass, score = **A+**.
   - **Upside Reversal PP (`[CANON: COCKPIT13 p. 220, 232]`):** Undercuts `sma10`/`sma50` or prior low intraday and closes in upper third on PP volume -> highest quality (excuses minor extension).
   - **Tight Close Just Under `sma10` (`[CANON: COCKPIT13 Ex. 16 p. 246]`):** Excused if preceded by `>= 2` very tight low-volume days at `sma10`.
   - **Percolation + VDU Combo (`[CANON: OWL24 p. 16]`):** A PP followed by a 1–3 day `L7_VDU` pullback to `sma10`/`ema20` is a prime lower-risk add/entry.
   - **Precursor Clue (`[CANON: COCKPIT13 p. 205, 246]`):** High-volume PP off `sma10`/`sma50` often precedes a `BGU` or base breakout within `1–5` days.
6. **Hard Disqualifiers / Do-Not-Buy Rules (`[CANON: OWL24 p. 14, TLOD10 pp. 206–214, COCKPIT13 Ch. 5]`):**
   - **Extended above `sma10`:** `eff_low > sma10[t] * 1.015` (unless exact base breakout or tight sideways base `[TLOD10 p. 204]`).
   - **Multi-month downtrend (`>= 5 months`):** Overall pattern trending downward -> block (`[OWL24 p. 14]`).
   - **Below `sma50` or `sma200`** (outside `L4_BFPP` / `L10_RAPP` / `sma200` support exceptions), or within `2 months` of a violent crash without closing `> sma50` (`[COCKPIT13 Ex. 25 p. 273]`), or **lower 1/3 of cup base** (`[TLOD10 p. 214]`).
   - **V-shaped break-and-recover:** Sharp plunge below `sma10`/`sma50` snapping straight back up without consolidation (`[OWL24 p. 14]`).
   - **Upward wedging:** Prior `3–10` bars drifting upward on declining volume (`[OWL24 p. 14]`).
   - **Wide-and-loose base** (`[TLOD10 p. 175]`), **closing near daily low** (`close_pos < 0.40` `[COCKPIT13 Ex. 19]`), or **random giant down-volume bar** blocking the 10-day check (`[COCKPIT13 Q26 p. 489]`—skip).
   - **Second PP extended above Prior PP/BGU:** Only the lower intraday portion overlapping the prior PP/BGU range is buyable (`[COCKPIT13 Ex. 2–40]`).
   - **Day 1–3 of IPO** (`[COCKPIT13 p. 229]`; Day-4 tight IPO flag rare exception `[COCKPIT13 p. 394]`).
   - **Extended > 80% above `sma200`** carries elevated risk (`[COCKPIT13 Q46 p. 499]`).
7. **Entry Execution Rules:**
   - **Timing:** Enter near the **market close** once `volume[t]` is clearly exceeding `max_down_vol` (`[TLOD10 p. 186]`), OR intraday when live `volume >= max_down_vol` alerts fire and price is in upper half (`[COCKPIT13 p. 195]`).
   - **Chase Cap:** Do not chase `> 3%` (`[COCKPIT13 Q20 p. 486]`, max `5%` for ultra-high-RS leaders) above the PP pivot/close (or `> 5%` past base pivot).
   - **Weak-Close / Straight-Up Sizing:** Half/starter size (`0.5x`) if closing mid-bar (`close_pos in [0.40, 0.55]`) or straight-up-from-bottom (`[COCKPIT13 Ex. 8, 12]`).
8. **Initial Stop & Invalidation:**
   - **Anchor:** Nearby supporting MA (`sma10`, `ema20`, or `sma50`)—or PP-day low if tighter—using **1% default porosity** (`[OWL24 p. 105]`) or **2–3% porosity with smaller size** (`[OWL24 p. 106]`).
   - **Hard Loss Ceiling:** `<= 7%–8%` (`<= 3%–5%` in modern OWL `[OWL24 p. 51]`). Note: simply undercutting the PP day's intraday low while holding `sma50` is **not** an automatic short signal (`[COCKPIT13 Q17 p. 484]`).
9. **Trade Management / Pyramiding / Exit Rules:**
   - Initiates/resets the **Seven-Week Rule** clock if emerging from a base/breakout (`[COCKPIT13 p. 478]`).
   - Apply **2-Step MA Violation Rule** (`sma10` if held `>= 7 weeks` with no overrides, else `sma50`—or `ema20` in modern OWL intermediate swings).
   - **Time Stop:** If stagnant `1–2 weeks` in a `BULL_TREND`, rotate into stronger PP leaders (`[COCKPIT13 Q16 p. 482]`).
   - **Climax / Warning Exits:** Sell `>= 50%` immediately on heavy-volume peak reversal, mini gap-down, or `>15%` gap-down open (`[COCKPIT13 Q33, Q37]`).
10. **Execution Suggestion Payload:** `action = BUY_NEAR_CLOSE | BUY_LIMIT_IN_RANGE`, `anchor_level = sma10 | ema20 | sma50`, `max_chase_px = close[t] * 1.03`, `stop_px = anchor * (1 - porosity)`, `seven_week_clock = RESET_IF_BASE_PP`.

---

### L2. Continuation Pocket Pivot (`CPP`)

1. **ID & Citations:** `L2_CONTINUATION_PP` | `[OWL24 pp. 20–24]`, `[TLOD10 pp. 201–206]`, `[COCKPIT13 pp. 22–23, 478, 487]`.
2. **Thesis & Regime Fit:** Low-risk pyramiding/add-on (or late entry) along the `sma10` once a stock is already up and out of a base (`[OWL24 p. 20]`). Replaces O'Neil's arbitrary "+2% up" pyramiding rule (`[COCKPIT13 p. 18]`). Best in `BULL_TREND`.
3. **Preconditions & Context:**
   - Stock has broken out of a valid base (`>= 5–6` weeks) or fired a `BGU`/`L1_PP` within the past `5–60` trading days and is extended above the original base pivot.
   - Pullback/pause (`2–15` days) meets a rising `sma10` (or `ema20`) on quiet/contracting volume (`[OWL24 pp. 20–24]`).
4. **Exact Detection Algorithm:**
   ```python
   def detect_L2_continuation_pp(df, t):
       in_uptrend = df.close[t - 1] > df.sma50[t - 1] and df.sma10[t] > df.sma50[t] and is_post_breakout_uptrend(df, t)
       if not in_uptrend:
           return False
       # Same 10-day down-volume rule; bar must come up off or through sma10 (or ema20/sma50 bounce back through sma10)
       eff_low = min(df.low[t], df.close[t - 1]) if df.open[t] > df.close[t - 1] else df.low[t]
       anchored_to_10dma = (eff_low <= df.sma10[t] * 1.015) and (df.close[t] >= df.sma10[t])
       # Tight sideways drift exception above 10-dma [TLOD10 p. 204, OWL24 p. 22]
       tight_drift_exception = (eff_low <= df.sma10[t] * 1.03) and is_tight_sideways(df, t - 1, days=4)
       return (df.volume[t] > max_down_vol(df, t, 10)) and (df.close[t] > df.close[t - 1]) and \
              (df.close_pos[t] >= 0.50) and (anchored_to_10dma or tight_drift_exception)
   ```
5. **Nuances & Quality Scoring:**
   - **Post-BGU Light-Volume Drift (`[OWL24 p. 22]`):** Light-volume upward/sideways drifting that holds `sma10` before firing a strong-volume CPP (e.g., `TWLO 2018`) is valid.
   - **Re-Breakout CPP (`[OWL24 p. 23]`):** Resuming uptrend off `sma10` after a failed initial breakout (`ROKU 2020`).
6. **Hard Disqualifiers:** `eff_low` noticeably above `sma10` without tight consolidation (`[TLOD10 p. 210]`); prior V-shape break without basing; upward wedging on weak volume (`[OWL24 p. 14]`); overlapping only above prior PP/BGU range; `> 80%` above `sma200` elevates risk (`[COCKPIT13 p. 499]`).
7. **Entry Execution Rules:** Buy near close (or on intraday volume alert) as close to `sma10` as possible; chase limit `< 3%`.
8. **Initial Stop & Invalidation:**
   - **If initial entry (not an add):** Use **`sma10` violation** (`1%–2%` porosity), subject to `7%–8%` (`3%–5%` OWL) max loss (`[COCKPIT13 Q22 p. 487]`).
   - **If pyramiding add:** Enforce explicit stop on the added tranche (`sma10` or add-day low) so an add failure cannot turn a winning position red (`[COCKPIT13 Q10 p. 478]`).
9. **Trade Management / Exit Rules:** **Does NOT reset** the Seven-Week Rule clock (`[COCKPIT13 Q8 p. 478]`). Hold without arbitrary price targets (*"until the trend bends at the end"*, `[OWL24 p. 21]`), trailing per active 7-Week Rule guide (`sma10`/`ema20` or `sma50`).
10. **Execution Suggestion Payload:** `action = ADD_OR_BUY_CPP`, `anchor_level = sma10`, `seven_week_clock = NO_RESET`, `stop_px = sma10 * (1 - porosity)`.

---

### L3. Five-Day Pocket Pivot (`5-Day PP`)

1. **ID & Citations:** `L3_FIVE_DAY_PP` | `[OWL24 pp. 32–37]`, `[G20Q1 p. 334]`, `[G22Q1 p. 465]`.
2. **Thesis & Regime Fit:** Early **"percolation" detector** (`[OWL24 p. 32]`). In post-QE/ETF chop, waiting for a 10-day PP often causes missed setups or chasing single-day spikes. Clustered 5-day PPs flag institutional accumulation inside tight bases or during weak markets (`[OWL24 pp. 32–37]`).
3. **Preconditions & Context:** Constructive consolidation or pullback around `sma10`, `ema20`, `sma50`, or `ema65`.
4. **Exact Detection Algorithm:**
   ```python
   def detect_L3_five_day_pp(df, t):
       # Identical to L1/L2 rules except W = 5 trading days [CANON: OWL24 p. 32]
       max_dn_5 = max_down_vol(df, t, 5)
       vol_ok = df.volume[t] > max_dn_5
       price_ok = df.close[t] > df.close[t - 1] and df.close_pos[t] >= 0.45
       # Check cluster count (e.g. >= 2 five-day PPs within trailing 8 trading days) [OWL24 p. 32, G20Q1 p. 334]
       cluster_cnt = count_five_day_pps(df, t - 7, t)
       return vol_ok and price_ok and not is_V_or_wedging(df, t), {"cluster_count_8d": cluster_cnt}
   ```
5. **Nuances & Quality Scoring:**
   - **Percolation Alert vs. Mechanical Entry (`[CANON: OWL24 pp. 33, 36–37]`):** Single 5-day PPs are **often NOT immediately buyable**—they trigger a watchlist alert to stalk a low-volume `L7_VDU` pullback into `sma10`, `ema20`, `sma50`, or **`ema65`** (`[OWL24 p. 35]`).
   - **Cluster Substitution (`[CANON: G20Q1 p. 334, G22Q1 p. 465]`):** A cluster of **`>= 2` to `5` five-day PPs within ~8 days** acts *in lieu of* a single 10-day PP (`[OWL24 p. 32]`).
   - **Combo Entry:** `L7_VDU` -> `2nd+ 5-day PP` clearing `sma10` or `sma50` (`[OWL24 pp. 34–36]`).
6. **Hard Disqualifiers:** Same 10-rule disqualifiers as `L1_STANDARD_PP` (extended above `sma10`, wedging, V-shaped, 5-month downtrend `[OWL24 p. 32]`). Never buy mechanically on a weak-tape 1-day spike (`[OWL24 pp. 36–37]`).
7. **Entry Execution Rules:** Either **(a) Wait & Stalk**: buy the `1–4` day post-cluster `VDU` test of `sma10`/`ema20`/`sma50`/`ema65` (`[OWL24 p. 33]`), OR **(b) Cluster Trigger**: enter/add on the **2nd+ consecutive 5-day PP** as it clears `sma10`/`sma50` (`[OWL24 pp. 34–35]`).
8. **Initial Stop & Invalidation:** Supporting MA zone (`sma10`, `ema20`, `sma50`, or `ema65`) minus `1%–3%` porosity (`[OWL24 pp. 33–36]`).
9. **Trade Management / Exit Rules:** Upgrade trailing guide from `ema20`/`sma50` to `sma10` as trend accelerates; follow Seven-Week Rule once uptrend establishes.
10. **Execution Suggestion Payload:** `action = ALERT_WATCH_VDU_PULLBACK | BUY_ON_CLUSTER_PP`, `cluster_count = cluster_cnt`, `support_zone = nearest_ma_below`.

---

### L4. Bottom-Fishing Pocket Pivot (`BFPP`)

1. **ID & Citations:** `L4_BFPP` | `[OWL24 pp. 52–68]`, `[TLOD10 pp. 197–201]`, `[COCKPIT13 pp. 249–250, 288]`, `[G22Q1 p. 182]`, `[G22Q2 pp. 268, 283]`.
2. **Thesis & Regime Fit:** Contrarian **"Ugly Duckling"** entry very near absolute pattern lows (**well below `sma50` and `sma200`**) when institutional accumulation suddenly appears after a severe decline (`>= 30%` to `70%–85%` bear drop `[TLOD10 p. 197]`, `[OWL24 p. 52]`). Highly dependent on **general market turns** (`RECOVERY_TURN`, post-flash-crash washout, or Fed-pivot turn `[OWL24 pp. 53–54, 65–68]`); **strictly avoid in `BULL_TREND`** (`[COCKPIT13 Ex. 29 p. 288]`).
3. **Preconditions & Context:**
   - Prior deep decline (`>= 25%–30%+` off 52-week/cycle high `[ALGO PROXY]` / `[TLOD10 p. 197]`), with `close[t-1] < sma50[t-1]` and `< sma200[t-1]`.
   - Preceding **constructive bottoming evidence**: multi-day/week sideways rounding or tight lows with **contracting selling volume** across retests (`[OWL24 p. 57]`), prior `L8_UR`/`L7_VDU`/`L6_BFBGU`, or extreme oversold washout (`HGS Bingo`, `RSI14` oversold, index `U&R`/`MAU&R` `[OWL24 pp. 54–55, 68]`).
4. **Exact Detection Algorithm:**
   ```python
   def detect_L4_bfpp(df, t, market_regime):
       if market_regime == "BULL_TREND":
           return False  # [CANON: COCKPIT13 p. 288]
       deep_off_high = df.close[t - 1] <= df.hi52[t - 1] * 0.75  # [ALGO PROXY >= 25% off high]
       below_major_mas = df.close[t - 1] < df.sma50[t - 1]
       vol_ok = df.volume[t] > max_down_vol(df, t, 10)
       price_ok = df.close[t] > df.close[t - 1] and df.close_pos[t] >= 0.50
       # Must bounce off or reclaim sma10, ema20, or sma200 after base stabilization (not mid-freefall)
       reclaimed_short_ma = (df.low[t] <= df.sma10[t] and df.close[t] >= df.sma10[t]) or \
                            (df.low[t] <= df.ema20[t] and df.close[t] >= df.ema20[t])
       stabilized = (not is_freefall(df, t - 1)) and has_bottom_stabilization(df, t - 1)  # contracting down-vol / prior U&R or VDU
       return deep_off_high and below_major_mas and vol_ok and price_ok and reclaimed_short_ma and stabilized
   ```
5. **Nuances & Quality Scoring:**
   - **Synchronized Market Turn (`[OWL24 pp. 65–68]`):** Highest quality when coinciding with an index `U&R`/`MAU&R` or flash-crash reversal; BFPPs *"tend to work quickly"* when valid.
   - **Dual MA Upgrade (`[OWL24 p. 62]`):** If the BFPP clears `sma10` AND `ema20` on the same bar, upgrade the selling guide to the higher `ema20`.
6. **Hard Disqualifiers:** Falling knife with zero stabilization/contracting volume (`[TLOD10 p. 200]`); occurring in a `BULL_TREND` (individual laggard failing while market trends up `[COCKPIT13 p. 288]`); brand-new IPO consolidation off lows (`[COCKPIT13 Ex. 9 p. 223]`); failing inside a bear flag right under `sma50` without market turn (`[OWL24 p. 60]`—can flip short!).
7. **Entry Execution Rules:** Enter near close on BFPP confirmation (smaller/moderate size if market still weak), or on a 1–2 day post-BFPP `VDU` retest of `sma10`/`ema20`.
8. **Initial Stop & Invalidation:** Tight stop at the **reclaimed `sma10` or `ema20`** (or BFPP low) with `1%` default porosity (`2–3%` max with smaller size). If stopped out, re-enter immediately if a stronger 2nd BFPP fires (`[OWL24 pp. 62–64]`). Note: Day `+1` heavy-volume pullback is survivable *only* if `sma10` holds (`[OWL24 p. 63]`).
9. **Trade Management / Exit Rules:**
   - **Overhead `sma50` / `sma200` Resistance Partial-Take (`[CANON: OWL24 p. 52]`):** Because `sma50` and `sma200` sit overhead, **sell `50%` (partial) into high-velocity surges hitting `sma50` resistance** (e.g., `+20%` in 2 days) and re-enter on a ~50% `VDU` retracement to `ema20`—OR hold if a 2nd PP blasts cleanly through `sma50`/`sma200` (`[OWL24 p. 65]`).
   - In `BEAR_WAVE_1_2`, treat strictly as a swing trade and flip short if rejected at `sma50`/`sma200` (`[OWL24 p. 60]`).
10. **Execution Suggestion Payload:** `action = BUY_BFPP_SWING`, `stop_ref = reclaimed_ma`, `overhead_target_1 = sma50`, `overhead_target_2 = sma200`, `flip_short_if_rejected_at_overhead = (regime in BEAR)`.

---

### L5. Buyable Gap-Up (`BGU`)

1. **ID & Citations:** `L5_BGU` | `[OWL24 pp. 25–31, 79]`, `[TLOD10 pp. 216–225, 237]`, `[COCKPIT13 pp. 24–27, 326–392, 490–491]`.
2. **Thesis & Regime Fit:** Explosive institutional reassessment (earnings, major product/catalyst) creating a new Livermore "pivotal point" where buying early near the intraday low yields asymmetric reward with a tight built-in stop (`[OWL24 pp. 25–28]`). Best in `BULL_TREND` and `RECOVERY_TURN`.
3. **Preconditions & Context:**
   - Strong fundamentals, quality institutional leader (`close >= $10`, `dollar_vol_avg50 >= $5,000,000/day` `[TLOD10 p. 217]`).
   - **Not in a downtrend** (`[TLOD10 p. 216]`—if at deep lows/downtrend, classify as `L6_BFBGU`).
   - General market not on a hard sell (`[TLOD10 p. 237]`; in choppy markets, reduce size `[COCKPIT13 p. 348]`).
4. **Exact Detection Algorithm:**
   ```python
   def detect_L5_bgu(df, t):
       if df.dollar_vol_avg50[t - 1] < 5_000_000 or df.close[t - 1] < 10.0:
           return False
       gap_abs = df.open[t] - df.close[t - 1]  # [CANON: TLOD10 p. 218]
       # Note: gap must also hold visually clear (low[t] > close[t-1] or open >= close[t-1] + 0.75*atr40)
       gap_ok = gap_abs >= 0.75 * df.atr40[t - 1]  # [CANON: TLOD10 p. 218, OWL24 p. 25]
       vol_ok = df.volume[t] >= 1.50 * df.vol_avg50[t - 1]  # [CANON: STRICT > 1.50x, COCKPIT13 p. 329]

       # Exception 1: Simple Gap-Up Base Breakout (within 5% of base high) [CANON: TLOD10 p. 216]
       base_breakout_within_5pct = (df.open[t] >= rolling_base_high(df, t - 1) * 0.99) and \
                                    (df.close[t] <= rolling_base_high(df, t - 1) * 1.05) and \
                                    (df.close_pos[t] >= 0.65)
       # Hybrid exception: small gap < 0.75*atr40 if massive-volume clean base breakout [COCKPIT13 Ex. 4 p. 335]
       hybrid_ok = (gap_abs > 0) and base_breakout_within_5pct and vol_ok and (df.low[t] <= df.open[t] * 1.01)

       not_downtrend = df.close[t] >= df.sma50[t] and not in_multi_month_downtrend(df, t - 1)
       not_reversal_wreck = df.close_pos[t] >= 0.35  # avoid closing near intraday lows [OWL24 p. 31]
       return not_downtrend and not_reversal_wreck and ((gap_ok and vol_ok) or hybrid_ok)
   ```
   *(IPO `< 40–50` trading days caveat `[TLOD10 p. 218]`: use available `mean(tr)` and `mean(vol)` since IPO.)*
5. **Nuances & Quality Scoring:**
   - **Exonerating Power (`[TLOD10 p. 216]`):** A BGU breaking out of a base exonerates prior sloppy action inside that base.
   - **Pre-Open & Early Volume Check (`[COCKPIT13 pp. 194, 490]`):** Screen `20–30` min pre-open; confirm first `5, 15, 30` min volume surge (`>= 2.0x` normal first-30m pace `[ALGO PROXY]`).
   - **Mid-Day Intraday Dip Hold (`[COCKPIT13 Ex. 26 p. 379]`):** Dipping below the open intraday without filling the gap or hitting max loss is holdable if closing strong.
   - **Secondary Entries (`[OWL24 pp. 25–26, 30, COCKPIT13 p. 365]`):** `1–3` day `VDU` pullback testing `bgu_low` or `sma10`/`ema20`, or a subsequent `PP`.
6. **Hard Disqualifiers (`[CANON: OWL24 pp. 26, 31; COCKPIT13 Ch. 6]`):**
   - **Volume `< 1.50x` `vol_avg50`** (strict: `1.48x` rejected `[COCKPIT13 Ex. 1 p. 329]`).
   - **Small gap visually lost in prior volatile weeks** (`[TLOD10 p. 218]`).
   - **Second gap-up within 2 weeks** or **parabolic climax exhaustion gap** after multi-month straight-up run (`[COCKPIT13 Ex. 11, 31]`).
   - **Post-leader topping "spasm" gap-up** after prior major gap-down and heavy distribution (`[COCKPIT13 Ex. 27 p. 381]`).
   - **Gap-up reversing to close near intraday lows** (`close_pos < 0.35` `[OWL24 p. 31]`), or followed next day by immediate high-volume reversal (`[COCKPIT13 Ex. 29]`).
   - **BGU low `> 7%–8%` below entry** (`[COCKPIT13 Q30 p. 491]`—skip unless pre-authorized `9%–10%` leader exception or reduced size).
7. **Entry Execution Rules:**
   - **Three Canonical Entry Modes (`[TLOD10 pp. 219–220]`):**
     1. *Early Intraday / Open (`5–15` min after opening low sets):* Best cost basis near `bgu_low` (e.g., `RIMM 9.75` open vs `9.72` low `[OWL24 p. 27]`).
     2. *Split Entry:* `50%` at/near open, `50%` near close once `1.50x` volume & strong close confirm.
     3. *Close / Secondary VDU Pullback:* Buy near close (if `close - bgu_low <= 7%–8%`) or wait for a `1–3` day `VDU` dip toward `bgu_low`.
8. **Initial Stop & Invalidation:**
   - **Primary Selling Guide = `bgu_low` (intraday low of the BGU bar)** (`[OWL24 p. 25]`).
   - **Exact Porosity Logic (`[CANON: COCKPIT13 Q31 p. 491, Ex. 13, 29; OWL24 p. 79]`):**
     - **Defective/Extended BGU:** **`0%` porosity** (`stop_px = bgu_low`).
     - **Strong General Market + Multi-Day Post-BGU Rally Retracing Back to `bgu_low`:** **`0%` porosity** (leaders shouldn't give back a BGU in a strong market `[COCKPIT13 p. 491]`).
     - **Standard Constructive BGU:** **`1%–2%` porosity** (`3%` max with smaller size `[OWL24 p. 79]`).
     - *Discretionary `sma50` Fallback (`[COCKPIT13 p. 416, 465]`):* If `bgu_low` sits right on `sma50`, watch `sma50` support.
9. **Trade Management / Pyramiding / Exit Rules:**
   - **Always resets the Seven-Week Rule clock** (`[COCKPIT13 Q8 p. 478]`).
   - **Time-Decay Exit (`[OWL24 p. 26, COCKPIT13 Ex. 32 p. 391]`):** The longer a BGU moves sideways without momentum (`2–4` weeks dead money), the higher failure risk—sell for time-value.
   - **360-Degree Flip (`[G20Q1 p. 250, G22Q2 p. 40]`):** In `CHOPPY`/`BEAR` or late-stage structures, breaking cleanly below `bgu_low` flips to a short (`S7`/`S5`).
10. **Execution Suggestion Payload:** `action = BUY_EARLY_INTRADAY_OR_SPLIT | BUY_VDU_RETEST`, `bgu_low = low[t]`, `porosity = 0.00 | 0.01 | 0.02`, `stop_px = bgu_low * (1 - porosity)`, `seven_week_clock = RESET`.

---

### L6. Bottom-Fishing Buyable Gap-Up (`BFBGU`)

1. **ID & Citations:** `L6_BFBGU` | `[OWL24 pp. 69–86]`, `[G22Q1 pp. 114, 218, 269]`, `[G22Q3 pp. 156, 176, 372]`, `[G22Q4 pp. 147, 428]`.
2. **Thesis & Regime Fit:** Identical quantitative signature to `L5_BGU`, but occurring **at or near deep bear/correction lows** (typically below `sma50`/`sma200`) on a major fundamental/macro catalyst (`[OWL24 pp. 69–70]`). Bridges `RECOVERY_TURN` and `BEAR_WAVE` bounce trading.
3. **Preconditions & Context:**
   - Stock is `>= 25%+` off highs or below `sma50`/`sma200` after an extended correction (`[OWL24 p. 69]`).
   - Sparked by a concrete **catalyst** (earnings surprise, macro/Fed pivot, legislative subsidy, major product launch, or group/thematic shift) with **peer/group confirmation** (`[OWL24 pp. 70–71, 84–85]`).
4. **Exact Detection Algorithm:**
   ```python
   def detect_L6_bfbgu(df, t):
       # Exact same Gap >= 0.75 * ATR40 and Volume >= 1.50 * VolAvg50 as L5_BGU [CANON: OWL24 p. 69]
       if df.dollar_vol_avg50[t - 1] < 5_000_000 or df.close[t - 1] < 10.0:
           return False
       at_pattern_lows = (df.close[t - 1] < df.sma50[t - 1]) or (df.close[t - 1] <= df.hi52[t - 1] * 0.75)
       gap_ok = (df.open[t] - df.close[t - 1]) >= 0.75 * df.atr40[t - 1]
       vol_ok = df.volume[t] >= 1.50 * df.vol_avg50[t - 1]
       # Avoid stalling near lows on heavy volume ("flash-in-the-pan" SFIX pattern) [OWL24 p. 76]
       not_stalling_at_low = df.close_pos[t] >= 0.40
       return at_pattern_lows and gap_ok and vol_ok and not_stalling_at_low
   ```
5. **Nuances & Quality Scoring:**
   - **5-Minute Intraday Low Tracking (`[CANON: OWL24 p. 74]`):** Volatile earnings BFBGUs often swing sharply at the open (e.g., `PLTR` opened `9.22`, dropped `>6%` to `8.65` low before surging); inspect `5m` chart to lock the true intraday low.
   - **Dual Catalyst > Single Catalyst > Upgrade:** Company-specific + sector catalyst beats pure macro sympathy (`[OWL24 p. 71]`); pure analyst-upgrade BFBGUs have shorter half-lives (`[G20Q3 p. 475]`).
   - **Wyckoffian Retest / Secondary Pullback (`[OWL24 pp. 74, 77–78, 82]`):** `2–5` days post-BFBGU, a `L7_VDU` pullback testing `bfbgu_low` or newly cleared `ema20`/`sma50`/`sma200` offers prime entry/add.
6. **Hard Disqualifiers:** Opening gap reversing to close near lows at left-side resistance ("One-Day Wonder" / `SGU` candidate `[OWL24 pp. 72, 76]`); `volume < 1.50x vol_avg50`; gap `< 0.75 * atr40` into descending `sma200` (`[COCKPIT13 Ex. 5]`).
7. **Entry Execution Rules:** Enter as close to `bfbgu_low` (within `~1%–3%` `[G22Q4 p. 147]`) or at a cleared `sma50`/`sma200` on `5m` stabilization, or wait for the `1–4` day `VDU` retest of `bfbgu_low`.
8. **Initial Stop & Invalidation:** `bfbgu_low` (or cleared `sma50`/`sma200`) minus **`1%–3%` porosity** (`[OWL24 p. 79]`). If cleanly broken, exit immediately and stay ready for a 2nd BFBGU (`[OWL24 p. 75]`) or flip short (`[G22Q4 p. 428]`).
9. **Trade Management / Exit Rules:**
   - Expect **left-side overhead congestion chopping** along `sma10`/`ema20`/`sma50` (`[OWL24 pp. 72, 76, 86]`).
   - Once it clears `sma50`, **upgrade stop to `sma50`** to lock in at least a small profit (`[OWL24 p. 73, 86–87]`).
10. **Execution Suggestion Payload:** `action = BUY_NEAR_BFBGU_LOW | WATCH_VDU_RETEST`, `bfbgu_low = min_5m_low`, `stop_px = bfbgu_low * (1 - porosity)`, `upgrade_stop_at = sma50`.

---

### L7. VooDoo Pullback / Volume Dry-Up (`VDU`) & Slingshot

1. **ID & Citations:** `L7_VDU_PULLBACK` | `[OWL24 pp. 38–51]`, `[COCKPIT13 Q23 p. 487]`, `[G20Q2 p. 306]`, `[G22Q3 pp. 208, 215]`, `[OWL_FEED 2025-08-10, 2025-10-04]`.
2. **Thesis & Regime Fit:** Extreme volume contraction on a quiet pullback or tight pause at a key MA signals that **all sellers have vanished**, letting traders enter at minimal risk (`3%–5%` max loss) *before* a breakout or pocket pivot fires (`[OWL24 pp. 38–41]`). Works across `BULL_TREND`, `RECOVERY_TURN`, and disciplined `CHOPPY_ROTATION`.
3. **Preconditions & Context:**
   - Leading stock (ideally strong thematic driver + prior `L1`/`L3` PP percolation `[OWL24 pp. 42–46]`) pulling back quietly or pausing tightly into **`ema3`/`ema6`** (steep momentum/new IPOs `[OWL_FEED 2025-08-10, 2026-12-02]`), **`sma10`, `ema20`, `sma50`, `ema65`, or `sma200`** (`[OWL24 pp. 39–48]`).
   - **Slingshot Variant (`[G22Q3 pp. 208, 215]`):** Recent decent upside surge becomes slightly extended, then snaps tightly back to `sma10` or `ema20` on `VDU` volume.
   - **Recent IPO Variant (`[OWL24 pp. 47, 51; OWL_FEED 2026-12-02]`):** If `< 50` trading days exist, compare `volume[t]` against **all prior daily volume since the IPO** (for `< 10` days old, use `ema3`/`ema6` as the active MAs).
   - **Theoretical vs. Practical VDU Cutoff (`[CANON: OWL_FEED 2025-10-04 Pause Button]`):** `-35%` below 50-day avg volume (`rvol <= 0.65`) is explicitly confirmed as the **"theoretical `-35%` threshold"** (`-35.1%`, `-35.2%` valid), while Morales prefers deeper **`-40%` to `-74%`** prints (`-26.1%` and `-2.4%` rejected). Extreme `-66%` VDU allows `5-Day PPs` to act like `10-Day PPs` (`[OWL_FEED 2025-08-10]`).
   - **Trader's Market Swing Variant (`[OWL_FEED 2025-02-28]`):** In non-trending trader's markets, enter `ema20` VDU support in size and peel/sell into overhead `sma10` resistance as `620` MACD converges.
   - **Wedging VDU Caution (`[OWL_FEED 2024-02-29]`):** Light-volume wedging higher along `sma10` is fragile—keep tight `sma10` stop or wait for pullback to `ema20`.
4. **Exact Detection Algorithm:**
   ```python
   def detect_L7_vdu(df, t):
       # Empirical threshold from 44 Gilmo observations: volume <= 0.65 * vol_avg50 (-35% or lower) [G20Q2 p. 306, G22Q2 p. 256]
       # (-32.8% and -31.8% were explicitly rejected in Gilmo reports!)
       if len(df) >= 50:
           vdu_vol_ok = df.volume[t] <= 0.65 * df.vol_avg50[t - 1]  # [CANON empirical cutoff]
           extreme_vdu = df.volume[t] <= 0.45 * df.vol_avg50[t - 1] # [OWL24 pp. 40, 49: -58% to -64.84%]
       else:
           # IPO edge case [CANON: OWL24 pp. 47, 51]
           vdu_vol_ok = df.volume[t] <= df.volume[:t].quantile(0.10)  # [ALGO PROXY]

       # Support proximity: bar touches or sits within <= 1.5% of key MA ("fuzzy zone") [G20Q3 p. 284]
       ma_candidates = [df.sma10[t], df.ema20[t], df.sma50[t], df.ema65[t], df.sma200[t]]
       touching_ma = [ma for ma in ma_candidates if pd.notna(ma) and df.low[t] <= ma * 1.015 and df.close[t] >= ma * 0.985]

       # Quiet price contraction (not wide distribution bar) [ALGO PROXY]
       tight_bar = df.range[t] <= 1.15 * df.atr14[t - 1]
       # Must NOT be an upward-wedging rally into overhead MA resistance in a downtrend (that's S4 Short VDU!)
       uptrend_or_base = df.close[t] >= df.sma50[t] * 0.98 or has_prior_owl_bottom(df, t)
       return vdu_vol_ok and len(touching_ma) > 0 and tight_bar and uptrend_or_base
   ```
5. **Nuances & Quality Scoring:**
   - **No Breakout Confirmation Needed (`[OWL24 pp. 41, 48]`):** Buy directly on the VDU day at the MA, then optionally add on the ensuing breakout or PP.
   - **1-Day-Wonder Pullback (`[OWL24 p. 50]`):** Big-volume 1-day breakout spikes often mean-revert back to `ema20` on VDU volume—buyable at `ema20`.
   - **Preferred MA (`[G20Q3 p. 88, 222]`):** `ema20` is Morales's preferred deeper pullback anchor over steeper `sma10`.
6. **Hard Disqualifiers:** Volume contraction `< 35%` below average (e.g., `-32%` rejected in `[G22Q3 p. 207]`); rallying *up* into overhead MA resistance during a bear/topping structure (that is a **short-side `S4` VDU rally**, NOT a long VDU `[OWL24 p. 38]`); decisive heavy-volume slice below the supporting MA (`[OWL24 p. 51]`).
7. **Entry Execution Rules:** Enter near close (once low daily volume is assured) or intraday on a tight tap of `sma10`/`ema20`/`sma50`/`ema65` (optionally timed via `5m 620-chart` MACD stretch/cross `[G22Q2 p. 27]`), within `~1%–2%` of the MA.
8. **Initial Stop & Invalidation:** Supporting MA minus **`1%` default** (`2%–3%` max with smaller size) porosity (`[OWL24 pp. 39–40, 50]`), capping losses at **`3%–5%` max** (`[OWL24 p. 51]`).
9. **Trade Management / Exit Rules:** Add on subsequent `L1`/`L2`/`L3` PP or base breakout; trail via Seven-Week Rule (`sma10`/`ema20` or `sma50`). Watch for mainstream-capitulation climax exits (`[OWL24 p. 43]`).
10. **Execution Suggestion Payload:** `action = BUY_VDU_AT_MA`, `support_ma = best_ma`, `vol_pct_vs_avg50 = (rvol - 1)*100`, `stop_px = support_ma * (1 - porosity)`.

---

### L8. Price Undercut & Rally (`U&R`)

1. **ID & Citations:** `L8_PRICE_UR` | `[OWL24 pp. 87–97, 101–104]`, `[G20Q1–G22Q4 p. 5]`, `[G20Q1 p. 116]`, `[G20Q3 p. 465]`.
2. **Thesis & Regime Fit:** Wyckoff's Spring (`[OWL24 p. 88]`). Weak holders' stops below a prior meaningful low are washed out, trapping shorts and exhausting selling so price snaps back above the low. **Regime-Critical (`[G22Q2 p. 296]`):** In `RECOVERY_TURN` / `BULL_TREND`, launches intermediate uptrends; in `BEAR_WAVE_1_2`, acts primarily as a **short-cover point and 1–3 day bounce** ("one-day wonder U&R" `[G22Q4 p. 21]`).
3. **Preconditions & Context:**
   - **No Volume Minimum, No Magnitude Minimum, No Fixed Lookback (`[CANON: OWL24 p. 90, p. 5 Note #2]`):** Valid on light, average, or heavy volume; rallying back above the prior low by *"a penny, a dime, a dollar, or more"* is sufficient.
   - **Variants:**
     - **Mini-U&R:** Undercutting a short `5–15` day range low (`[G20Q1 p. 116]`).
     - **Standard U&R:** Undercutting a `15–65` day swing/base low.
     - **Macro-U&R:** Undercutting a prior low from months ago (`> 65` days `[OWL24 pp. 90–94]`).
     - **Slow-Motion U&R:** Takes `2–5` days after the undercut to reclaim the prior low (`[G20Q3 p. 465]`).
   - **Boundary Guards Against "U&R Happy" (`[CANON: OWL_FEED 2023-08-24, 2024-01-28, 2026-12-11]`):**
     - **Minimum Base Depth / Age:** Do **NOT** use a brief `1–2` day uptrend pullback low as a U&R anchor; minimum is a **`2–3` week flag low** (or deeper base low) or an **IPO Issue Price** (`[OWL_FEED 2023-08-24, 2026-12-11]`).
     - **Max Undercut Collapse (`> 20%` Disqualifier):** Dropping **`> 20%` below** a prior low invalidates that low as a meaningful U&R anchor (`CLSK` `[OWL_FEED 2024-01-29]`). High implied volatility (`> 150% IV`) does **not** widen U&R tolerances.
   - **DBOV Precursor (`[G20Q1 p. 212]`):** "Down Big on Volume" panic flush never bought alone—wait for the ensuing `U&R` trigger.
4. **Exact Detection Algorithm:**
   ```python
   def detect_L8_price_ur(df, t, swing_lows):
       # swing_lows: causal confirmed prior meaningful lows (e.g. SwingPivots + raw N-day structural lows)
       # Prefer earlier/lower prior low if clustered lows exist [CANON: OWL24 p. 103]
       candidates = []
       for L_bar, L_px, tier in swing_lows:
           if t - L_bar < 3:
               continue
           # Undercut happened either today (intraday) OR within past 1..5 bars (slow-motion U&R) [G20Q3 p. 465]
           undercut_today = df.low[t] < L_px
           recent_undercut = any(df.low[k] < L_px for k in range(max(L_bar + 1, t - 5), t)) and \
                             all(df.close[k] < L_px for k in range(max(L_bar + 1, t - 5), t))
           # Rally back above L_px (strict reclaim by any amount) [CANON: OWL24 p. 90]
           reclaimed = df.close[t] > L_px or (undercut_today and df.high[t] > L_px)  # intraday trigger vs close-confirmed
           if (undercut_today or recent_undercut) and reclaimed:
               candidates.append((L_bar, L_px, tier, "SINGLE_DAY" if undercut_today else "SLOW_MOTION"))
       return select_lowest_meaningful_candidate(candidates)  # [OWL24 p. 103]
   ```
   *(Compatible with `EPs/undercut_detectors.py`: `PivotLowUndercutEvent` detects the undercut; `L8_PRICE_UR` triggers when `price` subsequently crosses back `> pivot_low_price`!)*
5. **Nuances & Quality Scoring:**
   - **Index Synchronization (`[OWL24 pp. 92–94, 101–103]`):** Highest-conviction market turn when `IXIC`/`SPX` and `>= 3` leaders post U&Rs together amid extreme bearish AAII/NAAIM sentiment.
   - **Ugly Duckling Stacking (`[OWL24 pp. 91, 96–99]`):** U&R followed by `VDU` -> `BFPP` -> `BFBGU` compounds conviction.
   - **Beware "U&R Happiness" (`[G22Q4 p. 92]`):** Do NOT buy/hold a U&R if the bar is simultaneously a `Shortable Gap-Down (SGD)` or slamming straight into overhead MA resistance.
6. **Hard Disqualifiers:** Closing back *below* `L_px` at the end of the day if evaluating EOD (`close[t] <= L_px`); chasing `> 3%–5%` above `L_px` (`[OWL24 p. 90]`—entry must be *"as close as possible"* to `L_px`); holding blindly through overhead `ema20`/`sma50` rejection in a bear market (`[G20Q3 p. 378]`).
7. **Entry Execution Rules:**
   - **Intraday Trigger:** Buy as price crosses back **above `L_px`** (using `L_px` itself as entry/stop reference `[OWL24 p. 90, p. 5 Note #2]`). If uncomfortable being below an overhead MA, wait for `L9_MAUR` (`[OWL24 p. 89]`).
   - **Start Small on High-Velocity Index Bottoms (`[OWL24 p. 93]`):** Starter size (`0.5x`) and let velocity work.
8. **Initial Stop & Invalidation:**
   - **Exact Selling Guide = `L_px`**, allowing **`0%–1%` tight Morales default** or **`2%–3%` porosity with smaller size** (`[OWL24 pp. 94, 105–106]`).
   - **Immediate Re-Entry Persistence (`[OWL24 p. 97]`):** If stopped out at `L_px * (1 - 0.01)` and price immediately rallies back `> L_px`, re-enter without hesitation.
   - **360-Degree Flip Short (`[G20Q1 p. 180, G22Q2 p. 71]`):** In `CHOPPY`/`BEAR`, if U&R fails back below `L_px` decisively, flip short with `L_px` as covering guide.
9. **Trade Management / Exit Rules:**
   - In `BULL`/`RECOVERY`: transition trailing stop to `sma10`/`ema20`/`sma50` as it clears MAs; scale/add on `VDU`/`BFPP`/`PP`.
   - In `BEAR`: take quick swing profits at overhead `sma10`/`ema20`/`sma50` or `Windowsill` (`[G22Q2 p. 296]`).
10. **Execution Suggestion Payload:** `action = BUY_STOP_AT_PRIOR_LOW`, `trigger_px = L_px + 0.01`, `stop_px = L_px * (1 - porosity)`, `horizon = "INTERMEDIATE" if regime in BULL/RECOVERY else "SWING_TO_OVERHEAD_MA"`.

---

### L9. Moving Average Undercut & Rally (`MAU&R`)

1. **ID & Citations:** `L9_MAUR` | `[OWL24 pp. 87–104]`, `[G20Q1–G22Q4 p. 5]`, `[G20Q2 p. 141]`, `[G22Q4 p. 364]`.
2. **Thesis & Regime Fit:** Shakeout below a key moving average (`sma10`, `ema20`, `sma50`, `ema65`, or `sma200`—most commonly `ema20`, `sma50`, `sma200` `[OWL24 p. 89]`) followed by an immediate or multi-day reclaim back above that MA. Often acts as a safer alternative to `L8_PRICE_UR` when overhead MAs sit nearby (`[OWL24 p. 89]`).
3. **Preconditions & Context:** Same as `L8_PRICE_UR`—**no minimum volume or rally magnitude required** (`[OWL24 p. 90]`); valid single-day or slow-motion (`1–5` days under MA before reclaim `[G22Q4 p. 364]`).
   - **Mandatory "Shakeout Feel" Limit (`[CANON: OWL_FEED 2024-01-28 Alt-Currency Lessons]`):** An `MAU&R` must be a **quick `1–2` day shakeout/fake-out** around the MA (`~1–5` days max). Reclaiming an MA after living/trending beneath it for weeks (`~1` month under `sma10`) is **NOT** an `MAU&R` (`BFPP`/`BFBGU` only).
   - **Inert Reaction Disqualifier (`[CANON: OWL_FEED 2026-06-05]`):** A weak 2nd-day bounce briefly reclaiming `sma10`/`ema20` and immediately reversing back below is an **inert reaction** (= 2nd short entry), NOT a valid `MAU&R`.
   - **Secondary Offering Absorption `MAU&R` (`[CANON: OWL_FEED 2025-08-07]`):** Reclaiming `ema20` on daily volume exceeding the secondary offering share count is a valid `MAU&R` (take quick `620` profits if market is weak).
4. **Exact Detection Algorithm:**
   ```python
   def detect_L9_maur(df, t):
       triggers = []
       for name, ma in [("ema20", df.ema20), ("sma50", df.sma50), ("sma200", df.sma200),
                        ("sma10", df.sma10), ("ema65", df.ema65)]:
           if pd.isna(ma[t]):
               continue
           undercut_today = df.low[t] < ma[t] and df.close[t] > ma[t]
           # Slow-motion MAU&R: closed below MA for 1..5 bars, now closes back > MA [G22Q4 p. 364]
           slow_reclaim = (df.close[t - 1] < ma[t - 1]) and (df.close[t] > ma[t]) and \
                          any(df.close[k] >= ma[k] for k in range(max(0, t - 8), t))
           if undercut_today or slow_reclaim:
               triggers.append((name, ma[t], "SINGLE_DAY" if undercut_today else "SLOW_MOTION"))
       return triggers
   ```
5. **Nuances & Quality Scoring:**
   - **Index MAU&R Market-Turn Signal (`[OWL24 pp. 101–103]`):** `IXIC` or `SPX` posting a `sma200` (or `sma50`) `MAU&R` after 3 waves down + extreme bearish sentiment replaces O'Neil's FTD as a primary market-bottom signal.
   - **Coincidence with `L8_PRICE_UR` / `L1_PP` (`[OWL24 p. 97]`):** When `MAU&R` simultaneously triggers a `Price U&R` and/or `Pocket Pivot` volume, upgrade conviction to **A+**.
6. **Hard Disqualifiers:** Extended `> 2%–3%` above the reclaimed MA at close; immediate rejection into a higher overhead MA (`sma50`/`sma200`) during `BEAR_WAVE_1_2` without taking profits.
7. **Entry Execution Rules:** Buy **right at the MA** as price crosses upward through `MA[t]` (or at close within `<= 1%–2%` of `MA[t]`) (`[G20Q1–G22Q4 p. 5]`, `[OWL24 p. 90]`).
8. **Initial Stop & Invalidation:** Reclaimed `MA[t]` minus `1%` default (`2%–3%` max with smaller size) (`[OWL24 pp. 94, 105–106]`). Flip short on decisive failure back below `MA[t]` in `BEAR`/`CHOPPY` (`[G22Q2 p. 86]`).
9. **Trade Management / Exit Rules:** Trail using the reclaimed MA (and Seven-Week Rule if trend develops); in bear markets, trim at next overhead MA (`sma50`/`sma200`) or `Windowsill`.
10. **Execution Suggestion Payload:** `action = BUY_STOP_AT_MA`, `ma_name = name`, `trigger_px = ma[t]`, `stop_px = ma[t] * (1 - porosity)`.

---

### L10. Roundabout Pocket Pivot (`RAPP`) / Roundabout Base

1. **ID & Citations:** `L10_ROUNDABOUT` | `[OWL24 pp. 52, 64–65]`, `[G20Q1 p. 30]`, `[G20Q2 pp. 36, 46]`, `[G20Q3 p. 339]`.
2. **Thesis & Regime Fit:** Early right-side entry in a stock that has already stopped falling, **spent weeks rounding out the bottom of a deep base with a slight upward bias**, and flashes a Pocket Pivot at/through `ema20`, `sma50`, or `sma200` (`[OWL24 pp. 52, 64–65]`). Strong in `RECOVERY_TURN` and `BULL_TREND`.
3. **Preconditions & Context:**
   - Prior deep decline (`>= 25%–50%` `[ALGO PROXY]`).
   - Minimum rounding duration (`>= 15–30` trading days `[ALGO PROXY]`; `[COCKPIT13 p. 273]` warns if `< 2 months` from sharp crash, wait for close `> sma50`).
   - Base lows flatten and curve gently upward (`low` trough earlier than `t-10`, higher short-term lows, `sma10 >= ema20` flattening/turning up `[ALGO PROXY]`).
4. **Exact Detection Algorithm:**
   ```python
   def detect_L10_roundabout(df, t):
       prior_deep_decline = df.close[t - 1] <= df.hi52[t - 1] * 0.80  # [ALGO PROXY]
       rounding_base = has_rounding_bottom(df, t - 1, min_days=20)      # trough in [-60,-15], rising higher lows
       pp_vol = df.volume[t] > max_down_vol(df, t, 10)
       price_ok = df.close[t] > df.close[t - 1] and df.close_pos[t] >= 0.50
       # Trigger: clearing/bouncing off ema20, sma50, or sma200 on right side of saucer/cup [OWL24 pp. 52, 65]
       clears_ma = any(df.low[t] <= ma[t] * 1.015 and df.close[t] >= ma[t]
                       for ma in (df.ema20, df.sma50, df.sma200) if pd.notna(ma[t]))
       return prior_deep_decline and rounding_base and pp_vol and price_ok and clears_ma
   ```
5. **Nuances & Quality Scoring:** Distinguished from `L4_BFPP` by **time spent rounding sideways/slightly upward** rather than sharp bounce off absolute lows (`[OWL24 p. 52]`). Often stalls on day 1 at `sma50`/`sma200` confluence then clears on day 2 (`ENPH Oct 2021`, `[OWL24 p. 65]`).
6. **Hard Disqualifiers:** V-shaped spike straight up within `< 2 months` of crash without closing `> sma50` (`[COCKPIT13 p. 273]`); multi-month active downtrend with lower lows (`[OWL24 p. 14]`).
7. **Entry Execution Rules:** Enter near close on the RAPP (or on 1–2 day `VDU` retest of `ema20`/`sma50` if first RAPP stalls at `sma50`/`sma200` `[OWL24 p. 65]`).
8. **Initial Stop & Invalidation:** Reclaimed/tested MA (`ema20`, `sma50`, or `sma200`) minus `1%–3%` porosity.
9. **Trade Management / Exit Rules:** Resets Seven-Week Rule clock once above `sma50`; add on subsequent `L1`/`L2` PPs or base breakout.
10. **Execution Suggestion Payload:** `action = BUY_RAPP`, `anchor_ma = cleared_ma`, `stop_px = anchor_ma * (1 - porosity)`.

---

### L11. Ugly Duckling & `LUie` ("L"-to-"U") Upside Resolution

1. **ID & Citations:** `L11_LUIE_UGLY_DUCKLING` | `[OWL24 pp. 52–104]`, `[G20Q2 pp. 368, 380]`, `[G20Q3 pp. 305, 431]`, `[G20Q4 p. 430]`, `[G22Q3 p. 10]`.
2. **Thesis & Regime Fit:**
   - **Ugly Duckling (Meta-Class):** Buying beaten-down, "ugly" charts *strictly* when they fire a concrete OWL trigger (`L4_BFPP`, `L6_BFBGU`, `L8_PRICE_UR`, `L9_MAUR`, `L12_WYCKOFF_RETEST`) (`[G22Q1 p. 7]`).
   - **`LUie` ("L" into "U"):** A sharp vertical drop followed by a **flat horizontal shelf ("L")** along `sma10`/`ema20` that **masquerades as a Bear Flag**—then unexpectedly resolves **upward** via a `PP`, `VDU` bounce, or catalyst into a `"U"` (`[G20Q2 p. 368]`, `[G20Q4 p. 430]`). Works in `RECOVERY_TURN` and `CHOPPY_ROTATION`.
3. **Preconditions & Context (`LUie`):**
   - Sharp prior drop (`>= 15%` in `<= 10` bars `[ALGO PROXY]`—the vertical stem of the `"L"`).
   - Followed by `>= 5–15` days of flat/tight sideways consolidation hugging `sma10`/`ema20` (and/or `sma50`) with contracting volatility/volume (`[G20Q4 p. 430]`).
4. **Exact Detection Algorithm (`LUie` Upside Resolution):**
   ```python
   def detect_L11_luie_long(df, t):
       # 1. Prior sharp drop ("L" stem) within past 10..30 bars [ALGO PROXY]
       stem_drop = has_sharp_drop_before_shelf(df, t, min_drop_pct=0.12, shelf_len=5)
       # 2. Tight horizontal shelf ("L" base) hugging sma10/ema20 [ALGO PROXY]
       shelf_high = df.high[t - 8 : t].max()
       shelf_low = df.low[t - 8 : t].min()
       tight_shelf = (shelf_high / shelf_low - 1.0) <= 0.10
       # 3. Upside Resolution trigger: PP (10d or 5d), MAU&R, or VDU support hold breaking above shelf/MA [G20Q4 p. 430]
       trigger_pp = (df.volume[t] > max_down_vol(df, t, 5)) and (df.close[t] > df.close[t - 1])
       trigger_vdu = detect_L7_vdu(df, t)
       near_ma = min(abs(df.close[t] - df.sma10[t]), abs(df.close[t] - df.ema20[t])) / df.close[t] <= 0.02
       return stem_drop and tight_shelf and near_ma and (trigger_pp or trigger_vdu)
   ```
5. **Nuances & Quality Scoring:** Because `"L"` formations look like Bear Flags, short-sellers pile in; when `VDU` or `PP` triggers upside resolution, short-covering fuels the `"U"` (`[G20Q3 p. 305]`).
6. **Hard Disqualifiers:** Entering *before* `VDU`/`PP`/`U&R` confirmation while still sliding downward; chasing extended above `shelf_high`.
7. **Entry Execution Rules:** Enter at `sma10`/`ema20` along the flat base of the `"L"` on `VDU` or on the upside `PP` (`[G20Q4 p. 430]`).
8. **Initial Stop & Invalidation:** `sma10`/`ema20` (or `shelf_low`) minus `1%` porosity (`[G20Q4 p. 430]`).
9. **Trade Management / Exit Rules:** Classic **360-degree flip-point**: if the `"L"` breaks *below* `shelf_low`/`ema20`, stop out and flip short as a standard Bear Flag (`S4`) (`[G20Q4 p. 430]`). If it resolves upward, trail via `sma10`/`ema20`/`sma50`.
10. **Execution Suggestion Payload:** `action = BUY_LUIE_RESOLUTION`, `flip_point = min(ema20, shelf_low)`, `stop_px = flip_point * (1 - porosity)`, `flip_short_on_break = True`.

---

### L12. Wyckoffian Retest ("Test for Supply") & Shakeout+3 (Historical Contrast)

1. **ID & Citations:** `L12_WYCKOFF_RETEST` | `[OWL24 pp. 78, 88]`, `[G20Q4 p. 233]`, `[G20Q1 p. 189, 296]`, `[TLOD10 pp. 400–401]`.
2. **Thesis & Regime Fit:** Exact Wyckoff **"Test for Supply"** (`[G20Q4 p. 233]`): after an initial low and strong-volume bounce, price pulls back toward that first low **without quite reaching/undercutting it** while **volume dries up dramatically** (`VDU`), proving selling supply is exhausted. Useful in `RECOVERY_TURN` and post-`BFBGU` retests (`[OWL24 p. 78]`).
   - *Historical Note on Shakeout-Plus-Three (`[TLOD10 p. 400]`, `[OWL24 p. 88]`):* O'Neil/Livermore bought `3` points (`4–5` pts for `$100+` stocks) above a prior base-low undercut on a swift V-turn; **Morales explicitly deprecated Shakeout+3 in `[OWL24 p. 88]`** because waiting `+3` points creates `7%–8%` stop risk, replacing it with `L8_PRICE_UR` directly at the prior low.
3. **Preconditions & Context:** A distinct prior swing low `L_px` followed by a strong-volume bounce (`>= 1.2x vol_avg50` `[ALGO PROXY]`) and a `3–15` day pullback toward `L_px` (often converging on `sma10`, `ema20`, or `sma200` `[OWL24 p. 78, G20Q4 p. 233]`).
4. **Exact Detection Algorithm (`Wyckoffian Retest`):**
   ```python
   def detect_L12_wyckoff_retest(df, t, recent_low_bar, recent_low_px):
       # 1. Bounce occurred after recent_low_bar on strong volume [CANON: G20Q4 p. 233]
       bounce_vol_ok = df.volume[recent_low_bar : t - 1].max() >= 1.20 * df.vol_avg50[t - 1]  # [ALGO PROXY]
       # 2. Pullback approaches recent_low_px WITHOUT undercutting it (or holds >= L_px) [CANON: G20Q4 p. 233]
       # [ALGO PROXY]: low[t] within 0% to +3% above recent_low_px (or +0.5 ATR14)
       higher_low_near_test = (df.low[t] >= recent_low_px) and (df.low[t] <= recent_low_px * 1.03)
       # 3. Volume dries up sharply on the retest (VDU <= -35% vs avg50 and << bounce volume) [CANON]
       vdu_ok = df.volume[t] <= 0.65 * df.vol_avg50[t - 1]
       # 4. Often meets key MA (sma10, ema20, or sma200) [G20Q4 p. 233, OWL24 p. 78]
       return bounce_vol_ok and higher_low_near_test and vdu_ok and (t - recent_low_bar >= 3)
   ```
5. **Nuances & Quality Scoring:** Higher score if the retest simultaneously touches `sma10`, `ema20`, or `sma200` (`[OWL24 p. 78]`, `[G20Q4 p. 233]`). Also applies to retesting a **`BFBGU` intraday low** (`[OWL24 p. 74]`).
6. **Hard Disqualifiers:** Heavy-volume retest (`volume > 0.85 * vol_avg50`) or decisive undercut closing below `recent_low_px` without reclaiming (`L8_UR` fails).
7. **Entry Execution Rules:** Buy on the quiet retest day (near close or on `5m 620` turn at the MA/test zone).
8. **Initial Stop & Invalidation:** `recent_low_px` (or supporting MA) minus `1%` default porosity (`[G20Q4 p. 233]`).
9. **Trade Management / Exit Rules:** Add on subsequent `PP`/breakout; trail via MA/Seven-Week Rule.
10. **Execution Suggestion Payload:** `action = BUY_WYCKOFF_RETEST`, `test_low_px = recent_low_px`, `stop_px = recent_low_px * (1 - porosity)`.

---

### L13. Livermore Century Mark Rule (Long)

1. **ID & Citations:** `L13_CENTURY_MARK_LONG` | `[G20Q2 p. 338]`, `[G20Q3 pp. 28, 54, 64, 92]`, `[G20Q4 p. 515]`, `[G22Q3 pp. 249, 379]`, `[OWL_FEED 2023-07-28, 2025-02-23, 2026-09-21]`.
2. **Thesis & Regime Fit:** Psychological round-number inflection at multiples of `$100` (`$100, $200, ..., $900`, `$1,000` **Millennial Mark**, `$1,100+`; **not `$50`** `[G20Q2 p. 338]`). Decisive penetration triggers rapid momentum (*"10–20 points 'in a jiffy'"* `[G22Q3 p. 379]`). **"Century Mark set-ups overshadow GUPPs, BGUs, and PPs"** (`[OWL_FEED 2026-04-10]`). Note: `$100` increment = `+33.33%` from `$300` vs `+10%` from `$1,000` (`[OWL_FEED 2026-09-21]`).
3. **Preconditions & Context:**
   - **Freshness & Split Filter (`[OWL_FEED 2026-09-21]`):** Works best in **fresh leaders**; old names with repeated splits (`10-for-1`, `7-for-1`, `4-for-1`) obscure prior Century Marks (exception: macro media benchmarks like `$100` Crude Oil). Multiple prior failed attempts remain valid (`SPOT` `$500` on 7th try `[OWL_FEED 2025-02-23]`).
   - **Skip Extended/Pre-Earnings Sprints (`[OWL_FEED 2026-09-21]`):** Avoid buying Century Marks after near-vertical extended runs from lows or right before earnings without cushion. On blistering runs, use **`ema3` or `ema6`** (`3-dema`/`6-dema`) or `C` as tight selling guides (`+40%+` past `sma10` possible in modern FOMO runs).
   - **Volume NOT Required (`[CANON: G20Q3 p. 54]`):** Unlike Pocket Pivots or BGUs, Century Mark entries do **not** require a volume threshold.
4. **Exact Detection Algorithm:**
   ```python
   def detect_L13_century_mark_long(df, t):
       # Candidate century marks near current bar [CANON: multiples of $100]
       c_marks = [100 * k for k in range(1, int(df.high[t] // 100) + 2)]
       for C in c_marks:
           # Crosses above C today OR pulls back constructively to test C from above [G20Q3 p. 54, G20Q4 p. 515]
           crossed_up = (df.low[t] <= C and df.close[t] > C) or (df.close[t - 1] < C and df.high[t] > C)
           within_buy_range = C <= df.close[t] <= C * 1.02  # [CANON: ~2% buy range, G20Q4 p. 515]
           if crossed_up and within_buy_range:
               return True, C
       return False, None
   ```
5. **Nuances & Quality Scoring:** Higher velocity if paired with a `PP`, `BGU`, or shakeout below `sma10` (`[G20Q1 p. 164]`). Note: `$1,000` **Millennial Mark** behaves identically (`[G20Q3 p. 10]`).
6. **Hard Disqualifiers:** Chasing `> 2%` above `C`; stock reversing back below `C` at close (which flips immediately to **`S8_CENTURY_MARK_SHORT`** `[G20Q1 p. 215]`).
7. **Entry Execution Rules:** Buy on the upward breach of `C` within **`~2%`** above `C` (or on constructive pullbacks back to `C` `[G20Q4 p. 515]`).
8. **Initial Stop & Invalidation:** Use **`C` itself** as the tight selling guide with **`~1%` porosity** (`stop_px = C * 0.99` `[G20Q4 p. 515]`).
9. **Trade Management / Exit Rules:** **360-Degree Flip (`[G22Q3 p. 249, G20Q4 p. 402]`):** If stopped out below `C`, flip short (`S8`); if it then re-clears `C`, immediately flip back long. Once extended above `C`, trail with `sma10`/`ema20`/Seven-Week Rule.
10. **Execution Suggestion Payload:** `action = BUY_STOP_CENTURY_MARK`, `century_level = C`, `max_buy_px = C * 1.02`, `stop_px = C * 0.99`.

---

### L14. Standard Base Breakout / Re-Breakout & Post-Pivot Consolidation

1. **ID & Citations:** `L14_BASE_BREAKOUT` | `[TLOD10 pp. 33, 88, 177–181, 358–362]`, `[COCKPIT13 pp. 46–78, 199–200, 467]`, `[OWL24 pp. 6, 18–19, 23]`.
2. **Thesis & Regime Fit:** Classic O'Neil new-high base pivot (`cup-with-handle`, `double-bottom` midpoint, `ascending base`, `flat base`), **strictly filtered through OWL awareness**: in modern algo/QE markets, Morales prefers entering earlier on `L1_PP`/`L7_VDU` inside the base (`[OWL24 pp. 18–19]`) and treats base breakouts primarily as **confluence boosters or re-breakouts after initial shakeouts**. Strictly for `BULL_TREND`.
3. **Preconditions & Context:**
   - Proper weekly base (`>= 5–6` weeks for Flat Base `10–15%` deep or `12–26` weeks `15–33%` deep for Cup-with-Handle `[OWL_FEED Glossary]`; `4–5` down weeks on left side for 1st-stage base `[TLOD10 pp. 110, 362]`).
   - *Rule of Three Update (`[OWL_FEED 2025-02-11]`):* Morales explicitly rejects O'Neil's `Rule of Three` as *"mostly bunk"*—evaluate each re-breakout purely on present price/volume action.
4. **Exact Detection Algorithm:**
   ```python
   def detect_L14_base_breakout(df, t):
       # Pivot = prior base/handle high over trailing 25..120 days [ALGO PROXY]
       pivot = rolling_base_pivot_high(df, t - 1)
       breaks_pivot = df.high[t] > pivot and df.close[t] >= pivot
       # Volume Gate [CANON: TLOD10 p. 178, COCKPIT13 p. 199]:
       # Standard breakout requires >= 1.50x vol_avg50; OR valid with < 1.50x ONLY IF L1_PP passes!
       std_vol_ok = df.volume[t] >= 1.50 * df.vol_avg50[t - 1]
       pp_vol_ok = detect_L1_standard_pp(df, t)
       not_overextended = df.close[t] <= pivot * 1.05  # [CANON: O'Neil 5% chase limit]
       return breaks_pivot and (std_vol_ok or pp_vol_ok) and not_overextended
   ```
5. **Nuances & Quality Scoring:**
   - **PP + Breakout Dual Confirmation (`[TLOD10 p. 180]`):** Highest-conviction breakout (`std_vol_ok and pp_vol_ok`).
   - **Re-Breakout (`[OWL24 p. 23]`):** Breakout succeeding on the 2nd try after an initial failed breakout shakes out weak hands (`ROKU Nov 2020`).
   - **Do Not Buy SUFB (`[G22Q1 p. 16]`):** Breakouts launching straight up from the bottom of a deep base without a handle/tightness are prime `DTSS`/`POD` failure traps.
6. **Hard Disqualifiers:** `volume < 1.50x vol_avg50` AND fails `L1_PP` (`[TLOD10 p. 179]`); chased `> 5%` above `pivot` (`[COCKPIT13 p. 57]`); 4th-stage+ wide-and-loose late base in deteriorating market (`[COCKPIT13 Q55 p. 504]`); `CHOPPY`/`BEAR` regime where breakouts act as `S7_DTSS` traps (`[OWL24 p. 6]`).
7. **Entry Execution Rules:** Buy as price crosses `pivot` (preferably already holding an earlier `L1_PP`/`L7_VDU` core position so breakout acts as an add, avoiding the `13%` chase trap `[COCKPIT13 p. 57]`).
8. **Initial Stop & Invalidation:** Tight OWL stop at `sma10`/`ema20`/`sma50` (`1%–3%` porosity) or `pivot` failure (`S7` 360-flip if reversed decisively below `pivot` in weak tape). Hard max loss `<= 7%–8%` (`[TLOD10 p. 25]`).
9. **Trade Management / Exit Rules:**
   - If `std_vol_ok` and proper `>= 5–6` week base gains **`>= +20%` in `<= 3 weeks`**, invoke O'Neil's **8-Week Hold Rule** (`[TLOD10 p. 88]`)—else follow the **Seven-Week Rule**.
10. **Execution Suggestion Payload:** `action = BUY_BREAKOUT_OR_ADD`, `pivot_px = pivot`, `has_pp_confluence = pp_vol_ok`, `max_chase_px = pivot * 1.05`.

---

### L15. Gap-Up Pocket Pivot (`GUPP` / "Guppy", formerly `BPPGU`)

1. **ID & Citations:** `L15_GUPP` | `[OWL_FEED 2026-04-09 The Unlikely BPPGUs]`, `[OWL_FEED 2026-04-10 My GUPP Runneth Over]`, `[OWL_FEED 2026-04-14 Guppy Patrol]`, `[OWL_FEED 2026-08-02 Hand-Stamped]`.
2. **Thesis & Regime Fit:** Gap-up moves that fire a **Pocket Pivot volume signature** (`volume > max 10-day down-volume`) **without** reaching the `>= 1.50x` 50-day avg volume threshold required for a full `L5_BGU` (`[OWL_FEED 2026-04-09/10]`). Captures stealth institutional gap-ups in `BULL_TREND` and `RECOVERY_TURN`.
3. **Preconditions & Context:** Same constructive base/uptrend and fundamental/thematic filters as `L1_STANDARD_PP` (must close in upper half and not be extended from base/prior consolidation).
4. **Exact Detection Algorithm:**
   ```python
   def detect_L15_gupp(df, t):
       # Gap-up that fails BGU 1.50x volume (or gap < 0.75*ATR40) YET satisfies 10-day PP volume [CANON: OWL_FEED 2026-04-09/10]
       is_gap_up = df.low[t] > df.high[t - 1] or (df.open[t] >= df.close[t - 1] * 1.015)  # [ALGO PROXY]
       not_full_bgu = not detect_L5_bgu(df, t)
       pp_vol_ok = df.volume[t] > max_down_vol(df, t, 10)
       price_ok = df.close[t] > df.close[t - 1] and df.close_pos[t] >= 0.50
       return is_gap_up and not_full_bgu and pp_vol_ok and price_ok and not is_V_or_wedging(df, t)
   ```
5. **Nuances & Quality Scoring:** **Hierarchy Rule (`[CANON: OWL_FEED 2026-04-10]`):** *"Century Mark set-ups overshadow GUPPs, BGUs, and PPs."*
6. **Hard Disqualifiers:** Extended well past the `GUPP` day range (`[OWL_FEED 2026-04-14]`); V-shaped or multi-month downtrend (unless explicitly bottom-fishing).
7. **Entry Execution Rules:** Buy **at or very near the GUPP levels** (`<= 2%–3%` above `gupp_low` or near close once PP volume confirms `[OWL_FEED 2026-04-14]`).
8. **Initial Stop & Invalidation (`[CANON: OWL_FEED 2026-04-10]`):** If near a moving average (`sma10`, `ema20`, `sma50`), use the **MA**; **if NOT near an MA, use the `GUPP` day's intraday low** (`1%–2%` porosity) as the tight selling guide, identically to a `BGU`.
9. **Trade Management / Exit Rules:** Resets Seven-Week Rule clock if emerging from a base; trail via `sma10`/`ema20`/`sma50` (`360-degree` short flip if `GUPP` low breaks decisively in weak tape).
10. **Execution Suggestion Payload:** `action = BUY_GUPP_NEAR_LOW_OR_CLOSE`, `anchor_level = nearby_ma or low[t]`, `stop_px = anchor_level * (1 - porosity)`.

---

## Section 4 — Short Setups (Full Algorithmic Specifications)

> **Short-Side Universal Safety Gates (`[CANON: SHORT15 pp. 48–87; COCKPIT13 p. 510; G22Q2 p. 108; OWL_FEED 2025-08-03]`):**
> 1. **Never short purely on "high valuation / P/E"** while uptrend is intact (`[SHORT15 p. 34]`), and do **NOT** wait for `-20%` bear markets or cover blindly on Follow-Through Days (`[OWL_FEED 2025-08-03]`).
> 2. **Liquidity Gate:** `vol_avg50 >= 1,000,000–2,000,000` shares/day (`2M–5M+` preferred); if `< 1M`, cap position at `min(0.005 * vol_avg50 * close, 0.05 * equity)`.
> 3. **1% Equity Risk Formula:** `max_position_dollars = (0.01 * account_equity) / stop_distance_pct` (`[SHORT15 p. 83]`).
> 4. **Mandatory Pocket Pivot Cover Rule:** Regardless of percentage stop, **if a short flashes a valid upside Pocket Pivot**, **cover immediately** (`[SHORT15 pp. 81–82]`).
> 5. **No-Man's-Land Ban:** Do **not** initiate new shorts far below MAs/support (`> 3%–5%` away from overhead MA/resistance) or after an index breaks `50-dma`/`100-dma` into congestion (`[G22Q1 p. 166; OWL_FEED 2024-04-21]`).
> 6. **3rd/4th-Leg Exhaustion Ban:** Never short late bear waves or 3rd-leg earnings gap-downs into major base support (`[SHORT15 pp. 55–56, 210, 221–222]`).
> 7. **Setup Hierarchy (`[OWL_FEED 2023-07-16, 2025-09-07]`):** **`DTSS` → `LSFB` → `H&S`** (early to late; H&S is *"for the slow animals in the herd"*). Use **daily + weekly MA resistance** (`10-wma` can trigger even before daily `50-dma` is reached).

---

### S1. Head-and-Shoulders (`H&S`) Top (and Fractal / Rolling Variants)

1. **ID & Citations:** `S1_HS_TOP` | `[TLOD10 pp. 248–258]`, `[SHORT15 pp. 89–100, 180–244, 245–386]`.
2. **Thesis & Regime Fit:** Institutional distribution top in former big-stock leaders (`8–12+` weeks post-peak `[SHORT15 p. 77]`; `6` weeks for fast heaters, `6+` months for large/complex tops). Primary campaign structure in `BEAR_WAVE_1_2` and `7%–19%` intermediate corrections (`[SHORT15 p. 49, 68]`). *(Note: Post-2015, Morales often initiates earlier via `S7_DTSS` or `S4` MA breaks rather than waiting for full neckline completion `[G20Q1 pp. 90–91]`.)*
3. **Preconditions & Context:**
   - Former big-stock leader after a prolonged multi-month uptrend.
   - **Left Shoulder(s):** Prior constructive consolidation(s) during the uptrend.
   - **Head Peak + Right-Side Break:** Sharp, heavy-volume break off the absolute peak (or `4-week` slow-motion high-volume rollover) slicing `sma50`/`ema20` (`[SHORT15 p. 96]`).
   - **Right Shoulder(s):** Weak-volume rally (minimum `~2 weeks` duration `[SHORT15 p. 96]`) into `ema20`, `sma50`, `sma200`, or left-shoulder congestion that stalls on `VDU` (`<= -35%` to `-45%` below `vol_avg50`).
   - **Structural Variants (`[SHORT15 pp. 95–100, 300, 363]`):** Classic (lower RS + descending neckline), Ascending Neckline, Flat Neckline, **Hydra & Shoulders** (double head), **Pinhead / Zippy** (narrow `2-week` head), **Fractal H&S** (nested inside head/RS `[SHORT15 p. 184]`), **Rolling Top / Mountain Range**, and **Squat H&S**.
4. **Exact Detection Algorithm:**
   ```python
   def detect_S1_hs_top(df, t, swing_highs, swing_lows):
       # 1. Former leader: >= 40%+ prior 6-12m run, now >= 40..120 trading days (8-24 wks) past cycle peak [SHORT15 p. 77]
       peak_bar, peak_px = max_swing_high_in_window(swing_highs, t - 180, t - 15)
       if (t - peak_bar) < 30:  # wait ~6-8 wks post-peak (except Pinhead/fractal)
           return False
       # 2. Sharp high-volume break off peak below sma50 (right side of head)
       head_break = any(df.close[k] < df.sma50[k] and df.volume[k] >= 1.3 * df.vol_avg50[k]
                        for k in range(peak_bar + 1, t))
       # 3. Bearish MA alignment: Black Cross (sma50 < sma200 or w_sma10 < w_sma40) OR price < declining ema20/sma50
       # 4. Optimal Entry Trigger [CANON: SHORT15 p. 100]: Do NOT wait for obvious neckline break;
       # short RIGHT SHOULDER weak VDU rally / reversal at ema20, sma50, sma200, or fractal neckline
       rs_rally_at_resistance = is_wedging_vdu_or_reversal_at_ma(df, t) and (df.high[t] < peak_px)
       return head_break and rs_rally_at_resistance
   ```
5. **Nuances & Quality Scoring:**
   - **Optimal Score (`[SHORT15 pp. 91–92]`):** Right shoulder peaks below left shoulder + descending neckline + rising `10-week` volume average from left to right + bearish **Black Cross** (`w_sma10 < w_sma40` leading daily `sma50 < sma200` `[SHORT15 p. 238]`).
   - **Weekly Filter (`[SHORT15 pp. 187–190]`):** Confirm daily VDU bounce against weekly chart—ensure weekly bars show stalling/churning or `w_sma10`/`w_sma40` overhead resistance.
   - **Primary vs. Secondary H&S (`[SHORT15 p. 250]`):** After primary breakdown, stocks often bounce `~50%` and build a lower **Secondary H&S** for Wave 2.
6. **Hard Disqualifiers:** Shorting obvious crowd-watched neckline breakdowns (`[SHORT15 pp. 100, 118]`); stock flashing a valid `L1_PP`/`L4_BFPP` (`[SHORT15 p. 92]`); `3rd/4th` down wave already into base support (`[SHORT15 p. 210]`).
7. **Entry Execution Rules:**
   - Enter in the **upper right shoulder** (or fractal H&S inside the head `[SHORT15 p. 184]`) on a `VDU` wedging day (`<= 0.65 * vol_avg50`) or heavy-volume outside reversal at `ema20`/`sma50`/`sma200` (`[SHORT15 pp. 119–120]`), ideally `<= 1%` (max `2%–3%`) from the MA (`[G22Q2 p. 108]`).
   - Can split into `3+` tranches ("massaging in") on reaction rallies into resistance (`[COCKPIT13 Q67 p. 513]`).
8. **Initial Stop & Invalidation:** `3%–5%` upside stop (`3%` on heavy-volume rally against short `[SHORT15 p. 81]`), OR `MA + 1%–3%` porosity (`2%–5%` overshoot warning `[SHORT15 p. 143]`), OR **reverse-layer `1/3` at `+3%`, `1/3` at `+5%`, `1/3` at `+7%`** (`[SHORT15 p. 83]`). Immediate cover on upside Pocket Pivot (`[SHORT15 p. 81]`).
9. **Trade Management / Cover Rules:**
   - **Profit Targets:** `20%–30%` in bear markets (`1/2` at `15%–20%`, `1/2` at `20%–30%` `[SHORT15 p. 84]`), or fast `10%–20%` ("Piggy Sense") in `2022`-style choppy bears (`[G22Q1 p. 155]`).
   - **U&R Campaigning (`[SHORT15 p. 85]`):** Cover on `U&R` of prior lows / `sma200` / base tops, then re-short the dead-cat bounce back into `ema20`/`sma50`.
   - **Trailing Cover:** Confirmed violation (close above + break Day-1 high) of `ema20` (or `sma50`/`sma200` if `ema20` no longer obeyed `[SHORT15 p. 209]`).
10. **Execution Suggestion Payload:** `action = SHORT_RIGHT_SHOULDER_RALLY`, `resistance_ref = ma_or_rs_peak`, `stop_px = min(entry * 1.04, resistance_ref * 1.02)`, `cover_zones = [prior_low, sma200, target_20pct]`.

---

### S2. Late-Stage Failed Base (`LSFB`)

1. **ID & Citations:** `S2_LSFB` | `[TLOD10 pp. 258–266]`, `[SHORT15 pp. 100–105, 339]`, `[G22Q1–G22Q4]`, `[OWL_FEED Glossary; 2025-08-03; 2025-09-07; 2026-07-24; 2026-08-02]`.
2. **Thesis & Regime Fit:** A late-stage (`3rd–5th+` stage) **OR "Later-Stage"** (`1st/2nd`-stage FOMO IPO `2–3` week flag or **`HLF` High, Loose Flag `> 25%` deep** `[OWL_FEED 2025-09-07, 2026-07-24]`) breakout fails abruptly back below the pivot and **`ema20` (`20-dema`) / `sma50`**, trapping breakout buyers (`[SHORT15 pp. 100–105]`).
3. **Preconditions & Context:**
   - Prior extended uptrend (`>= 10–17` up-weeks or rapid FOMO IPO surge `[OWL_FEED 2025-09-07]`).
   - Breakout attempt above `base_high` within trailing `1–20` bars that either (a) broke out on weak/VDU volume (`-35%+`), (b) emerged from a wide/loose, V-shaped CwH, or **`HLF` (`> 25%` deep flag)** (`[OWL_FEED 2026-07-24]`), or (c) **Ascending Base Failure** (`3` peaks & `3` higher lows over `9–16` weeks reversing downward `[SHORT15 p. 339]`).
4. **Exact Detection Algorithm:**
   ```python
   def detect_S2_lsfb(df, t):
       # 1. Recent breakout above prior base high in trailing 1..20 bars
       bo_bar, base_high = find_recent_breakout(df, t, lookback=20)
       if bo_bar is None:
           return False
       # 2. Modern OWL LSFB-in-progress trigger [CANON: OWL_FEED Glossary, 2025-09-07, 2026-08-02]:
       # Aggressive early entry = break below sma10; Confirmed LSFB = breakout failure + break below ema20 (20-dema),
       # especially on a "Reverse Pocket Pivot" (sharp pickup in down-volume after light volume) [2025-08-03]
       broke_pivot = df.close[t] < base_high * 0.99
       breaks_20dema = (df.close[t] < df.ema20[t]) and (df.close[t - 1] >= df.ema20[t - 1] * 0.99)
       breaks_50dma_heavy = (df.close[t] < df.sma50[t] and df.volume[t] >= 1.25 * df.vol_avg50[t])
       # 3. Secondary entry: "Walking the plank" 3-day tight bear flag (or "Ledge" >= 2 wks) on VDU [TLOD10 p. 259, Glossary]
       walking_plank = is_tight_bear_flag(df, t, days=3, max_rvol=0.65) and (df.close[t] < base_high)
       return broke_pivot and (breaks_20dema or breaks_50dma_heavy or walking_plank)
   ```
5. **Nuances & Quality Scoring:**
   - **MA Progression (`[OWL_FEED 2025-09-07, 2026-07-13]`):** `sma10` break = aggressive entry -> `ema20` break = LSFB confirmed -> **`sma50` = first tactical cover / bear-flag floor** (chopping between `sma10`/`ema20` upside and `sma50` downside) -> `sma50` break = re-short, then trail `ema20`/`sma10` lower.
   - **Porosity vs. Cover-and-Reshort (`[OWL_FEED 2025-08-03]`):** When `sma10` sits only `~2%` above `ema20`, either allow porosity up to `sma10` OR cover immediately at `ema20` and re-short at `sma10` / next `ema20` break.
   - **MA Confluence Cascade (`[SHORT15 p. 105]`):** When `sma50` (`10-wma`) and `sma200` (`40-wma`) sit close together, an LSFB break typically slices straight through both down to a prior base low.
   - **Two-Stage Path (`[SHORT15 p. 105]`):** Often plunges to `sma200`, bounces back to underside of `sma50` (prime secondary short!), then collapses into an H&S.
   - **Standalone LSFB (`[SHORT15 p. 101]`):** Can collapse straight down without forming any left shoulder.
6. **Hard Disqualifiers:** False LSFB shakeout that quickly reclaims `sma50` and breaks to new highs (`AAPL Aug 2012` `[SHORT15 p. 183]`); upside Pocket Pivot (`[SHORT15 p. 81]`).
7. **Entry Execution Rules:**
   - *Initial:* Short the heavy-volume breach of `base_high` / `sma50` (or `BGU` intraday low break `[SHORT15 p. 198]`).
   - *Secondary:* Short weak `VDU` bounce back to underside of `ema20`/`sma50`/prior base support, or add on **"walking the plank"** 3-day inverted bear flag (`[TLOD10 p. 259]`).
8. **Initial Stop & Invalidation:** `sma50` (or `base_high` / gap-down high) `+ 1%–2%` porosity; for "walking the plank" add, stop at prior day's high (`[TLOD10 p. 259]`). Max `3%–5%` stop (`[SHORT15 p. 81]`).
9. **Trade Management / Cover Rules:** Cover partial/all at `sma200` touch or prior base-low `U&R`; re-short bounce to `sma50`; trail with `ema20`.
10. **Execution Suggestion Payload:** `action = SHORT_LSFB_BREAK_OR_BOUNCE`, `failed_pivot = base_high`, `stop_px = min(entry * 1.04, sma50 * 1.02)`.

---

### S3. Punchbowl of Death (`POD`)

1. **ID & Citations:** `S3_POD` | `[TLOD10 pp. 266–281]`, `[SHORT15 pp. 105–113, 159–174]`, `[G22Q3 pp. 268, 274, 316, 361, 420]`, `[G22Q4 pp. 17, 56]`.
2. **Thesis & Regime Fit:** Oversized, violent LSFB ("Clown's Foot Syndrome" / "Dr. Jekyll to Mr. Hyde" shift `[SHORT15 pp. 106–108]`). A former hot momentum leader crashes `> 45%–50%`, then rockets straight back up the right side toward old highs as dip-buyers pile in while institutions distribute into liquidity (`[SHORT15 p. 109]`). Signature bear-market-rally trap (`2022 Q3–Q4`).
3. **Preconditions & Context:**
   - **Deep Cup (`>= 45%–50%+`):** `[G22Q3 p. 268]` enforces **`>= 50%` deep** (`50%–63%` in 2022 examples; `45.5%–55.4%` in `[SHORT15 p. 108]`).
   - **Steep V-Like Right-Side Rush:** Rapid ascent back toward left-side highs over `4–8` weeks (`[TLOD10 p. 268]`—slow gradual cups do *not* qualify). Total pattern typically `15–28` weeks (`8–26` wks for fast IPO PODs, up to `50` wks for large caps `[SHORT15 pp. 108, 171]`). Can occur even on a `2nd`-stage hot IPO (`[SHORT15 p. 113]`).
   - **Variants:** POD-with-handle (`[SHORT15 p. 108]`), Double-Bottom POD (`[SHORT15 p. 107]`), **Fractal POD** (`[G22Q4 p. 17]`).
4. **Exact Detection Algorithm:**
   ```python
   def detect_S3_pod(df, t):
       # 1. Deep punchbowl: >= 48% (canon ~50%+) peak-to-trough drop within past 40..200 trading days
       peak_bar, peak_px = find_cycle_peak(df, t, min_lookback=40, max_lookback=200)
       trough_bar, trough_px = find_min_between(df, peak_bar, t - 5)
       depth_pct = 1.0 - (trough_px / peak_px)
       if depth_pct < 0.45:  # [CANON: >= 50% in G22Q3 p. 268; 45.5%+ in SHORT15 p. 108]
           return False
       # 2. Rapid right-side rush back toward >= 80-100%+ of peak_px [ALGO PROXY]
       right_side_recovery = (df.high[t - 15 : t + 1].max() - trough_px) / max(peak_px - trough_px, 1e-6) >= 0.75
       # 3. CRITICAL MODERN OWL RULE [CANON: G22Q3 p. 268, 316; G22Q4 p. 56; SHORT15 p. 165]:
       # A punchbowl is NOT a POD until it BREAKS BELOW its 20-dema (ema20) on heavy volume!
       breaks_20dema_heavy = (df.close[t] < df.ema20[t]) and (df.close[t - 1] >= df.ema20[t - 1] * 0.99) and \
                             (df.volume[t] >= 1.25 * df.vol_avg50[t - 1])
       # Also track secondary Ultra-V bounce off sma50 back over ema20 dying on VDU [SHORT15 p. 172]
       return right_side_recovery and breaks_20dema_heavy
   ```
5. **Nuances & Quality Scoring:**
   - **Mandatory `20-dema` Gate (`[CANON: G22Q3 p. 268, G22Q4 p. 56, SHORT15 p. 165]`):** **Do NOT short prematurely** on weak-volume pullbacks inside the right-side handle; wait for the heavy-volume break below `ema20`. *(Before `ema20` breaks, you may ONLY short the exact left-side peak as `S7_DTSS` or `S8_CENTURY_MARK` `[G22Q3 p. 343]`.)*
   - **Typical Post-Break Path (`[G22Q3 p. 361]`):** Breaks `ema20` -> bounces/consolidates between `sma50` support and `sma10`/`ema20` resistance -> then breaks `sma50`.
   - **Ultra-V Bounce Trap (`[SHORT15 p. 172]`):** Violent bounce off `sma50` back *above* `ema20` that stalls on a **VDU day** right above `ema20` = prime short before slicing `sma50`/`sma200`.
6. **Hard Disqualifiers:** Cup depth `< 45%` or slow gradual right-side slope (`[TLOD10 p. 274]`); `ema20` still intact (`[G22Q3 p. 268]`); valid upside `L1_PP`/`L5_BGU` clearing the rim cleanly (`[SHORT15 p. 169]`).
7. **Entry Execution Rules:**
   - *Trigger 1:* High-volume climactic reversal off right-side peak (`5–13` day streak `[SHORT15 pp. 168, 172]`) slicing **`ema20`**.
   - *Trigger 2:* Low-volume (`VDU`) rally back up into `ema20` (or `sma50`) after initial break (`[SHORT15 pp. 163, 165]`).
   - *Trigger 3:* Failed bottom-fishing PP that drops back `< sma50` within `~5` days under a Black Cross (`[SHORT15 p. 169]`).
8. **Initial Stop & Invalidation:** `ema20` (or right-side reversal high) `+ 1%–3%` porosity; max `3%–5%` stop (`[SHORT15 p. 81]`).
9. **Trade Management / Cover Rules:** Cover partial at `sma50` touch or `15%–20%` drop; re-short `VDU` bounces into `ema20`/`sma50`; trail `ema20`.
10. **Execution Suggestion Payload:** `action = SHORT_POD_20DEMA_BREAK`, `cup_depth_pct = depth_pct`, `stop_px = min(entry * 1.04, ema20 * 1.02)`.

---

### S4. Moving Average Resistance Short / Bear Flag & Bear Flag Shake-In

1. **ID & Citations:** `S4_MA_BEAR_FLAG` | `[SHORT15 pp. 119–121, 143, 331, 336, 349, 368]`, `[G22Q1–G22Q4]`, `[OWL24 p. 38]`.
2. **Thesis & Regime Fit:** **Workhorse short setup of the modern 2020–2022 OWL playbook.** Instead of shorting obvious downside breakouts (`[SHORT15 p. 118]`), short weak/low-volume rallies or tight Bear Flags (`"L"` / pennants) up into overhead MAs (`sma10`, `ema20`, `sma50`, `sma200`), prior lows, or gap-down **`Windowsills`**—plus **Bear Flag Shake-Ins** where a tiny false breakout above the flag immediately reverses back inside (`[G22Q2 pp. 301, 323]`).
3. **Preconditions & Context:**
   - Stock in active downtrend or broken topping pattern (`close < sma50` or cascading `sma10 -> ema20 -> sma50 -> sma200` breakdown `[G22Q1 p. 73]`).
   - **Flag/Rally Shapes (`[SHORT15 pp. 120–121, 328–368]`):**
     - *Wedging VDU Rally:* `2–5+` days drifting up into resistance with `volume <= 0.65 * vol_avg50` (`-35%` to `-60%` `[G22Q4 p. 78, SHORT15 p. 119]`).
     - *Bear Flag / Pennant ("Walking the Plank"):* Tight horizontal/triangle pause after sharp drop (`Ascending`, `Descending`, or `Base-under-Base` flags).
     - *Bear Flag Shake-In:* Brief poke above flag top / resistance that fails back below flag top (`[G22Q2 p. 323]`).
     - *Windowsill Rally:* Dead-cat bounce up to the bottom edge of a prior gap-down falling window (`[G22Q3 p. 179, G22Q4 p. 563]`).
     - *Descending Bear Base:* `3` lower lows & lower reaction highs stepping down (`[SHORT15 p. 349]`).
4. **Exact Detection Algorithm:**
   ```python
   def detect_S4_ma_bear_flag(df, t):
       # Overhead resistance candidates: sma10 (aggressive), ema20, sma50, sma200, or recent Windowsill/flag_top
       res_levels = [("sma10", df.sma10[t]), ("ema20", df.ema20[t]),
                     ("sma50", df.sma50[t]), ("sma200", df.sma200[t]),
                     ("windowsill", nearest_gap_windowsill_above(df, t))]
       valid = []
       for name, R in res_levels:
           if pd.isna(R):
               continue
           # Proximity Rule [CANON: G22Q2 p. 108]: ideally <= 1% below/at R (max 2-3% below R; or <= 2-5% overshoot)
           near_res = (-0.03 <= (df.high[t] / R - 1.0) <= 0.03) and (df.close[t] <= R * 1.02)
           # Trigger A: VDU / Wedging rally into R [CANON: OWL24 p. 38, G22Q4 p. 78]
           vdu_rally = (df.volume[t] <= 0.65 * df.vol_avg50[t - 1]) and (df.close[t] >= df.close[t - 2])
           # Trigger B: Heavy-vol stalling / outside reversal / Bear Flag Shake-In at R [SHORT15 p. 120, G22Q2 p. 323]
           reversal_or_shakein = (df.high[t] > R and df.close[t] < R) or \
                                 (df.close_pos[t] <= 0.35 and df.high[t] >= R * 0.99 and df.volume[t] >= df.vol_avg50[t - 1])
           if near_res and (vdu_rally or reversal_or_shakein):
               valid.append((name, R, "VDU_RALLY" if vdu_rally else "SHAKEIN_REVERSAL"))
       return valid
   ```
5. **Nuances & Quality Scoring:**
   - **1% Proximity Ideal (`[G22Q2 p. 108]`):** Within `<= 1%` of `R` scores highest (`2%–3%` max).
   - **MA Overshoot Nuance (`[SHORT15 p. 143]`):** Rallies often overshoot `ema20`/`sma50` by `2%–5%` into prior congestion; confirm reversal back `< R` or use `5m 620-chart` MACD stretch/cross (`[G22Q2 p. 146]`).
   - **Inverse Weekly Supporting Action (`[SHORT15 p. 328]`):** `3` consecutive wide weekly bars closing at weekly lows inside a bear flag = strong confirmation.
   - **Cascading MA Shorting (`[G22Q1 p. 73]`):** Break of `sma10` -> short -> cover/trail -> bounce to `ema20` -> short -> bounce to `sma50` -> short.
6. **Hard Disqualifiers:** Shorting `> 3%–5%` below overhead MA (`No-Man's-Land` `[G22Q1 p. 166]`); upside Pocket Pivot firing through the MA (`[SHORT15 p. 81]`); `LUie` tight shelf holding `ema20` with `L7_VDU` long support + bull market turn (`[G20Q4 p. 430]`).
7. **Entry Execution Rules:** Short near close on `VDU` stall at `R` or intraday via `5m 620-chart` bearish MACD cross/stretch right as daily price taps `R` (`[G22Q2 p. 146]`).
8. **Initial Stop & Invalidation:** Overhead `R` (or intraday reversal high) `+ 1%` tight default (`2%–3%` porosity max `[COCKPIT13 p. 510]`). Immediate cover on upside Pocket Pivot.
9. **Trade Management / Cover Rules:** Cover at prior low `U&R` (`[SHORT15 p. 85]`), fast `10%–20%` drop ("Piggy Sense" `[G22Q1 p. 155]`), or `620` MACD stretch (`[G22Q1 p. 162]`); trail profitable swing with `ema20` (or `sma10` in waterfall drops `[TLOD10 p. 260]`).
10. **Execution Suggestion Payload:** `action = SHORT_AT_MA_RESISTANCE`, `res_level = name`, `ideal_entry_zone = [R * 0.99, R]`, `stop_px = R * (1 + porosity)`.

---

### S5. Shortable Gap-Down (`SGD`)

1. **ID & Citations:** `S5_SGD` | `[SHORT15 pp. 121, 147–149, 202–203, 210, 221–222, 238]`, `[G20Q3 p. 138]`, `[G20Q4 p. 136]`, `[G22Q2 pp. 125, 143–144]`, `[G22Q4 pp. 92, 161, 172, 198]`. *(Note: `[SHORT15]` calls this "SGU" in typo/shorthand on p. 121; `[G20]`–`[G22]` consistently distinguish **`SGD` = Shortable Gap-Down** vs **`SGU` = Shortable Gap-Up**.)*
2. **Thesis & Regime Fit:** Inverse of `BGU`. Heavy-volume earnings/news gap-down breaking key support (`sma50`, `sma200`, or pattern/neckline) on the **right side** of a developing top (`[SHORT15 p. 121]`). **Never** short an SGD late in a 3rd down-leg or after a 3-week downtrend (`[G22Q2 p. 125]`, `[SHORT15 p. 221]`).
3. **Preconditions & Context:**
   - Not already extended in a multi-week (`>= 3-week` / `15-day`) sell-off or 3rd down-leg into major base support (`[CANON: G22Q2 p. 125, G22Q4 p. 172, SHORT15 pp. 210, 221]`).
   - Gap-down breaks below `sma50`, `sma200`, or H&S neckline on heavy volume (`rvol >= 1.50x` `[ALGO PROXY]`).
4. **Exact Detection Algorithm:**
   ```python
   def detect_S5_sgd(df, t):
       if df.dollar_vol_avg50[t - 1] < 5_000_000 or df.vol_avg50[t - 1] < 1_000_000:
           return False
       # Symmetric ATR40 gap-down magnitude [ALGO PROXY matching BGU >= 0.75 * ATR40]
       gap_dn = df.close[t - 1] - df.open[t]
       gap_ok = gap_dn >= 0.75 * df.atr40[t - 1]
       vol_ok = df.volume[t] >= 1.50 * df.vol_avg50[t - 1]
       broke_support = (df.open[t] < df.sma50[t] and df.close[t - 1] >= df.sma50[t - 1]) or \
                       (df.open[t] < df.sma200[t] and df.close[t - 1] >= df.sma200[t - 1]) or \
                       (df.open[t] < prior_neckline_or_base_low(df, t - 1))
       # Exhaustion ban [CANON: G22Q2 p. 125, SHORT15 p. 221]
       not_3wk_exhausted = not in_sustained_downtrend(df, t - 1, min_days=15) and \
                           not landing_on_major_base_support_3rd_leg(df, t)
       return gap_ok and vol_ok and broke_support and not_3wk_exhausted
   ```
5. **Nuances & Quality Scoring:**
   - **Pre-Open / After-Hours Trigger (`[G20Q4 p. 136, G22Q2 p. 144]`):** Often preceded by bearish `5m 620-chart` MACD/MA cross in pre-open (`4:00 a.m. PST`).
   - **Two Intraday Stop Cases (`[CANON: SHORT15 pp. 147–149]`):**
     - *Case A (Gap lands within `~1%–2%` below `sma50`/`sma200`):* Short immediately using `MA + 1%–2%` porosity as stop.
     - *Case B (Gap lands far below MAs, e.g., `~7%+` below):* Wait patiently (`10–15+` min or `620-chart` peak) until the **intraday high (`sgd_high`)** forms, then short as close to `sgd_high` (or nearby neckline) as possible.
   - **Multi-Day SGD Resistance (`[G22Q4 p. 92, 161]`):** Weak rallies back toward `sgd_high` over subsequent `1–10` days remain prime short entries (`sgd_high` = covering guide).
6. **Hard Disqualifiers:** Already down `>= 3` weeks (`GOOG`/`WOLF` `[G22Q2 p. 125, G22Q4 p. 172]`); 3rd down-leg gap into `sma200`/base support (`GMCR`/`DDD` `[SHORT15 pp. 210, 221]`); strong early reclaim back *above* breached `sma50`/`sma200` (`L6_BFBGU` / `L9_MAUR` instead!).
7. **Entry Execution Rules:** Short early bounce near established `sgd_high` (first `10–30` min or `5m 620` turn) or at breached `sma50`/`sma200` if within `1%–2%`, OR short multi-day bounces back to `sgd_high`.
8. **Initial Stop & Invalidation:** `sgd_high` (or breached overhead MA if within `1%–2%`) `+ 1%–2%` porosity (`3%–5%` max if entered below `sgd_high`).
9. **Trade Management / Cover Rules:** Cover into fast `15%–20%+` / `40%+` panic flushes (`[SHORT15 p. 239]`) or prior base support `U&R`; trail remainder with `ema20`.
10. **Execution Suggestion Payload:** `action = SHORT_SGD_NEAR_INTRADAY_HIGH`, `sgd_high = intraday_high`, `stop_px = sgd_high * (1 + porosity)`.

---

### S6. Shortable Gap-Up (`SGU`) / Gap-Up Reversal

1. **ID & Citations:** `S6_SGU` | `[G20Q1 p. 177]`, `[G20Q4 pp. 72, 372]`, `[G22Q1 p. 154]`, `[G22Q2 pp. 115, 163]`, `[G22Q3 pp. 197, 255]`, `[G22Q4 pp. 196, 208]`, `[COCKPIT13 Ex. 27, 31]`.
2. **Thesis & Regime Fit:** Contrarian short of a gap-up (earnings, analyst upgrade, hype/rumor) occurring inside a **broken/downtrending stock** that fails to qualify as a `BGU`/`BFBGU` or slams straight into overhead resistance (`sma50`, `sma200`, `DTSS` peak, `Windowsill`, or `Century Mark`) and reverses (`[G22Q2 p. 163]`, `[G20Q4 p. 72]`).
3. **Preconditions & Context:**
   - Stock is in a broken/late-stage/bear pattern (below `sma50`/`sma200` or near left-side topping resistance) OR parabolic climax (`[COCKPIT13 Ex. 31]`).
   - Gap-up opens into overhead resistance (`sma50`, `sma200`, `ema20`, `DTSS` peak, `Century Mark`), OR gaps up on **anemic volume (`< 1.50x vol_avg50`)** failing `BGU` criteria (`[G20Q4 p. 72]`).
4. **Exact Detection Algorithm:**
   ```python
   def detect_S6_sgu(df, t):
       gap_up = df.open[t] > df.close[t - 1] * 1.015  # [ALGO PROXY >= 1.5% gap-up]
       if not gap_up:
           return False
       weak_backdrop = (df.close[t - 1] < df.sma50[t - 1]) or (df.close[t - 1] < df.sma200[t - 1]) or \
                       is_topping_or_climax(df, t - 1)
       hits_overhead_res = any(df.high[t] >= R * 0.99 and df.close[t] < R * 1.01
                               for R in get_overhead_resistances(df, t))  # ema20, sma50, sma200, dtss_peak, C_mark
       fails_bgu_or_reverses = (df.volume[t] < 1.50 * df.vol_avg50[t - 1]) or (df.close_pos[t] <= 0.35)
       # Intraday 620-chart trigger: bearish MACD cross or double-top wick failure within first 5-30m [G22Q2 p. 115, G22Q4 p. 208]
       return weak_backdrop and (hits_overhead_res or fails_bgu_or_reverses)
   ```
5. **Nuances & Quality Scoring:**
   - **360-Degree Opening Fork (`[G20Q1 p. 177, G20Q2 p. 181, G22Q3 p. 255]`):** On earnings gap-ups, watch the first `5–15` minutes: if it sets a firm opening low or clears `sma50`/`sma200` and holds, it is a `BGU`/`BFBGU`; **if it breaks below that opening low or stalls at `sma50`/`sma200` on `5m 620`**, flip to `SGU` short.
   - **Rumor-Spike SGU (`[SHORT15 p. 226]`):** Morning hype/buyout rumor spike above `sma200` reversing to close in lower half below `sma200`.
6. **Hard Disqualifiers:** Gap-up holds opening low, clears `sma50`/`sma200`, and closes near top of range on `>= 1.50x` volume (`L5_BGU`/`L6_BFBGU`).
7. **Entry Execution Rules:** Enter intraday via **`5m 620-chart`** bearish MACD cross / intraday double-top candle wicks within pre-open or first `5–30` minutes (`[G22Q2 p. 115]`, `[G22Q4 p. 208]`), or near close on reversal.
8. **Initial Stop & Invalidation:** **Intraday high of the SGU (`sgu_high`)**, overhead MA (`sma50`/`sma200`), or `Century Mark`/`DTSS` peak `+ 1%–2%` porosity (`[G22Q3 p. 197, 255]`).
9. **Trade Management / Cover Rules:** Cover partial/all at prior low `U&R`, `10%–20%` gain, or `5m 620` MACD stretch; trail `ema20`.
10. **Execution Suggestion Payload:** `action = SHORT_SGU_620_REVERSAL`, `sgu_high = intraday_high`, `stop_px = min(sgu_high, overhead_res) * (1 + porosity)`.

---

### S7. Double-Top Short-Sale (`DTSS`) / Failed Breakout Short (360-Degree Short)

1. **ID & Citations:** `S7_DTSS` | `[G20Q1 pp. 90–91]`, `[G22Q1 pp. 136, 296]`, `[G22Q2 pp. 48, 74, 301, 321]`, `[G22Q3 pp. 250, 379, 425, 446]`, `[G22Q4 pp. 169, 563]`.
2. **Thesis & Regime Fit:** **Bearish mirror of `L8_PRICE_UR` (`[G22Q2 p. 301]`)** and Morales's primary post-2015 short entry (`[G20Q1 pp. 90–91]`). In rotational/bear markets, stocks breaking out above a prior left-side peak (or `SUFB` double-bottom midpoint) exhaust buying and reverse back below that peak, trapping breakout buyers.
3. **Preconditions & Context:**
   - Meaningful prior left-side swing high / base peak `P_px` (`>= 10–120+` trading days prior; **"mini-double-top"** for `< 15` days `[G22Q4 p. 563]`).
   - Often preceded by `Doji` / `Spinning Top` churning at highs (`[G22Q2 p. 74]`) or `SUFB` straight-up-from-bottom rallies (`[G22Q1 p. 16]`).
4. **Exact Detection Algorithm:**
   ```python
   def detect_S7_dtss(df, t, swing_highs):
       # Causal meaningful prior peak P_px [G22Q3 p. 446, G22Q2 p. 321]
       for P_bar, P_px, tier in swing_highs:
           if t - P_bar < 5:
               continue
           # Poked at or above P_px today OR within past 1..3 bars, then broke/reversed BACK BELOW P_px [CANON]
           poked_above = (df.high[t] >= P_px * 0.995) or any(df.high[k] >= P_px for k in range(max(P_bar + 1, t - 3), t))
           reversed_below = (df.close[t] < P_px) and (df.high[t] >= P_px * 0.995 or df.close[t - 1] >= P_px)
           # Avoid shorting if a valid L5_BGU/L14 breakout holds strongly above P_px
           if poked_above and reversed_below and df.close_pos[t] <= 0.55:
               return True, P_px, tier
       return False, None, None
   ```
5. **Nuances & Quality Scoring:**
   - **DTSS Nuances (`[OWL_FEED 2023-07-16, 2023-09-21, 2023-11-15]`):** **No strict volume requirement** (higher is better). Fade multi-analyst upgrade gap-ups stalling within `~1%` of a recent peak with `5m 620` upper wicks; bank `4–5%` red-candle opening cushions or cover at `sma10` / `ema20` targets (`[OWL_FEED 2023-11-16]`).
   - **Exact Trigger & Flip-Point (`[CANON: G22Q3 p. 446, G22Q2 p. 321]`):** The exact trigger is the cross **back below `P_px`**, which immediately becomes the covering guide (or intraday high `< 1%` above `P_px` `[G22Q2 p. 74]`).
   - **POD Pre-Break Use (`[G22Q3 p. 343]`):** Allows shorting right at the left-side peak of a deep cup *before* `ema20` breaks.
   - **Intraday 620 DTSS (`[G22Q4 p. 208]`):** Identical logic applies on `5m` chart highs at daily resistance.
6. **Hard Disqualifiers:** Clean high-volume hold/close well above `P_px` (`L14`/`L5_BGU`); strong `BULL_TREND` leader breaking out on `>= 1.50x` volume without reversing.
7. **Entry Execution Rules:** Short intraday as price reverses back **below `P_px`** (using `P_px` or `5m 620` cross) or near close if `close[t] < P_px` within `1%–2%` of `P_px`.
8. **Initial Stop & Invalidation:** **`P_px`** (or `DTSS` intraday high if `< 1%` higher) **`+ 1%` porosity** (`2%–3%` max `[G22Q2 p. 74]`). **360-Degree Flip:** If price immediately re-breaks cleanly above `P_px`, cover (and optionally flip long if bull breakout confirms).
9. **Trade Management / Cover Rules:** Cover partial/all at `ema20`/`sma50` support or prior low `U&R`; if `ema20`/`sma50` breaks, trail `ema20` for full intermediate short campaign.
10. **Execution Suggestion Payload:** `action = SHORT_STOP_BELOW_PEAK`, `trigger_px = P_px - 0.01`, `stop_px = P_px * (1 + porosity)`, `flip_long_on_reclaim = True`.

---

### S8. Livermore Century Mark Rule (Short / Reverse Century Mark)

1. **ID & Citations:** `S8_CENTURY_MARK_SHORT` | `[SHORT15 pp. 114–116, 175–178]`, `[G20Q1 p. 215]`, `[G20Q2 p. 428]`, `[G20Q3 p. 82]`, `[G20Q4 p. 505]`, `[G22Q3 pp. 249, 268]`, `[G22Q4 p. 309]`.
2. **Thesis & Regime Fit:** Inverse of `L13`. When a stock tests a major `$100` multiple (`$100, $200, ..., $1,000`) for the first time (especially out of an `LSFB` or `POD`) and either **stalls/reverses right at it** or **fails back below a recently cleared Century Mark**, momentum breaks violently downward (`-40% to -50%+` `[SHORT15 pp. 175–178]`).
3. **Preconditions & Context:** Stock testing or recently clearing a Century Mark `C = k * 100` (`k >= 1`) in a late-stage run, `LSFB`, `POD`, or weak market (`[SHORT15 p. 114]`, `[G22Q4 p. 309]`).
4. **Exact Detection Algorithm:**
   ```python
   def detect_S8_century_mark_short(df, t):
       for C in [100 * k for k in range(1, int(df.high[t] // 100) + 2)]:
           # Case 1: Stalled/reversed right at/just above or below C (e.g. 100.39 -> 98.04) [G22Q4 p. 169, G20Q3 p. 82]
           stall_at_C = (C * 0.99 <= df.high[t] <= C * 1.03) and (df.close[t] < C) and (df.close_pos[t] <= 0.40)
           # Case 2: Cleared C within past 1..10 bars and now fails back < C [G20Q1 p. 215, SHORT15 p. 114]
           recent_clear_fail = any(df.close[k] > C for k in range(max(0, t - 10), t)) and (df.close[t] < C)
           if stall_at_C or recent_clear_fail:
               return True, C
       return False, None
   ```
5. **Nuances & Quality Scoring:**
   - **Secondary `sma10` Trigger (`[G22Q3 p. 249, 268]`):** If a stock stalls below `C`, a break of `sma10` provides an aggressive secondary short confirmation.
   - **360-Degree Re-Entry (`[G20Q3 p. 10, G22Q3 p. 249]`):** If stopped out above `C`, immediately flip long (`L13`) using `C` as selling guide.
6. **Hard Disqualifiers:** Holding above `C` cleanly; upside Pocket Pivot firing back through `C` (`[SHORT15 p. 81]`).
7. **Entry Execution Rules:** Short as price drops back below `C` (`C - 0.01`) within `1%–2%` below `C`.
8. **Initial Stop & Invalidation:** **`C`** `+ 1%` porosity (`stop_px = C * 1.01`).
9. **Trade Management / Cover Rules:** Cover at `sma50`/`sma200`/prior low `U&R` or `15%–30%` target; trail `ema20`.
10. **Execution Suggestion Payload:** `action = SHORT_CENTURY_MARK_REVERSE`, `century_level = C`, `stop_px = C * 1.01`, `flip_long_on_reclaim = True`.

---

### S9. Parabolic / Climax / "Exploding Rocket Stock" Short

1. **ID & Citations:** `S9_ROCKET_CLIMAX_SHORT` | `[TLOD10 pp. 281–285]`, `[COCKPIT13 pp. 138–139, 389]`, `[SHORT15 pp. 168, 172]`.
2. **Thesis & Regime Fit:** Specialized quantitative climax short (`95.7%` historical profitability, `84.2%` falling `>= 50%` from peak in 1991–2008 backtest `[TLOD10 pp. 282–283]`). Targets stocks going **exponentially vertical** (`>= 4.5x` in `<= 4 weeks`) that suffer inevitable gravity collapse once buying exhausts. Works in **any** market regime because parabolic exhaustion is self-contained.
3. **Preconditions & Context:**
   - **High-Volume Launch Point:** Breakout on `> 2.0x` normal average daily volume (`vol_avg50`).
   - **Launch Point Reset Rule (`[CANON: TLOD10 p. 283]`):** If the stock pauses/consolidates constructively sideways for **`> 2 weeks` (`> 10` trading days)** after launching, the launch point price **resets** to the high of that new consolidation.
   - **Velocity Gate (`[CANON: TLOD10 pp. 281–283]`):** Advances **`>= 4.5x` (`+350%`+, i.e. `high / launch_px >= 4.5`) in `<= 4 weeks` (`<= 20` trading days)**. *(Taking `> 4` weeks does NOT qualify.)*
   - *(Note on Climax Stalling Variant `[COCKPIT13 p. 138, Ex. 31 p. 389]`:* Multi-month parabolic runs printing an **8+ consecutive up-day / 16-of-18 up-day** climax gap closing mid-bar on **highest volume in stock history** also signal immediate long exit / tactical climax short.)*
4. **Exact Detection Algorithm:**
   ```python
   def detect_S9_rocket_short(df, t):
       # Find most recent valid launch_px (breakout > 2.0x vol_avg50, reset after any >10-day sideways base) [TLOD10 p. 283]
       launch_bar, launch_px = find_active_rocket_launch(df, t)
       if launch_bar is None or (t - launch_bar) > 22:
           return False
       peak_bar = int(df.high[launch_bar : t + 1].idxmax())
       peak_px = df.high[peak_bar]
       # Gate: >= 4.5x within <= 20 trading days of launch [CANON: TLOD10 pp. 281-283]
       if (peak_bar - launch_bar) > 20 or (peak_px / launch_px) < 4.5:
           return False
       # Entry Trigger [CANON: TLOD10 p. 284]:
       # Find first down-close day (or climax reversal day) off peak_bar; short when price breaks below that day's low!
       first_down_bar = find_first_down_day_after(df, peak_bar, t)
       if first_down_bar is not None and t > first_down_bar:
           ref_low = df.low[first_down_bar]
           if df.low[t] < ref_low and df.close[t - 1] >= ref_low:
               return True, {"peak_px": peak_px, "ref_low": ref_low, "multiple": peak_px / launch_px}
       return False
   ```
5. **Nuances & Quality Scoring:** **`>= 6.5x`** moves had **`94.8%–98.5%`** probability of falling `>= 50%` from peak (`[TLOD10 p. 283]`). Major practical constraint: **share borrow** is available on only `~50%` of qualifying setups (`[TLOD10 p. 283]`).
6. **Hard Disqualifiers:** Move took `> 4 weeks` from last `> 2-week` reset (`[TLOD10 p. 283]`); unborrowable shares / extreme illiquidity; stock hasn't broken the 1st down-day's intraday low yet (`[TLOD10 p. 284]`).
7. **Entry Execution Rules:** Enter short-stop order at `ref_low - 0.01` (`first down-day's intraday low` off the peak `[TLOD10 p. 284]`). **Size smaller** than normal because stop distance to `peak_px` can be wide (`15.8%` of backtested rockets moved `> 17%` adversely before collapsing `[TLOD10 p. 285]`).
8. **Initial Stop & Invalidation:** **Hard stop = `peak_px` (absolute high of the pattern)** (`[TLOD10 p. 282]`—only `4.3%` hit this stop in backtest).
9. **Trade Management / Cover Rules:** Pyramid on lower breaks on the way down; **safest cover = `100%` (or `50%` minimum) at `-50%` from `peak_px` (`peak_px * 0.50`)**, where violent dead-cat rebounds routinely erupt (`[TLOD10 p. 282]`).
10. **Execution Suggestion Payload:** `action = SHORT_STOP_ROCKET_REVERSAL`, `trigger_px = ref_low - 0.01`, `stop_px = peak_px`, `cover_target_50pct = peak_px * 0.50`, `size_scale = "SMALL_WIDE_STOP"`.

---

### S10. Blanket Proxy Short (`SQQQ`, `SOXS`, `UVXY`) & Flameout IPO / Rumor-Spike Shorts

1. **ID & Citations:** `S10_PROXY_ETF_AND_SPECIAL` | `[G20Q1 p. 179]`, `[G22Q1 pp. 20, 262, 265]`, `[G22Q2 pp. 303, 317, 399, 419]`, `[G22Q4 p. 356]`, `[SHORT15 pp. 226, 347, 352, 372]`, `[OWL_FEED 2024-03-18, 2024-11-18, 2024-11-25, 2026-09-23, 2026-10-13]`.
2. **Thesis & Regime Fit:**
   - **Blanket Group / Index Proxy Short (`SQQQ`, `SOXS`, `TZA`, `SPXU`, `PSQ`, `UVXY`):** When Big-Stock NASDAQ (`QQQ`), Russell 2000 (`IWM`/`TZA`), S&P 500 (`SPY`/`SPXU`), or Semis (`SMH`/`SOXS`) hit daily resistance synchronously in `BEAR_WAVE`/`CHOPPY` regimes—or when single-stock borrows are scarce—go **long inverse ETFs** timed directly via the **5-minute `620-chart`** (`[G22Q2 pp. 303, 399; OWL_FEED 2024-03-18]`).
   - **VIX-Low Rotation to `UVXY` (`[OWL_FEED 2026-10-13 Crash Ready]`):** When eyeing a larger crash cascade and **`VIX` sits near lows (`~15`)**, scale back aggressive `SOXS` size and rotate a smaller stake into `UVXY`, which accelerates faster on fear spikes.
   - **Flameout IPO & Rumor-Spike Shorts (`[SHORT15 pp. 226, 347, 352, 372]`):** Recent IPOs running sharply for `8–13` weeks then breaking `ema20`/`sma50` back toward IPO price, or morning buyout/news rumor spikes inside broken tops that reverse below `sma200`/`sma50`.
3. **Preconditions & Context (`Proxy ETF`):**
   - Daily charts of `QQQ`/`IXIC` (for `SQQQ`/`PSQ`) or `SMH` (for `SOXS`) and their top components are hitting overhead `sma10`/`ema20`/`sma50`/`sma200` resistance or reversing from `DTSS`/`SGU` (`[G22Q1 p. 262]`, `[G22Q2 p. 303]`).
4. **Exact Detection Algorithm (`Proxy ETF 620 Long`):**
   ```python
   def detect_S10_proxy_etf_620(daily_qqq, daily_smh, bar_5m_sqqq, bar_5m_soxs, k):
       signals = []
       for proxy_sym, bench_df, bar_5m in [("SQQQ", daily_qqq, bar_5m_sqqq), ("SOXS", daily_smh, bar_5m_soxs)]:
           bench_at_res = is_at_overhead_ma_or_dtss_res(bench_df)  # [CANON: G22Q2 p. 303]
           macd_cross_up = (bar_5m.macd_line[k] > bar_5m.macd_signal[k]) and \
                           (bar_5m.macd_line[k - 1] <= bar_5m.macd_signal[k - 1])
           if bench_at_res and macd_cross_up:
               signals.append((proxy_sym, bar_5m.close[k], bar_5m.low[k]))
       return signals
   ```
5. **Nuances & Quality Scoring:**
   - **Max `$0.10` Probe Risk (`[CANON: G20Q1 p. 179]`):** On `SQQQ` probes, Morales explicitly caps initial risk at **`<= $0.10/share`** on a failed bullish MACD cross—re-probing if another cross fires at tighter index resistance.
   - **Buyout/News Rumor Short (`[SHORT15 p. 226]`):** Morning spike above `sma200` on unconfirmed rumor that stalls and closes in lower half below `sma200` -> short with `sma200` as hard stop.
6. **Hard Disqualifiers:** `QQQ`/`SMH` clearing overhead resistance cleanly on heavy volume (`L5_BGU`/`L1_PP`); holding 3x inverse ETFs passively across multi-week sideways chop (volatility decay).
7. **Entry Execution Rules:** Buy `SQQQ`/`SOXS`/`TZA`/`SPXU`/`PSQ` immediately on the `5m 620` bullish MACD cross when `QQQ`/`SMH`/`IWM` rejects resistance (`[G22Q2 p. 399]`). **Do NOT pyramid 3x leveraged index ETFs**—size full at the first optimal entry (`[OWL_FEED 2024-11-25]`). Key off `SMH`/`SOXX` daily MAs (e.g., `6` straight down days into `sma50` = oversold cover alert `[OWL_FEED 2026-10-13]`).
8. **Initial Stop & Invalidation:** **`$0.10` probe stop** (`[G20Q1 p. 179]`), or `entry_px` once safely in profit (`[OWL_FEED 2024-11-18, 2024-11-25]`), or `ema20_5m`.
9. **Trade Management / Cover Rules:** Hold Leg 1 through minor `ema20_5m` leakage unless it returns to `entry_px` (`[OWL_FEED 2024-11-25]`), OR bag partial/full profits on `~8%–12%` vertical `ema6_5m` thrust when orange MACD bends (`[OWL_FEED 2026-07-24]`), re-entering if `ema20_5m` shakes out *without* `ema6_5m < ema20_5m` + MACD stretch & cross (`[OWL_FEED 2026-09-23]`). In up-open/down-close chop, exit/trim near close and re-enter pre-open next morning (`[OWL_FEED 2023-08-17]`).
10. **Execution Suggestion Payload:** `action = BUY_INVERSE_ETF_620_PROBE`, `proxy = "SQQQ" | "SOXS"`, `bench_res = bench_resistance`, `stop_px = entry_px - 0.10`.

---

## Section 5 — Unified State Machines, Confluence Matrix & Python/JSON Implementation Contract

### 5.1 Deterministic Trade Lifecycle State Machines

#### A. Long Position Lifecycle State Machine
```
[IDLE]
  │  (Trigger: L1..L14 passes Regime & Earnings Gate)
  ▼
[ENTRY_PENDING / ENTERED]
  │  Initial Stop = Anchor * (1 - porosity) [0%..3%]
  │  Hard Loss Cap = min(stop_px, entry * (1 - max_loss_cap))  # 3-5% OWL / 7-8% O'Neil
  │  7-Week Clock = 0 (if BGU / BFBGU / Base PP / Breakout; else inherit)
  │
  ├──(Hit stop_px or >15% gap-down open)──────────────────────────► [STOPPED_OUT]
  │     └── If CHOPPY/BEAR + Flip-Point breached ──► [360_FLIP_SHORT_CANDIDATE]
  │     └── If same U&R/MAU&R/BFPP re-triggers ───► [RE_ENTRY_ELIGIBLE]
  │
  ├──(Stagnant 1-2 wks in BULL or Earnings <=1d w/o cushion)──────► [ROTATE_OR_TRIM_EXIT]
  │
  ├──(BFPP/U&R in BEAR/RECOVERY hits overhead sma50/sma200/Windowsill)► [PARTIAL_TRIM_50PCT]
  │
  └──(Uptrend Advances: Seven-Week Clock increments)──────────────► [TRAILING_TREND]
        ├── If BGU/Breakout (+20% in <=3w on >=5-6w proper base) ──► [8_WEEK_HOLD]
        ├── If Mandatory 50-DMA Override OR 10-DMA violated <35d ──► [TRAIL_SMA50 (or EMA20 OWL)]
        ├── Else if days_without_10dma_violation >= 35 ────────────► [TRAIL_SMA10 (50-100% exit)]
        └── Add/Pyramid on valid L2_CPP / L3_5D_PP / L7_VDU / L5_BGU (never avg down)
              └──(2-Step MA Violation OR Climax Reversal)─────────► [CLOSED_PROFIT]
```

#### B. Short Position Lifecycle State Machine
```
[SHORT_WATCHLIST]  (Former leader >= 6-12w post-peak or broken base; ADV >= 1M-2M+)
  │  (Trigger: S1..S10 passes No-Man's-Land, 3rd-Leg Exhaustion & Earnings Gate)
  ▼
[SHORT_ACTIVE]
  │  Initial Stop = min(entry * (1 + 0.03..0.05), res_anchor * (1 + porosity))
  │  Size Cap = (0.01 * Account_Equity) / stop_distance_pct
  │  Optional Reverse-Layering: 1/3 @ +3%, 1/3 @ +5%, 1/3 @ +7%
  │
  ├──(Upside Pocket Pivot fires OR Hit stop_px)───────────────────► [COVERED_STOP]
  │     └── If Flip-Point reclaimed cleanly ──────► [360_FLIP_LONG_CANDIDATE]
  │
  ├──(Undercuts prior low / sma200 / base top OR -50% rocket drop)► [COVER_UR_OR_PARTIAL]
  │     └── Wait for dead-cat VDU bounce to ema20/sma50 ──────────► [CAMPAIGN_RESHORT]
  │
  ├──(Fast 10-20% Bear / 15-30% Full Bear profit OR 620 MACD Stretch)► [COVER_TARGET]
  │
  └──(Orderly Downtrend: Price obeys ema20 [or sma10 waterfall])──► [TRAIL_EMA20_INVERSE_VIOLATION]
        └──(2-Step Close Above + Break Day-1 High)────────────────► [CLOSED_PROFIT]
```

---

### 5.2 Confluence & Priority Resolution Rules

When a symbol triggers multiple OWL signals on the same bar `t` (or within `1–3` days):

1. **Same-Bar Long Stacking (Do Not Double-Enter; Upgrade Size & Anchor):**
   - **Rule:** Never stack multiple independent `100%` positions from simultaneous same-bar signals (`L8_PRICE_UR` + `L9_MAUR` + `L4_BFPP`). Emit **one** consolidated `ExecutionSuggestion` listing all firing signal IDs in `confluence_tags`, taking the **tightest logical stop** (or highest cleared MA if `BFPP`/`MAU&R` clears `ema20` above `sma10` `[OWL24 p. 62]`) and boosting conviction score.
   - **Canonical High-Conviction Sequences:**
     - `L3_5D_PP Cluster` + `L7_VDU` -> `L1_PP` / `L14_BASE_BREAKOUT` (Standard Bull).
     - `L8_PRICE_UR` / `L9_MAUR` + `L7_VDU` -> `L4_BFPP` / `L6_BFBGU` (Ugly Duckling Turn).
     - `L1_PP` -> `L5_BGU` within `1–5` days (Precursor clue `[COCKPIT13 p. 205]`).
2. **Long vs. Short Conflict Resolution on the Same Bar:**
   - If `L5_BGU` or `L1_PP` triggers cleanly and closes `>= 0.50` range above resistance -> **Long wins** (`Mandatory Pocket Pivot Cover Rule` forces any conflicting short to cover `[SHORT15 p. 81]`).
   - If bar gaps up (`S6_SGU`) or breaks out (`S7_DTSS`) and reverses to close `< resistance` in lower half (`close_pos <= 0.40`), OR a `U&R` coincides with an `S5_SGD` ("U&R Happiness" trap `[G22Q4 p. 92]`) -> **Short wins / Long suppressed**.
3. **Priority Ranking Formula (`[ALGO PROXY]` for Scanner Sorting):**
   - Rank setups dynamically by **Regime Fit** (`2.0` if ideal for current `MarketRegime`, `0.5` if counter-regime) + **Anchor Proximity Tightness** (`1 / max(stop_distance_pct, 0.01)`) + **Confluence Count** (`+1.0` per corroborating signal: e.g. `VDU`, `Index_Sync_UR`, `Group_Sympathy`, `Weekly_Confirm`).

---

### 5.3 Standardized Machine-Readable Parameter Config (`[CANON]` vs `[ALGO PROXY]`)

```yaml
morales_owl_config:
  moving_averages:
    ema3_len: 3                       # [CANON] 3-day EMA (steep sprints & <10d IPOs, OWL_FEED 2026-12-02)
    ema6_len: 6                       # [CANON] 6-day EMA (steep sprints & <10d IPOs, OWL_FEED 2025-08-12)
    sma10_len: 10                     # [CANON] 10-day SMA (not EMA)
    ema20_len: 20                     # [CANON] 20-day EMA ("20-dema" / "20-day line" 2020-2026)
    sma50_len: 50                     # [CANON] 50-day SMA (10-week SMA)
    ema65_len: 65                     # [CANON] 65-day EMA (secondary support below 50-dma)
    sma200_len: 200                   # [CANON] 200-day SMA (40-week SMA)
    legacy_sma20_for_short15: false   # [CANON] true only when reproducing 2015 Short-Selling book
    intraday_620_ema_fast: 6          # [CANON] 5-min 6-period EMA
    intraday_620_ema_slow: 20         # [CANON] 5-min 20-period EMA
    intraday_620_macd: [6, 20, 9]     # [CANON] 620-chart MACD (6,20,C,9) or (6,20,C,10) incl. ext-hours
    intraday_620_dt_confirm_pct: 0.002 # [CANON] ~0.2% turn confirmation off intraday DT touch (2023-08-06)

  liquidity_and_risk:
    long_min_vol_avg50: 350000        # [CANON] 350k-500k minimum shares/day (TLOD10 p. 111)
    bgu_min_dollar_vol50: 5000000     # [CANON] $5M/day min dollar vol (TLOD10 p. 217)
    long_min_price: 10.0              # [CANON] Avoid penny stocks < $10 (COCKPIT13 p. 503)
    short_min_vol_avg50: 1000000      # [CANON] 1M-2M min shares/day; 2M-5M+ preferred (SHORT15 p. 80)
    short_thin_adv_cap: 0.005         # [CANON] <= 0.5% ADV if < 1M shares/day
    short_max_equity_risk: 0.01       # [CANON] Max 1.0% account equity risk per short trade (SHORT15 p. 83)
    porosity_zero: 0.00               # [CANON] Defective/extended BGU or strong-mkt BGU retrace
    porosity_tight_default: 0.01      # [CANON] Morales default tight porosity (OWL24 p. 105)
    porosity_standard_bgu: 0.02       # [CANON] Standard BGU porosity (COCKPIT13 p. 491)
    porosity_max_small_size: 0.03     # [CANON] Max porosity paired with smaller size (OWL24 p. 106)
    owl_max_stop_loss_pct: 0.05       # [CANON] Modern OWL 3-5% max loss cap (OWL24 p. 51)
    oneil_hard_stop_cap_pct: 0.08     # [CANON] Legacy 7-8% (10% volatile) ceiling (TLOD10 p. 239)
    gap_down_open_dump_pct: 0.15      # [CANON] > 15% gap-down mandatory open dump (COCKPIT13 p. 495)

  pocket_pivots:
    pp_lookback_days: 10              # [CANON] Standard 10 trading days
    pp_choppy_lookback_days: 15       # [CANON] Expanded 11-15 days for choppy volume
    pp_five_day_lookback: 5           # [CANON] 5-Day PP lookback
    down_day_rule: "close < prev_close" # [ALGO PROXY] Strict negative close-to-close
    pp_min_close_pos: 0.50            # [CANON] Upper half of daily range (0.40 if tight)
    pp_max_ma_extension_pct: 0.015    # [ALGO PROXY] Max eff_low distance above sma10/ema20/sma50
    pp_max_chase_pct: 0.03            # [CANON] < 3% chase tolerance (COCKPIT13 p. 486)
    pp_stagnation_days: 10            # [CANON] 1-2 weeks time-stop rotation in bull (COCKPIT13 p. 482)
    pp_max_ext_above_200dma: 0.80     # [CANON] >= 80% above 200-dma elevated risk flag (COCKPIT13 p. 499)

  buyable_gap_ups:
    atr_window: 40                    # [CANON] 40-day ATR
    min_gap_atr_mult: 0.75            # [CANON] Gap >= 0.75 * ATR40
    min_vol_avg50_mult: 1.50          # [CANON] Strict >= 1.50 * vol_avg50 (1.48x rejected)
    min_close_pos: 0.35               # [ALGO PROXY] Reject closing near intraday low

  voodoo_and_ur:
    vdu_max_rvol: 0.65                # [CANON] Theoretical -35% below 50d avg vol threshold (2025-10-04)
    vdu_ma_proximity_pct: 0.015       # [ALGO PROXY] Within 1.5% of supporting MA
    ur_min_anchor_flag_days: 10       # [CANON] >= 2-3 wk flag low min; reject 1-2d dips (2023-08-24)
    ur_max_undercut_depth_pct: 0.20   # [CANON] >20% drop below prior low invalidates U&R (2024-01-29)
    maur_max_days_under_ma: 5         # [CANON] Quick 1-2d shakeout feel; reject multi-wk downtrend (2024-01-28)
    ur_slow_motion_window: 5          # [ALGO PROXY] Max bars under low/MA for slow-motion U&R/MAU&R
    hlf_min_depth_pct: 0.25           # [CANON] Flag > 25% deep = HLF (High, Loose Flag), not HTF (2026-07-24)
    ledge_min_days: 10                # [CANON] Bear flag >= 2 weeks = Ledge (Glossary)
    century_mark_step: 100            # [CANON] $100 multiples ($100, $200, ..., $1,000+)
    century_mark_buy_range: 0.02      # [CANON] ~2% buy range above Century Mark

  seven_week_and_earnings:
    seven_week_trading_days: 35       # [CANON] 7 weeks = 35 trading days
    seven_week_reset_base_days: 15    # [CANON] >= 3 weeks sideways basing resets clock
    seven_week_mkt_cap_override: 5.0e9 # [CANON] > $5B market cap -> always use 50-dma
    eight_week_gain_pct: 0.20         # [CANON] +20% in <= 15 trading days from proper base
    earnings_deemphasize_dte: 10      # [ALGO PROXY] ~1-2 weeks pre-earnings hit-and-run window
    earnings_min_cushion_bull: 0.10   # [ALGO PROXY] Min profit cushion to hold across earnings

  short_setups:
    short_ideal_ma_dist_pct: 0.01     # [CANON] <= 1% ideal (2-3% max) from overhead MA
    short_default_stop_pct: [0.03, 0.05] # [CANON] 3% on heavy vol, 5% max standard
    pod_min_cup_depth_pct: 0.45       # [CANON] >= 45.5-50%+ depth + mandatory ema20 break
    rocket_min_mult: 4.5              # [CANON] >= 4.5x from >2x vol launch in <= 20 trading days
    rocket_reset_pause_days: 10       # [CANON] > 2 weeks tight pause resets launch point
    rocket_cover_target_pct: 0.50     # [CANON] Cover 50-100% at -50% off pattern peak
    proxy_sqqq_max_probe_risk: 0.10   # [CANON] Max $0.10/share risk on SQQQ 620 probes
```

---

### 5.4 Exact Python Dataclass / JSON Implementation Contract

Downstream scanner scripts (`detect_*`) and live execution-suggestion engines should emit objects conforming strictly to the schema below:

```python
from dataclasses import dataclass, field
from typing import Literal, Optional

Side = Literal["LONG", "SHORT"]
Regime = Literal["BULL_TREND", "RECOVERY_TURN", "CHOPPY_ROTATION", "BEAR_WAVE_1_2", "BEAR_WAVE_3_4_WASH"]
SetupID = Literal[
    "L1_STANDARD_PP", "L2_CONTINUATION_PP", "L3_FIVE_DAY_PP", "L4_BFPP",
    "L5_BGU", "L6_BFBGU", "L7_VDU_PULLBACK", "L8_PRICE_UR", "L9_MAUR",
    "L10_ROUNDABOUT", "L11_LUIE_UGLY_DUCKLING", "L12_WYCKOFF_RETEST",
    "L13_CENTURY_MARK_LONG", "L14_BASE_BREAKOUT", "L15_GUPP",
    "S1_HS_TOP", "S2_LSFB", "S3_POD", "S4_MA_BEAR_FLAG", "S5_SGD",
    "S6_SGU", "S7_DTSS", "S8_CENTURY_MARK_SHORT", "S9_ROCKET_CLIMAX_SHORT",
    "S10_PROXY_ETF_AND_SPECIAL",
]

@dataclass(frozen=True)
class SetupSignal:
    symbol: str
    date: str                         # YYYY-MM-DD (or ISO timestamp for 5m 620 signals)
    timeframe: Literal["1D", "5m"]
    setup_id: SetupID
    side: Side
    regime: Regime
    trigger_price: float              # Exact pivot / MA / prior-low / prior-peak / BGU-low reference
    anchor_name: str                  # e.g. "sma10", "ema20", "sma50", "bgu_low", "prior_low_2022-10-13"
    anchor_price: float
    quality_score: float              # 0..100 composite score (regime fit + tightness + confluence)
    confluence_tags: list[str]        # e.g. ["VDU", "MAU&R_sma50", "INDEX_SYNC_UR"]
    disqualifier_warnings: list[str]  # Soft cautions (e.g. ["CHOPPY_MKT", "PRIOR_GAP_DOWN", "DTE_7"])
    earnings_mode: Literal["NORMAL", "HIT_AND_RUN_ONLY", "POST_EARNINGS_HV_WATCH"]
    is_valid: bool

@dataclass(frozen=True)
class ExecutionSuggestion:
    signal: SetupSignal
    action: str                       # e.g. "BUY_NEAR_CLOSE", "BUY_STOP_AT_PRIOR_LOW", "SHORT_AT_MA_RESISTANCE"
    entry_zone: tuple[float, float]   # [min_px, max_px] respecting 2-3% chase / 1% MA proximity
    recommended_porosity_pct: float   # 0.00, 0.01, 0.02, or 0.03
    initial_stop_price: float         # anchor_price * (1 - porosity) [LONG] or * (1 + porosity) [SHORT]
    max_equity_position_pct: float    # Respecting 1% short equity risk / regime scale / <5% ADV cap
    trailing_guide: str               # e.g. "7W_RULE_SMA50", "7W_RULE_SMA10", "EMA20_INVERSE", "620_EMA6_20"
    seven_week_clock_action: Literal["RESET", "NO_RESET", "NA"]
    flip_point_price: Optional[float] # 360-degree flip level (if applicable)
    overhead_targets: list[float]     # e.g. [sma50, sma200, windowsill] for BFPP/bear U&Rs or [-20%, prior_low] for shorts
    rationale: str                    # Concise rule-cited explanation for UI / trader blotter

@dataclass(frozen=True)
class PositionAction:
    symbol: str
    timestamp: str
    current_side: Side
    action: Literal[
        "HOLD", "PYRAMID_ADD", "TRIM_50PCT", "EXIT_ALL",
        "FLIP_360_SHORT", "FLIP_360_LONG", "SWITCH_7W_TO_10DMA", "SWITCH_7W_TO_50DMA"
    ]
    reason_code: str                  # e.g. "MA_VIOLATION_SMA50", "MANDATORY_PP_COVER", "GAP_DOWN_GT15PCT", "EARNINGS_NO_CUSHION"
    stop_updated_to: Optional[float]
    notes: str = field(default="")
```
