# Multi-Scale Volatility Contraction Classification & Ranking Study (Liquid $100M+ Universe)

Mode: STUDY · Filed: 2026-12-02 · Status: approved

## Hypothesis
Across US non-ETF equities with >= $100M/day average dollar volume (2017–2026), a strictly causal, self-normalized 5-pillar geometric contraction score (combining micro-bar lock-up, range-based volatility compression ratios, continuous TTM squeezes, ATR-normalized MA ribbon bunching, causal swing-pivot convergence, fractal choppiness, and volume dry-up) ranks genuinely coiled charts ahead of explosive forward expansion (up or down) with materially higher precision and Rank IC out-of-sample (2023–2026) than both the liquid universe baseline and the repository's existing standalone detectors (`dc_contractions.py` and `lbr/lbr_shannon_engine.py`).

## Scope & Design Principles
- **Pure chart contraction & list-sorting study — ZERO trade simulation.** No entry stops, exit stops, slippage, or R-multiple trade rules are simulated, preventing arbitrary execution assumptions from confounding contraction quality.
- **Direction-agnostic primary evaluation:** Expansion is measured both upward and downward (`max(up_excursion, down_excursion)`), with directional splits (`Close > SMA50` vs. `Close < SMA50`, and Trend-Aligned Leaders) reported as diagnostics for downstream scanners/watchlists.
- **Strictly causal:** Every indicator, rolling percentile, and swing pivot computed at bar `t` uses only data `<= t` (`confirm_bar <= t`). Final unconfirmed right-edge tightness is tracked explicitly via live-bar ratios without lookahead.

## Measurement

### 1. Universe, Slices & Date Range
- **Base Universe:** Non-ETF stocks (`is_etf == False`) with `dvol_m >= 100.0` (20-day mean dollar volume >= $100M/day from `data/rs_history/rs_<YEAR>.parquet`, computed in `build_rs_history.py`).
- **Date Range:** Full calendar years **2017-01-01 to 2026-12-01** (~1.37M non-ETF liquid symbol-days across ~1,750 unique symbols; 2016 partial year excluded from scoring, used only as lookback warm-up).
- **Chronological Split:**
  - **In-Sample / Discovery & Calibration (IS):** `2017-01-01` to `2022-12-31`
  - **Out-of-Sample Holdout (OOS):** `2023-01-01` to `2026-12-01` (frozen thresholds/weights from IS; zero tuning on OOS)
- **Reporting Slices:**
  1. **Primary Control Slice:** Unfiltered `$100M+` non-ETF universe (direction-agnostic up/down expansion).
  2. **Primary Tradable Long Slice:** Trend-aligned longs (`Close > SMA50`, `dist_52w_high >= -25%`, `rs_score >= 70`).
  3. **Regime Splits:** `SPY > EMA20` (bull/risk-on) vs. `SPY < SMA50` (bear/chop), plus `Close > SMA50` vs. `Close < SMA50` up/down directional breakout skew.
  4. **Explicit Ablation (Velocity & Anti-Buyout-Pin Gate):** Measure full lift with vs. without excluding low-velocity/cash-pinned stocks (`ADR_60% >= 2.5%` and NOT (`10d_range% < 1.5%` & `ATR14% < 0.8%`)).

### 2. Canonical Volatility Primitives & 7 Contraction Families Tested
Standardized canonical primitives (resolving current repo SMA-vs-Wilder ATR and 4-variant ADR inconsistencies):
- `ATR14` / `ATR20`: Wilder's RMA of True Range.
- `ADR20_abs`: `SMA_20(High - Low)`; `ADR20_pct`: `SMA_20((High - Low) / Close) * 100`; `ADR60_pct`: 60-day baseline velocity.

**Individual Families (evaluated standalone and inside the 5-pillar composite):**
1. **Family 1 — Micro-Bar & Close Lock-Up:** Inside Bar (`ID`), double Inside Bar (`II`), `NR4`, `NR7`, `ID/NR4`, `ID/NR7`, 3-Bar Triangle (`3BT`), 3-bar clump `(max H_3 - min L_3) / ATR14`, Marubozu disqualifier, 3d/5d tight close cluster `(max C - min C) / ADR20_abs`, and body/wick lock-up (`sigma_CC / sigma_Parkinson`).
2. **Family 2 — Range-Based Realized Volatility Ratios:** `VCR` (Volatility Compression Ratio) using `YZ` (Yang-Zhang drift+gap-robust estimator, `YZ_5 / YZ_60`), `RS-Vol` (Rogers-Satchell drift-independent intraday estimator, `RS_5 / RS_60`, plus overnight-vs-intraday split), `ATR_5 / ATR_20`, `ADR_5 / ADR_20`, rolling 126d/252d `VPR` (self-normalized Volatility Percentile Rank), and `VoV` (`Std_10(ln TR)` smoothness).
3. **Family 3 — Channel & Envelope Squeezes:** 125d Bollinger BandWidth percentile, continuous TTM `SqueezeRatio = (2.0 * Std_20(C)) / (1.5 * ATR_20)` + `bars_in_squeeze` maturity curve (wide `<= 1.33`, normal `<= 1.00`, tight `<= 0.67`), `BB_w / ADR_20` pinch, and Donchian width ratio (`DW_10 / DW_60`).
4. **Family 4 — MA Ribbon Bunching & Catch-Up:** Tactical ribbon (`EMA 8, 12, 16, 21`) & macro ribbon (`EMA 10, 20, SMA 50`) `RibbonSpread_ATR = (max - min) / ATR20`, `RibbonCV = std / mean`, 5-day convergence velocity (`Delta Spread < 0`), and price-to-EMA20 catch-up distance `(C - EMA20) / ATR20`.
5. **Family 5 — Causal Swing-Pivot Contraction (Head-to-Head Benchmark):**
   - **Track 5A (`dc_contractions.py` + live edge):** Causal `1.2x ATR14` DC (Directional Change) pivots upgraded with live developing right-edge ratio (`live_range / last_confirmed_swing`), progressive VCP depth decay (`d_1 > d_2 > d_k`, ADR-scaled), and Ascending/Symmetrical/Descending coil classification.
   - **Track 5B (`trendlab.py` + `patterns.py`):** Causal `0.2x ATR14` swings + `S_CONT` contracting-range FSM + ATR-normalized OLS upper/lower trendline envelope convergence ratio.
6. **Family 6 — Fractal & Path Efficiency:** `CHOP_14` (Dreiss Choppiness Index) poised band (`> 58–61.8` paired with `ATR_5 < ATR_20`), dual-regime `KER` (Kaufman Efficiency Ratio: high prior-pole efficiency vs. low base efficiency), and Lo-MacKinlay Variance Ratio `VR(5) < 1.0`.
7. **Family 7 — Volume Dry-Up & Absorption Context (Ablated Separate From Pure Energy):** `VDU` (Volume Dry-Up `SMA_5(V) / SMA_50(V)`), `LV15/LV20` (lowest volume in 15–20d), `UDV_20` (Up/Down volume ratio), `CMF_20` (Chaikin Money Flow / volume-weighted close location), tight-bar mean `IBS` (Internal Bar Strength), Pocket Pivot footprint, and RS 63d new-high lead.

**Composite Scores & Archetype Tags:**
- **Pure Compression Energy Score (`E_t`, 0–100):** Non-compensatory weighted geometric mean over Pillars 1–3 + Choppiness (strictly direction-neutral).
- **Full Pre-Breakout Contraction Score (`S_PreBO`, 0–100):** Weighted geometric mean over all 5 orthogonal pillars (`E_t` pillars + Supply Absorption/VDU + Pivot Proximity to recent ceiling/floor), with `epsilon = 0.05`.
- **Archetype Labels:** `HTF / Power Surf Coil`, `Multi-Wave VCP / Ascending Coil`, `TTM / Macro Ribbon Pinch`, `Micro-Pullback Coil`.

### 3. Simulation-Free Expansion Ground Truth (Up OR Down)
Measured strictly forward from day `t` across `H in {5, 10, 20}` trading days (primary horizons `H=5` for volatility release and `H=10` for price excursion; `H=20` secondary):
- **Metric A — Forward Volatility Expansion (`VolExpansion_5`):**
  `mean(H - L, t+1..t+5) / mean(H - L, t-4..t)` (with `ATR5_fwd / ATR5_now` as companion check).
- **Metric B — Normalized Forward Directional Excursion (`FwdExcursion_10`, up or down):**
  `max(max(H[t+1..t+10]) - C[t], C[t] - min(L[t+1..t+10])) / ADR20_abs[t]`
  - **Explosive Move Hit (Primary):** `FwdExcursion_10 >= 3.0` (`>= 3.0x ADR20` move up or down within 10 sessions).
  - **Raw Explosive Move Diagnostic:** `max_abs_move_pct_10 >= 10.0%`.
- **Metric C — Clean Expansion Efficiency (`FwdEfficiency_10`):**
  `max(up_exc, down_exc) / (up_exc + down_exc)` — distinguishes clean one-way breakouts/breakdowns from two-sided whipsaw noise.

### 4. Ranking, Deduplication & Baselines
- **Primary Evaluation (Per-Symbol Non-Overlapping Events + Cross-Sectional Rank IC):**
  - Daily cross-sectional Spearman Rank IC between each family / `E_t` / `S_PreBO` and (`VolExpansion_5`, `FwdExcursion_10`), averaged across trading days with daily t-stat.
  - Per-symbol cooldown deduplication (10 trading days after a top-decile signal on symbol `S`) for unbiased Top-Decile vs. Median / Bottom-Half lift and explosive hit rates.
- **Secondary Evaluation (App-Native List Sorting):**
  - Daily **Top-10** and **Top-20** highest-ranked `$100M+` symbols each evening — reporting explosive hit rate, mean `FwdExcursion_10`, mean `VolExpansion_5`, and % dead/stagnant (`FwdExcursion_10 < 1.5x ADR20`).
- **Baselines to Beat:**
  1. All eligible `$100M+` non-ETF stocks (median and bottom-half).
  2. Standalone `dc_contractions.py` active contraction hits (`is_active == True`, ranked by `max_ratio`).
  3. Standalone `lbr/lbr_shannon_engine.py` (`trendDayScore`).

## Kill Criteria (Written BEFORE the Data Runs)
If ANY of `KC-1` through `KC-4` fails, the hypothesis is rejected as designed (no renegotiating thresholds post-hoc; pivot or narrow scope in a new study):
- **KC-1 (Visual Chart Validity — Pre-Check Gate):** Before the full 10-year run, Amir eyeballs 25 sampled Top-ranked charts across all 4 archetypes (and across ADR tiers). At least **>= 80% (>= 20/25)** must look like genuine, recognizable chart contractions (not dead buyout flatlines, already-extended breakouts, or messy wide chop). Failure stops the run immediately to fix feature definitions.
- **KC-2 (OOS Expansion Lift):** On 2023–2026 OOS (per-symbol deduped), the Top-Decile of `S_PreBO` (and `E_t`) must beat the `$100M+` universe median by **>= +20% relative lift on `VolExpansion_5`** AND **>= +15% relative lift on `FwdExcursion_10`** (or **>= +5.0 percentage points** higher `>= 3.0x ADR20` explosive hit rate).
- **KC-3 (Cross-Sectional Ranking Consistency):** Daily cross-sectional Spearman Rank IC against `FwdExcursion_10` and `VolExpansion_5` must be **strictly positive with t-stat >= 3.0** in **both** IS (2017–2022) and OOS (2023–2026), with no regime collapse where dead/pinned stocks dominate the Top-20 list.
- **KC-4 (Incremental Value Over Existing Repo Engines):** On 2023–2026 OOS, the unified composite (or best orthogonal combination) must outperform **both** standalone `dc_contractions.py` and standalone `lbr/lbr_shannon_engine.py` (`trendDayScore`) on OOS Top-20 daily explosive hit rate and cross-sectional Rank IC. Otherwise, no new contraction engine is justified.

## Chart Pre-Check (chart-first-validation-rule)
Before launching the full 2017–2026 run:
1. Run a small-scale smoke test on **2025–2026** across a stratified **100-symbol** `$100M+` sample (high/mid/low ADR + known buyout-pin traps + classic leaders like NVDA/PLTR/META/etc.).
2. Export a contact sheet / viewer list of **25 sampled Top-ranked contraction dates** spanning all 4 archetypes (`HTF/Surf`, `VCP/Ascending`, `TTM/Ribbon Pinch`, `Micro-Coil`) plus 5 near-miss/rejected charts (e.g., cash-pin vetoes) so Amir can eyeball them directly on charts (via `serve_watchlist.py` or rendered PNGs) and score `KC-1`.
3. Only after `KC-1` passes (>= 20/25 confirmed genuine coils) does the full 2017–2026 compute execute.

## Cost & Blast Radius
- **Data / API / Dollars:** 100% local offline parquets (`data/bars/*.parquet` + `data/rs_history/rs_*.parquet`). Zero API calls, `$0` cost.
- **Rows & Wall-Clock:**
  - Smoke test (100 symbols × 2 years): ~50k rows, **< 30 seconds**.
  - Full study (~1,750 unique `$100M+` symbols × 10 years): ~1.37M eligible symbol-days, **~5–12 minutes** vectorized + parallel across CPU cores (Track 5A/5B swing engines cached per symbol).
- **Blast Radius (Zero Production Edits):** No existing production modules (`dc_contractions.py`, `trendlab.py`, `patterns.py`, `lbr/lbr_shannon_engine.py`, `scanner_core.py`, `serve_*.py`) are modified. All study code lives in new versioned research files (`study_contractions_v1.py`, `data/simulations/contraction_study_v1.parquet`, and a Markdown report artifact).

## Relevant Files (Read-Only Reference)
- `build_rs_history.py` — 10-year `dvol_m`, `is_etf`, `rs_score`, `stage2`, `dist_52w_high`, `adr_pct` (`data/rs_history/rs_*.parquet`)
- `datastore.py` — local split-adjusted daily OHLCV loader (`load_bars`)
- `dc_contractions.py` — causal `1.2x ATR14` DC pivot engine & baseline detector
- `dcs_core.py` — reference for provisional developing right-edge regime (`dev_regime`)
- `trendlab.py` & `patterns.py` — causal `0.2x ATR14` swings, `S_CONT`, `KER`, `R^2`, and ATR-normalized OLS envelopes
- `lbr/lbr_shannon_engine.py` — `isNR4/NR7/ID/3BT`, Marubozu filter, `CHOP_14`, buyout-pin cap, and `trendDayScore` baseline
- `scanner_core.py` — `calc_intermediate_ribbon` (`EMA 8, 12, 16, 21` `ribbon_compression`)
- `luk/martin_luk_engine.py` — buyout-pin filter reference (`rng10 < 1.5% & atr_pct < 0.8%`)

## What a "Yes" Spawns
If `KC-1` through `KC-4` pass:
1. **Optional Study 2 (`STUDY`):** Test whether a lightweight Two-Stage ML ranker (predicting `VolExpansion_5` + `P(FwdExcursion_10 >= 3x ADR)` via purged walk-forward CV) beats the frozen 5-pillar geometric rule score by a meaningful margin OOS.
2. **Production Integration (`CHANGE`):** Build a single shared, versioned `contraction_engine.py` (with regression tests in `tests/` passing `bash scripts/check.sh`) exposing `contraction_score`, `energy_score`, `archetype`, and `squeeze_state` as sortable columns across `serve_custom_scanner.py`, `serve_watchlist.py`, `serve_rs.py`, and `serve_qm.py`.
