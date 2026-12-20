# Long-Horizon Contraction Ranker & ML Benchmark (Study 1B — Liquid $100M+ Universe)

Mode: STUDY · Filed: 2026-12-02 · Status: approved

## Hypothesis
Across US non-ETF equities and verified back-adjusted futures with >= $100M/day average dollar volume (2017–2026), removing short-horizon 1–5 day micro-bar compression metrics (`NR7`, `ID`, `3BT`, `ATR5/ATR20`, `AvgRange3/ATR20`, `CloseCluster5`, `box5_adr`) from the ranking formula and scoring charts purely on **5 proven orthogonal long-horizon compression signals** — `BBW 125d Percentile` (6-month Bollinger BandWidth percentile), `VPR Yang-Zhang 252d` (1-year range-and-gap Volatility Percentile Rank), `Continuous TTM Squeeze Ratio & Maturity` (`5–35+` bars), `TrendLab OLS Envelope Width Ratio + VoV 10d` (causal converging swing geometry and Volatility-of-Volatility smoothness), and `Vol 60d Percentile` (3-month Volume Dry-Up percentile) — will deliver >= +5.0pp 10-day and >= +6.0pp 20-day explosive-move hit-rate lift on daily Top-20 sorted lists out-of-sample (2023–2026), outperforming Study 1 (`S_Calibrated_IS`), `dc_contractions.py`, and `lbr/lbr_shannon_engine.py`.

## Scope & Design Principles
- **Zero trade simulation:** Pure chart contraction ranking & list-sorting study measured on forward volatility and directional excursion (up or down).
- **Zero 10-year feature recomputation:** Reuses the verified strictly causal dataset `data/simulations/contraction_study_v1.parquet` (`1,334,796` rows, `1,740` symbols, `2017-01-03` to `2026-11-13`).
- **Strict IS/OOS discipline:** All rule thresholds, Ridge coefficients, and LightGBM hyperparameters are fit strictly on **In-Sample (IS: `2017-01-01` to `2022-12-31`)** using purged walk-forward CV (15-trading-day embargo) and frozen before touching **Out-of-Sample Holdout (OOS: `2023-01-01` to `2026-11-13`)**.
- **Zero edits to production modules:** All code lives in new versioned research files (`study_contractions_v1b.py` + tests).

## Measurement

### 1. Universe, Slices & Chronological Split
- **Base Dataset:** `data/simulations/contraction_study_v1.parquet` (`is_etf == False`, `dvol_m >= 100.0`, velocity-eligible `vel_gate_pass == True`, i.e., `ADR_60% >= 2.5%` and excluding buyout cash-pins `rng10_pct < 1.5% & atr14_pct < 0.8%`).
  - **IS (`2017–2022`):** `320,493` velocity-eligible symbol-days.
  - **OOS (`2023–2026`):** `391,948` velocity-eligible symbol-days.
- **Reporting Slices (OOS):**
  1. Primary Control: All velocity-eligible `$100M+` rows (direction-agnostic up or down).
  2. Trend-Aligned Long Leaders (`Close > SMA50`, `dist_52w_high >= -25%`, `rs_score >= 70`).
  3. Trend Split (`Close > SMA50` vs. `Close <= SMA50`) + Up/Down breakout skew.
  4. SPY Regime Split (`SPY > EMA20` bull vs. `SPY < SMA50` bear vs. neutral).

### 2. Candidate Models & Ablations Tested Head-to-Head
All models apply `pre_bo_gate` (capping wide Marubozu expansion bars / extreme `|Close - EMA20| > 2.2x ATR20` at `<= 15.0`) and use ONLY the 5 orthogonal long-horizon compression inputs:
1. `f_bbw`: `1 - bbw_pct_125` (6-month Bollinger compression)
2. `f_vpr`: `1 - vpr_yz_252` (1-year Yang-Zhang volatility percentile compression)
3. `f_sqz`: continuous `TTM Squeeze` intensity (`ramp(squeeze_ratio, 0.60 -> 1.25, inv)`) + smooth maturity bonus peaking at `5–35` bars (`squeeze_bars`)
4. `f_geom`: `0.5 * ramp(tl_env_width_ratio, 0.30 -> 0.95, inv) + 0.5 * ramp(vov_10, 0.30 -> 0.85, inv)` (Track 5B causal TrendLab OLS converging envelope + low Volatility-of-Volatility smoothness)
5. `f_vol`: `1 - vol_pct_60` (3-month volume dry-up percentile)

**Core Models:**
- **Model A — `S_LH` (Transparent Long-Horizon Geometric Ranker, 0–100):** Equal/clean a-priori geometric mean over `[f_bbw, f_vpr, f_sqz, f_geom, f_vol]` (`w = [0.25, 0.25, 0.20, 0.15, 0.15]`, `eps = 0.05`) — zero learned parameters, maximally interpretable for live apps.
- **Model B — `S_LH_Ridge` (IS-Fitted Regularized Linear Ranker):** Ridge regression fit strictly on IS (`2017–2022`) predicting composite standardized expansion target `z(log VolExp_5) + z(FwdExc_10) + z(FwdExc_20)` from the exact 5 long-horizon features (plus `ribbon_spread_atr` & `chop14`), frozen on OOS.
- **Model C — `S_LH_LGBM` (IS-Fitted Shallow LightGBM Ranker):** Regularized shallow GBDT (`max_depth=3`, `num_leaves=7`, `min_child_samples=500`, `colsample_bytree=0.8`, purged 5-fold CV with 15-trading-day embargo on IS `2017–2022`) predicting `P(explosive_hit_10 | X)` and `P(explosive_hit_20 | X)` (averaged probability score), frozen on OOS — tests whether nonlinear interactions (e.g., `BBW 125d` × `Vol60dPct` × `OLS Env`) beat transparent `S_LH`.

**Controlled Ablations (kept strictly separate from pure contraction score):**
- **Ablation 1 — Micro-Trigger Secondary Badge (`S_LH + MicroBadge`):** Require `S_LH` in Top-Decile AND a tactical micro-coil cue (`is_nr7 | is_id | is_3bt`) vs. `S_LH` alone — tests whether micro-bars help *after* long-horizon compression is already satisfied.
- **Ablation 2 — Institutional Accumulation Context (`S_LH + Accum`):** Combine `S_LH` with `CMF_20`, `IBS_5`, and `UDV_20` (tested both direction-signed for bullish lists and absolute/symmetric) to quantify incremental lift on `10d`/`20d` hit rates.

### 3. Primary & Companion Expansion Metrics (Simulation-Free, Up OR Down)
- **Primary 10-Day Excursion (`FwdExcursion_10`):** `max(up_10d, dn_10d) / ADR20_abs`; explosive hit = **`>= 3.0x ADR20`**.
- **Primary 20-Day Swing Excursion (`FwdExcursion_20`):** `max(up_20d, dn_20d) / ADR20_abs`; explosive hit = **`>= 5.0x ADR20`** (plus raw `>= 15%` move diagnostic).
- **Primary Volatility Release (`VolExpansion_5`):** `mean(H-L, t+1..t+5) / mean(H-L, t-4..t)`.
- **Companion Coiled Excursion (`FwdExc_10_Rng5`):** `max(up_10d, dn_10d) / mean(H-L, t-4..t)` (measures move size directly relative to the coiled 5-day bar range).

### 4. Baselines to Beat (OOS 2023–2026 Velocity-Eligible Daily Top-20)
- `$100M+` Velocity-Eligible Universe Baseline (`10d Hit >= 3x = 38.83%`, `VE5 = 0.974`, `Dead = 12.56%`; plus computed `20d Hit >= 5x` baseline).
- Study 1 Best (`S_Calibrated_IS`: `Top-20 10d Hit = 42.73%`, `OOS IC(VE5, FE10) = (+0.3526, +0.0400)`).
- Standalone `dc_contractions.py` (`Top-20 10d Hit = 40.39%`, `OOS IC = (+0.0460, +0.0228)`).
- Standalone `lbr/lbr_shannon_engine.py` (`Top-20 10d Hit = 37.30%`, `OOS IC = (+0.0567, -0.0256)`).

## Kill Criteria (Written BEFORE the Data Runs)
At least one candidate (`S_LH`, `S_LH_Ridge`, or `S_LH_LGBM`) must pass ALL four criteria on **2023–2026 OOS** to greenlight a production `CHANGE` spec (`contraction_engine.py`); if all fail, do not ship a unified engine and instead surface individual raw primitives (`BBW 125d Pct`, `TTM Squeeze Bars`, `OLS Env`) directly:
- **KC-1B-1 (Visual Chart Validity — Blind Pre-Check):** Amir eyeballs **20 newly sampled Top-ranked `S_LH` charts** (strictly bars `[t-65..t]`, blind to future, deduplicated across symbols/dates in 2025–2026). At least **>= 80% (>= 16/20)** must look like unmistakable multi-week chart contractions (not dead flatlines or messy chop).
- **KC-1B-2 (App-Native Top-20 Daily List Lift — OOS 2023–2026):** Daily Top-20 sorted list must beat the `$100M+` velocity-eligible baseline by **>= +5.0 percentage points** on 10d `Hit >= 3x ADR20` (i.e. `>= 43.83%`) **AND >= +6.0 percentage points** on 20d `Hit >= 5x ADR20` **AND >= +18.0% relative lift** on median `VolExpansion_5` (with `% dead < 1.5x ADR20` strictly below baseline).
- **KC-1B-3 (Cross-Sectional Ranking Consistency & Multi-Year Stability):** Daily cross-sectional Spearman Rank IC must be **strictly positive with `t >= 5.0`** in **both** IS (`2017–2022`) and OOS (`2023–2026`) on all three targets (`VolExpansion_5`, `FwdExcursion_10`, `FwdExcursion_20`), AND positive on `FwdExcursion_10` / `FwdExcursion_20` in at least **>= 8 of 10 individual calendar years (2017–2026)**.
- **KC-1B-4 (Incremental Edge Over Study 1 & Existing Repo Engines):** On 2023–2026 OOS, must strictly outperform **all three**: Study 1 `S_Calibrated_IS` (`42.73%` Top-20 10d Hit, `FE10 IC +0.0400`), standalone `dc_contractions.py` (`40.39%`), and standalone `lbr/lbr_shannon_engine.py` (`37.30%`) on OOS Top-20 10d/20d hit rates AND `FE10`/`FE20` Rank IC. *(Also check the ML Complexity Rule: `S_LH_LGBM` is only preferred over transparent `S_LH` if it adds >= +1.5pp OOS Top-20 hit rate or >= +0.015 OOS `FE10`/`FE20` Rank IC.)*

## Chart Pre-Check (chart-first-validation-rule)
Before declaring a final pass:
1. Render 4 blind dark-theme contact sheets (5 charts/page = **20 deduplicated Top-ranked `S_LH` charts** from 2025–2026, strictly bars `[t-65..t]` showing candlesticks, EMA 8/12/16/21 ribbon, SMA 50, 20d Bollinger Bands vs Keltner Channels, TrendLab OLS envelope lines, and volume) so Amir can score `KC-1B-1` directly.

## Cost & Blast Radius
- **Data / API / Dollars:** 100% offline reading `data/simulations/contraction_study_v1.parquet`. Zero API calls, `$0` cost.
- **Wall-Clock:** **< 45 seconds** total (IS Ridge + purged LightGBM CV + OOS evaluation + 20 blind charts + summary plots).
- **Blast Radius (Zero Production Edits):** No existing production modules modified. Study code lives strictly in `study_contractions_v1b.py` and `tests/test_study_contractions_v1b.py` (passes `bash scripts/check.sh`).

## Relevant Files (Read-Only Reference)
- `data/simulations/contraction_study_v1.parquet` — precomputed 10-year causal features & forward expansion targets (`1,334,796` rows)
- `study_contractions_v1.py` — canonical feature definitions & evaluation utilities
- `specs/2026-12-02-contraction-classification-study.md` — Study 1 contract and baselines

## What a "Yes" Spawns
If `KC-1B-1` through `KC-1B-4` pass:
- **Production `CHANGE` spec (`contraction_engine.py`):** Ship the winning model (`S_LH` if within `1.5pp` of LightGBM, else `S_LH_LGBM`) plus `squeeze_bars`, `bbw_pct_125`, `archetype`, and optional micro-trigger/accumulation badges as a shared causal module with regression tests (`bash scripts/check.sh`) wired as sortable columns into `serve_custom_scanner.py`, `serve_watchlist.py`, `serve_rs.py`, and `serve_qm.py`.
