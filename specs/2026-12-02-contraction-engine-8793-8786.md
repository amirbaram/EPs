# Production Long-Horizon Contraction Engine & Integration (Ports 8793 & 8786)

Mode: CHANGE · Filed: 2026-12-02 · Status: approved

## Problem
Ports 8793 (`serve_custom_scanner.py`) and 8786 (`serve_rs.py`) screen for trend, ATH/52W high proximity, EMA alignment, and Relative Strength (RS), but neither can rank or filter stocks by multi-month volatility contraction before breakout. Study 1B (`specs/2026-12-02-long-horizon-contraction-study-1b.md`) proved that the frozen IS-calibrated Long-Horizon Ridge ranker (`S_LH_Ridge`, zero `.pkl` model files) passes all quantitative kill criteria out-of-sample (2023–2026: `+5.93pp` 10-day hit lift, `+7.30pp` 20-day hit lift, `+20.1%` volatility expansion lift, `10/10` positive calendar years) and should now be exposed across both scanners.

## Acceptance criteria
- [ ] **AC-1 — Shared Causal `contraction_engine.py` Module:** Create a new standalone module `contraction_engine.py` (added to `CORE_MODULES` in `scripts/check.sh`) implementing:
  - `compute_latest_contraction(df)` (strictly causal on trailing ~300 daily OHLCV bars; ~1–3 ms/symbol) returning:
    - `contraction_score` (`0.0–100.0`, frozen `S_LH_Ridge` formula from Study 1B using exact IS constants `MEANS=[0.497834, 0.446763, 0.174301, 0.567129, 0.531931, 0.840482, 0.214865]`, `STDS=[0.291918, 0.284380, 0.272403, 0.207608, 0.299024, 0.200344, 0.272699]`, `COEFS=[0.298074, 0.415690, -0.023214, 0.103696, 0.233357, -0.088444, -0.096541]`, `Q01=-1.430042`, `Q99=1.468681`, capped `<= 15.0` when `~pre_bo_gate` and hard-zeroed ONLY on true buyout cash-pins `rng10_pct < 1.5% & atr14_pct < 0.8%`).
    - `contraction_tier`: `"Pinned"` (buyout cash-pin), `"Coil A+"` (`>= 80`), `"Coiling"` (`65–79.9`), `"Tightening"` (`50–64.9`), `"Loose"` (`< 50`).
    - `squeeze_bars` (int consecutive bars with continuous TTM `squeeze_ratio <= 1.0`), `squeeze_ratio` (float), `bbw_pct_125` (0–100%), `vpr_252` (0–100%), `vol_pct_60` (0–100%), `ols_env_ratio` (TrendLab causal 35-bar OLS envelope width ratio), `accum_score` (`0–100`, from `CMF_20 + IBS_5 + UDV_20`), and `is_buyout_pin` (bool).
  - `compute_chart_overlays(df, window=250)` returning strictly causal series for chart overlays: `bb_upper`, `bb_lower` (20d Bollinger Bands ±2.0σ), `kc_upper`, `kc_lower` (20d Keltner Channels ±1.5 Wilder ATR20), and `ols_upper`, `ols_lower` (trailing 35-bar causal TrendLab OLS upper/lower envelope line segments).
  - `build_contraction_snapshot(symbols=None, force_refresh=False)` caching one latest-bar row per active symbol to `data/simulations/contraction_snapshot.parquet` (auto-reusing cache when latest market date matches SPY).
- [ ] **AC-2 — Port 8793 Backend Integration (`custom_scanner_engine.py` & `serve_custom_scanner.py`):**
  - `custom_scanner_engine.compute_symbol_metrics(...)` attaches all contraction fields (`contraction_score`, `contraction_tier`, `squeeze_bars`, `bbw_pct_125`, `vpr_252`, `ols_env_ratio`, `accum_score`, `is_buyout_pin`) to `data/simulations/custom_scanner_snapshot.parquet`.
  - `custom_scanner_engine.filter_snapshot(...)` and `/api/scan` accept optional `min_contraction_score`, `contraction_tier` (`"any"`, `"coil_a_plus"`, `"coiling_plus"`, `"tightening_plus"`, `"exclude_pinned"`), `in_squeeze_only` (bool), and support `sort_by="contraction_score"` and `sort_by="accum_score"` (defaulting gracefully when optional params are omitted or columns absent on synthetic frames).
  - `/api/chart/<symbol>` includes `contraction` summary dict and `overlays` (`bb_upper`, `bb_lower`, `kc_upper`, `kc_lower`, `ols_upper`, `ols_lower`).
- [ ] **AC-3 — Port 8793 UI Integration (`serve_custom_scanner.py`):**
  - Left filter sidebar adds `Min Coil Score (0–100)`, `Contraction Tier` dropdown, `In TTM Squeeze` checkbox, and `Contraction Score` / `Accumulation Score` sort options.
  - Stock table adds a compact `Coil` column displaying `contraction_score` + tier/squeeze badge (e.g., `88 · 9b`, color-coded gold/cyan for `Coil A+` / `Coiling`, muted for `Pinned`).
  - Chart toolbar adds two **off-by-default** 1-click overlay toggles: `BB/KC Squeeze` and `OLS Envelope`.
- [ ] **AC-4 — Port 8786 Backend & Nightly Sync Integration (`serve_rs.py`, `update_rs_database.py`):**
  - `serve_rs.get_df()` / `compute_universe_rs()` and `update_rs_database.update_database()` automatically enrich the live snapshot `data/simulations/rs_universe_scores.parquet` from `contraction_engine.build_contraction_snapshot(...)` so nightly `daily_update.py` runs never wipe contraction columns.
  - `/api/stocks` accepts optional `min_coil` (float), `coil_tier` (`all`, `coil_a_plus`, `coiling_plus`, `in_squeeze`), and supports `sort_by=contraction_score` and `sort_by=accum_score` while preserving default `sort_by=rs_score` descending. On historical dates (`is_historical == True`) where `rs_history` lacks contraction columns, contraction filters safely no-op and rows return `null` contraction fields without errors.
  - `/api/chart` returns `contraction` summary (computed causally up to `target_date` when `cut_chart=True`, else latest) and `overlays` (`bb_upper`, `bb_lower`, `kc_upper`, `kc_lower`, `ols_upper`, `ols_lower`).
- [ ] **AC-5 — Port 8786 UI Integration (`serve_rs.py`):**
  - Left Pane table adds a sortable **`Coil`** column (`score` + tier/squeeze pill) and filter controls (`Min Coil` / `Coiling >= 65` / `TTM Squeeze` pill).
  - Right Pane Stock Dossier adds a compact **"Volatility Contraction"** card displaying `Coil Score & Tier`, `BBW 6M Pct`, `VPR 1Y Pct`, `TTM Squeeze Bars`, `Vol Dry-Up 60d Pct`, `OLS Env Width`, and `Accumulation Score`.
  - Center Chart toolbar adds two **off-by-default** 1-click overlay toggles: `BB/KC Squeeze` and `OLS Envelope`.
- [ ] **AC-6 — Permanent Regression Tests (`tests/`):**
  - Add `tests/test_contraction_engine.py` verifying strict zero-lookahead causality, exact parity with Study 1B `S_LH_Ridge` scores (`atol <= 1e-3`), buyout cash-pin hard zero (`tier == "Pinned"`), normal scoring of `1.5–2.4%` ADR mega-caps, and chart overlay alignment.
  - Extend `tests/test_custom_scanner.py` and `tests/test_rs_viewer.py` to test new contraction API filters, sorting, chart overlay payloads, dossier card HTML, and off-by-default overlay toggles.

## Non-goals (binding)
- **NG-1:** Do NOT modify the 10-year historical RS database schema (`data/rs_history/rs_<YEAR>.parquet`) or `build_rs_history.py` — no 10-year historical backfill.
- **NG-2:** Do NOT modify existing contraction/scanner engines (`dc_contractions.py`, `trendlab.py`, `patterns.py`, `lbr/lbr_shannon_engine.py`, `luk/martin_luk_engine.py`, `scanner_core.py`, `ep_ml_engine.py`, `qm_ml_engine.py`).
- **NG-3:** Do NOT change default sorting or default filter results in 8793 (`dist_pct` ascending) or 8786 (`rs_score` descending), and keep new chart overlays **OFF by default** so existing layouts are preserved.
- **NG-4:** Do NOT add `.pkl` ML models or LightGBM runtime dependencies to `contraction_engine.py` (pure NumPy/Pandas frozen Ridge formula only).
- **NG-5:** Do NOT wire other apps (`serve_watchlist.py`, `serve_qm.py`, `serve_ep.py`, `serve_luk.py`) in this spec — keep blast radius strictly to `contraction_engine.py`, 8793, 8786, and `update_rs_database.py`.

## Blast radius
- `custom_scanner_engine.py` / `serve_custom_scanner.py` (Port 8793) — adds optional columns, filters, sort keys, and off-by-default chart overlays; protected by NG-3 and `tests/test_custom_scanner.py`.
- `serve_rs.py` / `update_rs_database.py` (Port 8786) — enriches live snapshot parquet and adds optional filters/column/dossier/overlays; protected by NG-1, NG-3, and `tests/test_rs_viewer.py` (plus `tests/test_daily_update.py`).
- `scripts/check.sh` — adds `"contraction_engine.py"` to `CORE_MODULES` byte-compile list.

## Relevant files
- `contraction_engine.py` *(new)* — shared causal `S_LH_Ridge` scorer, snapshot builder, and BB/KC/OLS chart overlay helper
- `custom_scanner_engine.py` — snapshot metric attachment and `filter_snapshot` contraction filters/sorting
- `serve_custom_scanner.py` — 8793 API query params, UI filters/column, and off-by-default chart overlay toggles
- `serve_rs.py` — 8786 live snapshot enrichment, `/api/stocks` filters/sorting, `/api/chart` contraction dossier & overlays, UI column/card/toggles
- `update_rs_database.py` — calls `contraction_engine` enrichment when writing `rs_universe_scores.parquet`
- `scripts/check.sh` — register `contraction_engine.py` in `CORE_MODULES`
- `tests/test_contraction_engine.py` *(new)*, `tests/test_custom_scanner.py`, `tests/test_rs_viewer.py`

## Verification plan
- **AC-1 →** `tests/test_contraction_engine.py` (causality mutation test, Study 1B `S_LH_Ridge` parity check, buyout-pin veto test, `1.5%` ADR mega-cap scoring test, overlay payload test).
- **AC-2 & AC-3 →** `tests/test_custom_scanner.py` (`/api/scan?min_contraction_score=60&sort_by=contraction_score&ascending=false`, `/api/chart/NVDA` overlays & contraction dict, HTML controls & off-by-default checkbox check).
- **AC-4 & AC-5 →** `tests/test_rs_viewer.py` (`/api/stocks?sort_by=contraction_score`, `/api/stocks?coil_tier=in_squeeze`, historical date graceful fallback, `/api/chart?symbol=NVDA` contraction dossier & overlays, HTML dossier card & off-by-default toggle check).
- **NG-1 / NG-2 →** `git diff --stat` proves zero edits to `build_rs_history.py`, `dc_contractions.py`, `trendlab.py`, `lbr/`, `luk/`, `ep_ml_engine.py`, `qm_ml_engine.py`.
- **NG-3 →** Existing assertions in `test_custom_scanner.py` and `test_rs_viewer.py` (`test_api_stocks_default_sorted_highest_rs_first`) pass unmodified; chart overlay checkboxes verified `checked=false` in HTML.
- **Gate:** `bash scripts/check.sh` exits 0 (all core modules compile + full `tests/` suite passes).
