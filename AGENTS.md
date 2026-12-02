# AGENTS.md — Episodic Pivot (EP) Strategy System (`amirbaram/EPs`)

Institutional **Episodic Pivot (EP)** trading system, machine learning models, and real-time dashboard suite (Python 3.13).
Located at `/Users/amirbaram/Documents/code/EPs`.

## Primary Applications & Ports
```bash
/Users/amirbaram/Downloads/scan/.venv/bin/python serve.py # Daily Setup Scanner & Point-in-Time Backtester → http://127.0.0.1:8780
.venv/bin/python serve_ep.py          # Historical Review & Strategy Backtester → http://127.0.0.1:8782
.venv/bin/python serve_ep_tracker.py  # Live Multi-Quarter EP Tracker & Telemetry → http://127.0.0.1:8783
.venv/bin/python serve_orchestrator.py # EP Data Orchestrator & Auto-Updater Dashboard → http://127.0.0.1:8784
.venv/bin/python serve_qm.py          # Historical QM Setup & EP Cross-Reference Explorer → http://127.0.0.1:8785
.venv/bin/python serve_rs.py          # Relative Strength (RS) Universe Explorer → http://127.0.0.1:8786
.venv/bin/python serve_optimized_ep.py # Optimized EP Strategy Explorer → http://127.0.0.1:8787
.venv/bin/python serve_watchlist.py   # Universal Chart Viewer, Ratio Analyzer & Watchlist Studio → http://127.0.0.1:8789
.venv/bin/python serve_training_pivots.py # ML Pivot Ground-Truth Inspector & Training Data Explorer → http://127.0.0.1:8790
.venv/bin/python serve_lbr.py         # LBR & Shannon Quantitative Screener & Playbook Studio → http://127.0.0.1:8791
.venv/bin/python serve_luk.py         # Martin Luk 5-Layer Stock Selection & Watchlist Studio → http://127.0.0.1:8792
.venv/bin/python serve_custom_scanner.py # Quantitative Trend, ATH & EMA Alignment Screener → http://127.0.0.1:8793
```
Deps: Python 3.13 virtual environment located at `.venv/`. Use `.venv/bin/python` for all execution.

## The Gate — Run After EVERY Change (Non-Negotiable)
```bash
bash scripts/check.sh                 # Byte-compiles core EP modules + runs tests/ (fast, offline, zero deps)
```
- Green gate is required before calling any change done. It exits non-zero on the first failure.
- Every bug fix adds a permanent regression test in `tests/`.

## Core System Architecture & Trade Execution Rules
1. **Trade 1 Execution — Delayed Breakout Only (No Day 1 Close Entry):**
   - Entering on Day 1 Close is fundamentally **invalid** for live Pinnacle Elite trading because critical criteria (the 48-Hour Upper Body Absorption rule and Day 5 V2 rolling model) cannot be known on Day 1 without lookahead bias.
   - The strategy deploys **Delayed Breakout Entry** on Days 2 to 5: stop-buy order placed 0.05 above Day 1 High once 48H holding is verified.
   - If price breaches Day 1 Low before breakout, the order is cancelled immediately with **zero capital risked** (bypasses 535 gap-down traps).
2. **Day 5 V2 Conviction Pyramiding:**
   - Adds +50% position size on Day 5 if the rolling ordinal model conviction holds ($P(+50\%) \ge 0.20$) and price holds above initial breakout level.
3. **1-Year ML Climax Partial Profit Take:**
   - Trained up to 250 trading days (1 full calendar year) using zero-lookahead confirmed TrendLab swings, retracement ratios, up/down swing volume, pivot RVOL spikes, and consecutive gap-ups.
   - Triggers a **50% partial profit take** when exhaustion probability reaches $\ge 0.50$, locking in peak R while retaining the remaining 50% runner on the 50 SMA baseline.
4. **ML Dynamic Trailing Stop:**
   - Activates once unrealized profit clears $\ge +3.0\text{ R}$ (or $5.0\times\text{ ADR}$).
   - Trails using a 30th percentile MAE quantile regression buffer ($\alpha = 0.30$, ~16.8% buffer) anchored below the rising 21 EMA and 5-day swing shelf.
5. **Trade 2 & 3 Multi-Leg Continuations:**
   - **Track 1 / Track A:** Institutional Undercut & Reclaim (U&R) and High Tight Flag (HTF) 10 EMA pullbacks holding $\le 18\%$ consolidation.
   - **Track 2 / Track B:** Secondary Base Intermediate Ribbon (8, 12, 16, 21) breakout after Blue/Gray digestion.

## Directory & File Map
| Concern | File |
|---|---|
| Daily Setup Scanner & Point-in-Time Backtester | `/Users/amirbaram/Downloads/scan/serve.py` (port 8780) |
| Historical Review Server & Strategy Engine | `serve_ep.py` (port 8782) |
| Live Multi-Quarter Tracker Server | `serve_ep_tracker.py` (port 8783) |
| EP Data Orchestrator & Auto-Updater Dashboard | `serve_orchestrator.py` (port 8784) |
| QM Setup & EP Cross-Reference Server | `serve_qm.py` (port 8785) |
| Relative Strength (RS) Universe Server | `serve_rs.py` (port 8786) |
| Optimized EP Strategy Server & UI | `serve_optimized_ep.py` (port 8787) |
| Universal Chart Viewer, Ratio & Watchlist Server | `serve_watchlist.py` (port 8789) |
| ML Pivot Ground-Truth Inspector & Training Data Explorer | `serve_training_pivots.py` (port 8790) |
| LBR & Shannon Quantitative Screener & Playbook Studio | `serve_lbr.py` (port 8791), `lbr/lbr_shannon_engine.py` |
| Optimized Strategy Full Empirical Report | `docs/OPTIMIZED_EP_TRADING_STRATEGY_REPORT.md` |
| Optimized Strategy Trade Dataset | `data/simulations/optimized_ep_strategy_trades.parquet` |
| Daily Historical RS Engine & Query API | `build_rs_history.py` |
| Automated RS Database Incremental Updater | `update_rs_database.py` |
| RS Database Architecture & Agent Guide | `RS_DATABASE.md` |
| 10-Year Daily Historical RS Database | `data/rs_history/rs_<YEAR>.parquet` |
| Precomputed RS Universe Scores (Latest) | `data/simulations/rs_universe_scores.parquet` |
| Historical QM Mining & EP Linkage Pipeline | `mine_qm_setups.py` |
| Automated QM Database Incremental Updater | `update_qm_database.py` |
| Real-Time Intraday Watchlist Climax Monitor | `intraday_watchlist_monitor.py` |
| Intraday Monitor Start / Stop Shell Wrappers | `scripts/start_intraday_monitor.sh`, `scripts/stop_intraday_monitor.sh` |
| Automated Daily Universe Ingestion & Multi-App Updater | `daily_update.py` |
| Daemon Start / Stop Shell Wrappers | `scripts/start_daily_updater.sh`, `scripts/stop_daily_updater.sh` |
| Precomputed QM Setups Dataset | `data/simulations/qm_historical_setups.parquet` |
| QM Breakout Strategy Trades Dataset | `data/simulations/qm_strategy_trades.parquet` |
| QM Strategy Trade Builder & Engine | `build_qm_strategy_dataset.py` |
| QM Trailing Exit & Partial Scaling Study | `run_exact_ema_study.py` |
| QM System Architecture & Pipeline Guide | `docs/QM_SYSTEM_GUIDE.md` |
| Machine Learning Engine & Feature Extractors | `ep_ml_engine.py`, `train_uptrend_pivot_model.py`, `train_all_pivot_models.py` |
| 4-Model Structural Swing-Pivot Architecture Guide | `docs/STRUCTURAL_PIVOT_MODELS_GUIDE.md` |
| Technical Indicators & Intermediate Ribbons | `scanner_core.py`, `indicators.py` |
| Local Datastore Bar Loading | `datastore.py` |
| Sector & Theme Classifications | `labels.py`, `thematic_engine.py` |
| Playbook Handbook PDF Generator | `generate_handbook_pdf.py` |
| Model Weights (`data/models/`) | `ep_exhaustion_classifier.pkl`, `ep_dynamic_trailer.pkl`, `ep_ur_reentry_classifier.pkl`, `ep_continuation_dynamic_trailer.pkl`, `amir_rolling_xgboost_ordinal.pkl`, `uptrend_pivot_high_classifier.pkl`, `uptrend_pivot_low_classifier.pkl`, `downtrend_pivot_high_classifier.pkl`, `downtrend_pivot_low_classifier.pkl` |
| Scored Historical Dataset | `data/simulations/ep_combined_study_scored.parquet` |
| Regression Test Suite | `tests/` |

## Git Discipline
- Repository is `amirbaram/EPs` located at `/Users/amirbaram/Documents/code/EPs`.
- Do not commit or push to `main`. Commit only to your working branch when explicitly requested by Amir.
