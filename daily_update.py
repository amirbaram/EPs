#!/usr/bin/env python3
"""daily_update.py — Automated Daily Retrieval & Multi-App Pipeline Orchestrator.

Institutional EOD Universe Synchronization for Ports 8782, 8785, 8786, and 8787:
1. Downloads incremental EOD price bars from yfinance across active universe (datastore.py).
2. Computes daily Relative Strength (RS) ratings, Stage 2 posture, and 52W high distance (update_rs_database.py).
3. Discovers fresh Episodic Pivots, evaluates zero-lookahead V2 conviction and trade simulations (scripts/update_ep_dataset.py).
4. Mines new Qullamaggie Momentum Continuation (QM) setups and cross-references against fresh EPs (update_qm_database.py).
5. Hot-reloads all active server instances (8782, 8785, 8786, 8787) via `/api/reload_dataset` with zero downtime.

Usage:
  .venv/bin/python daily_update.py --daemon               # Start scheduled daemon (16:45 US/Eastern)
  .venv/bin/python daily_update.py --daemon --now         # Run immediately, then continue on schedule
  .venv/bin/python daily_update.py --once                 # Execute single pipeline run and exit
  .venv/bin/python daily_update.py --status               # Check daemon process and dataset timestamps
  .venv/bin/python daily_update.py --stop                 # Gracefully terminate running daemon
  .venv/bin/python daily_update.py --check                # Inspect dataset readiness without modifying
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import os
import signal
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
from zoneinfo import ZoneInfo

import pandas as pd

# Root path setup
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import datastore
datastore.ensure_maxfiles()

import config
import datastore
import trading_calendar
import update_rs_database
import update_qm_database
import scripts.update_ep_dataset as ep_updater
import sim_optimized_ep_strategy
import build_perf_history
import thematic_engine
import serve_watchlist

PID_FILE = ROOT / "data" / "daily_updater.pid"
LOG_FILE = ROOT / "logs" / "daily_update.log"
TARGET_SERVERS = [
    (8780, "Daily Setup Scanner & Point-in-Time Backtester"),
    (8782, "Historical EP Review & Strategy Backtester"),
    (8783, "EP Live Follow-Through Tracker"),
    (8785, "QM Setup & EP Cross-Reference Explorer"),
    (8786, "Institutional RS Universe Explorer"),
    (8787, "Optimized EP Strategy Explorer"),
    (8789, "Universal Chart Viewer, Ratio Analyzer & Watchlist Studio"),
    (8790, "ML Pivot Ground-Truth Inspector & Training Data Explorer"),
    (8791, "LBR & Shannon Quantitative Screener & Playbook Studio"),
    (8792, "Martin Luk 5-Layer Stock Selection & Watchlist Studio"),
    (8793, "Quantitative Trend, ATH & EMA Alignment Screener"),
    (8794, "Theme & Industry TradingView Watchlist Exporter"),
]
PIVOT_MODEL_PATHS = [
    ROOT / "data" / "models" / "uptrend_pivot_high_classifier.pkl",
    ROOT / "data" / "models" / "uptrend_pivot_low_classifier.pkl",
    ROOT / "data" / "models" / "downtrend_pivot_high_classifier.pkl",
    ROOT / "data" / "models" / "downtrend_pivot_low_classifier.pkl",
    ROOT / "data" / "models" / "uptrend_pivot_high_classifier_v4.pkl",
    ROOT / "data" / "models" / "uptrend_pivot_low_classifier_v4.pkl",
    ROOT / "data" / "models" / "downtrend_pivot_high_classifier_v4.pkl",
    ROOT / "data" / "models" / "downtrend_pivot_low_classifier_v4.pkl",
    ROOT / "data" / "models" / "major_uptrend_reversal_high_classifier.pkl",
    ROOT / "data" / "models" / "major_downtrend_reversal_low_classifier.pkl",
]
MAX_PIVOT_MODEL_AGE_DAYS = 7

# Ensure data and logs directories exist
PID_FILE.parent.mkdir(parents=True, exist_ok=True)
LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

logger = logging.getLogger("daily_updater")


def setup_logger(log_to_stdout: bool = True) -> None:
    """Configures multi-sink logger to both file and stdout."""
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter(
        fmt="[%(asctime)s] [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S %Z",
    )

    fh = logging.FileHandler(LOG_FILE, mode="a", encoding="utf-8")
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    if log_to_stdout:
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(formatter)
        logger.addHandler(sh)


def reload_server(port: int, app_name: str) -> Dict[str, Any]:
    """Sends a hot-reload POST request to the running server."""
    url = f"http://127.0.0.1:{port}/api/reload_dataset"
    try:
        req = urllib.request.Request(url, method="POST")
        with urllib.request.urlopen(req, timeout=45) as resp:
            if resp.status == 200:
                raw = resp.read().decode("utf-8")
                try:
                    payload = json.loads(raw)
                except Exception:
                    payload = raw
                logger.info(f"✅ Hot-reloaded Port {port} ({app_name}): {payload}")
                return {"port": port, "name": app_name, "status": "reloaded", "details": payload}
            logger.warning(f"⚠️ Port {port} returned HTTP {resp.status}")
            return {"port": port, "name": app_name, "status": f"http_{resp.status}"}
    except urllib.error.URLError:
        logger.info(f"ℹ️ Port {port} ({app_name}) is offline (changes will load automatically on next launch).")
        return {"port": port, "name": app_name, "status": "offline"}
    except Exception as e:
        logger.warning(f"⚠️ Failed reloading port {port}: {e}")
        return {"port": port, "name": app_name, "status": f"error: {e}"}


def update_pivot_models_if_needed(force: bool = False) -> Dict[str, Any]:
    """Checks the structural swing-pivot & major reversal ML models (V3, V4, and Major Reversal)
    and retrains them if any model file is missing, older than MAX_PIVOT_MODEL_AGE_DAYS, or forced."""
    now_ts = time.time()
    missing = [p.name for p in PIVOT_MODEL_PATHS if not p.exists()]
    stale = []
    for p in PIVOT_MODEL_PATHS:
        if p.exists():
            age_days = (now_ts - p.stat().st_mtime) / 86400.0
            if age_days > MAX_PIVOT_MODEL_AGE_DAYS:
                stale.append(f"{p.name} ({age_days:.1f}d)")

    if not force and not missing and not stale:
        oldest_mtime = min(p.stat().st_mtime for p in PIVOT_MODEL_PATHS)
        trained_dt = dt.datetime.fromtimestamp(oldest_mtime).strftime("%Y-%m-%d %H:%M")
        logger.info(f"✅ All {len(PIVOT_MODEL_PATHS)} structural & major reversal pivot models are fresh (last updated: {trained_dt}).")
        return {"status": "up_to_date", "last_updated": trained_dt}

    reason = "forced" if force else (f"missing={missing}" if missing else f"stale={stale}")
    logger.info(f"🔄 Retraining structural & major reversal pivot models ({reason})...")
    import train_uptrend_pivot_model
    import train_all_pivot_models

    train_uptrend_pivot_model.main()
    train_all_pivot_models.main()
    return {"status": "retrained", "reason": reason}


def get_dataset_timestamps() -> Dict[str, Any]:
    """Inspects latest data date across all modules."""
    spy = datastore.load_bars("SPY")
    spy_latest = spy.index[-1].strftime("%Y-%m-%d") if spy is not None and not spy.empty else None
    rsp = datastore.load_bars("RSP")
    rsp_latest = rsp.index[-1].strftime("%Y-%m-%d") if rsp is not None and not rsp.empty else None

    rs_latest, _, rs_count = update_rs_database.get_db_status()
    qm_latest, _, qm_count = update_qm_database.get_qm_status()

    ep_latest = None
    ep_count = 0
    ep_path = ROOT / "data" / "simulations" / "ep_combined_study_scored.parquet"
    if ep_path.exists():
        try:
            df_ep = pd.read_parquet(ep_path, columns=["date"])
            ep_count = len(df_ep)
            if not df_ep.empty:
                ep_latest = str(df_ep["date"].max())
        except Exception:
            pass

    opt_latest = None
    opt_count = 0
    opt_path = ROOT / "data" / "simulations" / "optimized_ep_strategy_trades.parquet"
    if opt_path.exists():
        try:
            df_opt = pd.read_parquet(opt_path, columns=["entry_date"])
            opt_count = len(df_opt)
            if not df_opt.empty:
                opt_latest = str(df_opt["entry_date"].max())
        except Exception:
            pass

    pivot_models_ready = sum(1 for p in PIVOT_MODEL_PATHS if p.exists())
    pivot_models_latest = None
    if pivot_models_ready == len(PIVOT_MODEL_PATHS):
        oldest_mtime = min(p.stat().st_mtime for p in PIVOT_MODEL_PATHS)
        pivot_models_latest = dt.datetime.fromtimestamp(oldest_mtime).strftime("%Y-%m-%d %H:%M")

    t1_latest = None
    t1_count = 0
    wl_path = ROOT / "data" / "user_watchlists.json"
    if wl_path.exists():
        try:
            with open(wl_path, "r", encoding="utf-8") as f:
                wl_data = json.load(f)
            for g in wl_data.get("groups", []):
                if g.get("id") == "wl_tier1" or "tier 1" in str(g.get("name", "")).lower():
                    t1_items = g.get("items", [])
                    t1_count = len(t1_items)
                    if t1_items:
                        first = t1_items[0]
                        t1_latest = f"{first.get('id')} ({first.get('notes', '')})"
                    break
        except Exception:
            pass

    return {
        "spy_bars_latest": spy_latest,
        "rsp_bars_latest": rsp_latest,
        "rs_db_latest": rs_latest,
        "rs_sessions_count": rs_count,
        "ep_study_latest": ep_latest,
        "ep_events_count": ep_count,
        "qm_setups_latest": qm_latest,
        "qm_setups_count": qm_count,
        "opt_strategy_latest": opt_latest,
        "opt_strategy_count": opt_count,
        "pivot_models_ready": f"{pivot_models_ready}/{len(PIVOT_MODEL_PATHS)}",
        "pivot_models_latest": pivot_models_latest,
        "tier1_watchlist_count": t1_count,
        "tier1_watchlist_latest": t1_latest,
    }


def run_pipeline(
    full_bars: bool = True,
    force: bool = False,
    skip_download: bool = False,
    retrain_models: bool = False,
) -> Dict[str, Any]:
    """Runs the complete 7-step daily retrieval, model check, and dataset update sequence."""
    t_start = time.time()
    logger.info("══════════════════════════════════════════════════════════════════════════════")
    logger.info("🚀 STARTING EOD DAILY UNIVERSE RETRIEVAL & UPDATE PIPELINE")
    logger.info("══════════════════════════════════════════════════════════════════════════════")

    summary: Dict[str, Any] = {
        "timestamp": dt.datetime.now().isoformat(),
        "steps": {},
        "server_reloads": {},
        "success": False,
    }

    # Inter-process lock to prevent duplicate concurrent runs
    lock_path = ROOT / "data" / "daily_update.lock"
    lock_file = None
    try:
        import fcntl
        lock_file = open(lock_path, "w")
        fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except (BlockingIOError, IOError):
        logger.warning("⚠️ Another daily update pipeline run is currently in progress. Skipping duplicate concurrent run.")
        summary["error"] = "locked"
        return summary

    try:
        datastore.configure_yfinance_safe()
    except Exception:
        pass

    # STEP 1: Download latest EOD daily bars across ALL universe & ETF tickers
    logger.info(f"▶ STEP 1/9: Downloading incremental daily bars from yfinance (full_universe={full_bars})...")
    t0 = time.time()
    try:
        if not skip_download:
            datastore.update_daily(full=full_bars)
            summary["steps"]["bars_download"] = {"status": "ok", "duration_s": round(time.time() - t0, 1)}
            logger.info(f"✅ Price bars updated in {time.time() - t0:.1f}s.")
        else:
            logger.info("⏭️ Skipped bar download as requested.")
            summary["steps"]["bars_download"] = {"status": "skipped"}
    except Exception as e:
        logger.error(f"⚠️ Error downloading price bars: {e}. Continuing with existing datastore...")
        summary["steps"]["bars_download"] = {"status": "error", "error": str(e)}

    # STEP 2: Update Institutional RS Database
    logger.info("▶ STEP 2/9: Synchronizing Institutional RS Database (Port 8786)...")
    t0 = time.time()
    try:
        rs_updated = update_rs_database.update_database(force=force)
        summary["steps"]["rs_database"] = {
            "status": "updated" if rs_updated else "up_to_date",
            "duration_s": round(time.time() - t0, 1),
        }
        logger.info(f"✅ RS Database step completed in {time.time() - t0:.1f}s.")
    except Exception as e:
        logger.error(f"❌ Error updating RS Database: {e}")
        summary["steps"]["rs_database"] = {"status": "error", "error": str(e)}

    # STEP 3: Update EP Historical Study Dataset (Port 8782)
    logger.info("▶ STEP 3/9: Scanning fresh EPs, V2 conviction models & simulations (Port 8782)...")
    t0 = time.time()
    try:
        ep_updater.update_pipeline(skip_download=True, full_download=False, dry_run=False)
        summary["steps"]["ep_study"] = {"status": "ok", "duration_s": round(time.time() - t0, 1)}
        logger.info(f"✅ EP Study step completed in {time.time() - t0:.1f}s.")
    except Exception as e:
        logger.error(f"❌ Error updating EP Study dataset: {e}")
        summary["steps"]["ep_study"] = {"status": "error", "error": str(e)}

    # STEP 4: Update QM Setups Database & EP Cross-References (Port 8785)
    logger.info("▶ STEP 4/9: Mining QM Setups & cross-referencing EP igniters (Port 8785)...")
    t0 = time.time()
    try:
        qm_updated = update_qm_database.run_update(force=force)
        summary["steps"]["qm_setups"] = {
            "status": "updated" if qm_updated else "up_to_date",
            "duration_s": round(time.time() - t0, 1),
        }
        logger.info(f"✅ QM Setups step completed in {time.time() - t0:.1f}s.")
    except Exception as e:
        logger.error(f"❌ Error updating QM Setups: {e}")
        summary["steps"]["qm_setups"] = {"status": "error", "error": str(e)}

    # STEP 5: Update Optimized EP Strategy Dataset (Port 8787)
    logger.info("▶ STEP 5/9: Synchronizing Optimized EP Strategy dataset (Port 8787)...")
    t0 = time.time()
    try:
        sim_optimized_ep_strategy.run_optimization()
        summary["steps"]["optimized_ep_strategy"] = {
            "status": "ok",
            "duration_s": round(time.time() - t0, 1),
        }
        logger.info(f"✅ Optimized EP Strategy step completed in {time.time() - t0:.1f}s.")
    except Exception as e:
        logger.error(f"❌ Error updating Optimized EP Strategy: {e}")
        summary["steps"]["optimized_ep_strategy"] = {"status": "error", "error": str(e)}

    # STEP 6: Update Sector & Thematic Momentum Engine (Port 8783)
    logger.info("▶ STEP 6/9: Updating Sector & Thematic Momentum Engine (Port 8783)...")
    t0 = time.time()
    try:
        cutoff_date = (dt.datetime.now() - dt.timedelta(days=45)).strftime("%Y-%m-%d")
        build_perf_history.build(since=cutoff_date)
        thematic_engine.get_thematic_engine(force_rebuild=True)
        summary["steps"]["thematic_engine"] = {
            "status": "ok",
            "duration_s": round(time.time() - t0, 1),
        }
        logger.info(f"✅ Thematic Momentum Engine updated in {time.time() - t0:.1f}s.")
    except Exception as e:
        logger.error(f"❌ Error updating Thematic Momentum Engine: {e}")
        summary["steps"]["thematic_engine"] = {"status": "error", "error": str(e)}

    # STEP 7: Verify / Retrain the 4 Structural Swing-Pivot ML Models (Port 8789)
    logger.info("▶ STEP 7/9: Verifying Structural Swing-Pivot ML Models (Port 8789)...")
    t0 = time.time()
    try:
        pm_res = update_pivot_models_if_needed(force=retrain_models)
        pm_res["duration_s"] = round(time.time() - t0, 1)
        summary["steps"]["pivot_models"] = pm_res
    except Exception as e:
        logger.error(f"❌ Error verifying/updating Structural Pivot Models: {e}")
        summary["steps"]["pivot_models"] = {"status": "error", "error": str(e)}

    # STEP 8: Synchronize Tier 1 EP Focus Watchlist (Port 8789)
    logger.info("▶ STEP 8/9: Synchronizing 8789 Tier 1 EP Focus Watchlist with latest EPs...")
    t0 = time.time()
    try:
        wl_res = serve_watchlist.sync_tier1_ep_watchlist(max_items=20)
        wl_res["duration_s"] = round(time.time() - t0, 1)
        summary["steps"]["tier1_watchlist"] = wl_res
        logger.info(
            f"✅ Tier 1 EP Focus Watchlist updated: {wl_res.get('total_items', 0)} stocks "
            f"(added: {wl_res.get('new_items_added', 0)}, latest: {wl_res.get('latest_ep_symbol')} on {wl_res.get('latest_ep_date')})."
        )
    except Exception as e:
        logger.error(f"❌ Error synchronizing Tier 1 EP Focus Watchlist: {e}")
        summary["steps"]["tier1_watchlist"] = {"status": "error", "error": str(e)}

    # STEP 8b: Generate & Export Martin Luk Watchlists (Port 8789 / TradingView Exports)
    logger.info("▶ STEP 8b: Generating Martin Luk Watchlists (Lead, Mediocre, Lag, Potent, Long/Short)...")
    t0 = time.time()
    try:
        import build_luk_watchlists
        luk_res = build_luk_watchlists.run_luk_pipeline()
        luk_duration = round(time.time() - t0, 1)
        summary["steps"]["martin_luk_watchlists"] = {
            "status": "ok",
            "duration_s": luk_duration,
            "counts": luk_res.get("counts", {}),
            "market_regime": luk_res.get("market_regime", {}),
        }
        logger.info(
            f"✅ Martin Luk Watchlists updated in {luk_duration}s: "
            f"Long: {luk_res['counts'].get('consider_long', 0)}, Short: {luk_res['counts'].get('consider_short', 0)}, "
            f"Regime: {luk_res['market_regime'].get('regime')} ({luk_res['market_regime'].get('breadth_ratio')}%)"
        )
    except Exception as e:
        logger.error(f"❌ Error generating Martin Luk Watchlists: {e}")
        summary["steps"]["martin_luk_watchlists"] = {"status": "error", "error": str(e)}

    # STEP 9: Hot-reload active servers across all 8 ports
    logger.info("▶ STEP 9/9: Notifying live dashboard applications (8780, 8782, 8783, 8785, 8786, 8787, 8789, 8790)...")
    for port, app_name in TARGET_SERVERS:
        summary["server_reloads"][str(port)] = reload_server(port, app_name)

    elapsed_total = round(time.time() - t_start, 1)
    summary["duration_total_s"] = elapsed_total
    summary["success"] = True

    logger.info("══════════════════════════════════════════════════════════════════════════════")
    logger.info(f"🎉 DAILY RETRIEVAL & UPDATE PIPELINE COMPLETED IN {elapsed_total}s")
    logger.info("══════════════════════════════════════════════════════════════════════════════")
    if lock_file is not None:
        try:
            import fcntl
            fcntl.flock(lock_file, fcntl.LOCK_UN)
            lock_file.close()
        except Exception:
            pass
    return summary


def get_next_run_time(
    target_time_str: str = "16:45",
    now_et: Optional[dt.datetime] = None,
) -> dt.datetime:
    """Calculates the next scheduled execution time in US/Eastern."""
    tz = ZoneInfo("America/New_York")
    if now_et is None:
        now_et = dt.datetime.now(tz)

    hour, minute = map(int, target_time_str.split(":"))
    candidate_date = now_et.date()
    target_dt = dt.datetime(
        candidate_date.year,
        candidate_date.month,
        candidate_date.day,
        hour,
        minute,
        tzinfo=tz,
    )

    # If today is a trading day and target_dt is in the future, schedule today
    if trading_calendar.is_trading_day(candidate_date) and target_dt > now_et:
        return target_dt

    # Otherwise step forward day by day until finding the next valid exchange trading day
    while True:
        candidate_date += dt.timedelta(days=1)
        if trading_calendar.is_trading_day(candidate_date):
            return dt.datetime(
                candidate_date.year,
                candidate_date.month,
                candidate_date.day,
                hour,
                minute,
                tzinfo=tz,
            )


def is_daemon_running() -> Tuple[bool, Optional[int]]:
    """Checks if updater daemon is currently running."""
    if not PID_FILE.exists():
        return False, None
    try:
        pid_str = PID_FILE.read_text().strip()
        if not pid_str:
            return False, None
        pid = int(pid_str)
        os.kill(pid, 0)
        return True, pid
    except (ProcessLookupError, ValueError):
        # Stale PID file
        try:
            PID_FILE.unlink(missing_ok=True)
        except Exception:
            pass
        return False, None
    except PermissionError:
        # Process exists but owned by another user
        return True, pid


def stop_daemon() -> bool:
    """Sends SIGTERM to running daemon and cleans up PID file."""
    running, pid = is_daemon_running()
    if not running or pid is None:
        print("ℹ️ No daily updater daemon is currently running.")
        return True

    print(f"🛑 Stopping daily updater daemon (PID: {pid})...")
    try:
        os.kill(pid, signal.SIGTERM)
        # Wait up to 5 seconds for clean exit
        for _ in range(50):
            time.sleep(0.1)
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                break
        PID_FILE.unlink(missing_ok=True)
        print("✅ Daily updater daemon stopped successfully.")
        return True
    except Exception as e:
        print(f"⚠️ Error stopping daemon PID {pid}: {e}")
        return False


def run_daemon(
    target_time_str: str = "16:45",
    run_now: bool = False,
    full_bars: bool = True,
    force: bool = False,
    retrain_models: bool = False,
) -> None:
    """Runs the persistent background daily updater loop."""
    running, existing_pid = is_daemon_running()
    if running:
        print(f"❌ Error: Daily updater is already running (PID: {existing_pid}).")
        print("Run `daily_update.py --stop` to terminate the active daemon first.")
        sys.exit(1)

    # Write current PID
    current_pid = os.getpid()
    PID_FILE.write_text(str(current_pid))
    # In daemon mode, log exclusively to file handler to prevent double-writes under nohup
    setup_logger(log_to_stdout=False)

    logger.info(f"🚀 Daily Updater Daemon initialized (PID: {current_pid}).")
    logger.info(f"Target Schedule: {target_time_str} US/Eastern on trading days.")
    logger.info(f"Logging to: {LOG_FILE}")

    _stop_flag = False

    def _handle_exit_signal(sig, frame):
        nonlocal _stop_flag
        logger.info(f"🛑 Received termination signal {sig}. Exiting gracefully...")
        _stop_flag = True

    signal.signal(signal.SIGTERM, _handle_exit_signal)
    signal.signal(signal.SIGINT, _handle_exit_signal)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)

    try:
        if run_now:
            logger.info("⚡ Immediate update requested (--now). Running pipeline now...")
            run_pipeline(full_bars=full_bars, force=force, retrain_models=retrain_models)

        tz = ZoneInfo("America/New_York")
        while not _stop_flag:
            now_et = dt.datetime.now(tz)
            next_run = get_next_run_time(target_time_str, now_et=now_et)
            wait_seconds = (next_run - now_et).total_seconds()
            hours_wait = wait_seconds / 3600.0

            logger.info(
                f"⏰ Next scheduled run: {next_run.strftime('%Y-%m-%d %H:%M:%S %Z')} "
                f"({hours_wait:.2f} hours from now)."
            )

            # Sleep in short increments of 5 seconds to remain responsive to SIGTERM
            while wait_seconds > 0 and not _stop_flag:
                sleep_chunk = min(wait_seconds, 5.0)
                time.sleep(sleep_chunk)
                now_et = dt.datetime.now(tz)
                wait_seconds = (next_run - now_et).total_seconds()

            if _stop_flag:
                break

            logger.info(f"🔔 Target time reached ({target_time_str} ET). Launching daily update...")
            try:
                run_pipeline(full_bars=full_bars, force=force, retrain_models=retrain_models)
            except Exception as e:
                logger.error(f"❌ Unhandled exception during scheduled update: {e}", exc_info=True)

            # Pause 60 seconds after execution to prevent immediate re-trigger within same minute
            time.sleep(60)

    finally:
        PID_FILE.unlink(missing_ok=True)
        logger.info("👋 Daily updater daemon stopped and PID file cleared.")


def main():
    parser = argparse.ArgumentParser(
        description="Daily Universe Retrieval & Multi-App Update Orchestrator (Ports 8782, 8785, 8786, 8787, 8789)"
    )
    parser.add_argument("--daemon", action="store_true", help="Run as scheduled background daemon")
    parser.add_argument("--once", action="store_true", help="Execute single update cycle immediately and exit")
    parser.add_argument("--now", action="store_true", help="Execute update immediately before scheduling in daemon mode")
    parser.add_argument("--status", action="store_true", help="Check daemon status and dataset timestamps")
    parser.add_argument("--stop", action="store_true", help="Stop running daily updater daemon")
    parser.add_argument("--check", action="store_true", help="Inspect dataset timestamps and status without running updates")
    parser.add_argument("--time", type=str, default="16:45", help="Target scheduled time in HH:MM ET (default: 16:45)")
    parser.add_argument("--full-bars", action="store_true", default=True, help="Update all universe price bars (default: True)")
    parser.add_argument("--active-only", action="store_true", help="Update only active liquid subset instead of full universe")
    parser.add_argument("--retrain-models", action="store_true", help="Force retrain of the 4 structural swing-pivot ML models")
    parser.add_argument("--force", action="store_true", help="Force recalculation across all databases")
    parser.add_argument("--sync-tier1", action="store_true", help="Synchronize the 8789 app's Tier 1 EP focus watchlist immediately and exit")
    args = parser.parse_args()
    use_full_bars = not args.active_only

    if args.stop:
        success = stop_daemon()
        sys.exit(0 if success else 1)

    if args.sync_tier1:
        setup_logger(log_to_stdout=True)
        res = serve_watchlist.sync_tier1_ep_watchlist(max_items=20)
        logger.info(
            f"✅ Tier 1 EP Focus Watchlist synchronized: {res.get('total_items', 0)} stocks "
            f"(added: {res.get('new_items_added', 0)}, updated: {res.get('existing_items_updated', 0)}, "
            f"latest: {res.get('latest_ep_symbol')} on {res.get('latest_ep_date')})."
        )
        reload_server(8789, "Universal Chart Viewer & Watchlist Studio")
        sys.exit(0)

    if args.status or args.check:
        running, pid = is_daemon_running()
        ts = get_dataset_timestamps()
        print("══════════════════════════════════════════════════════════════════════════════")
        print(" 📊 INSTITUTIONAL DAILY UPDATER STATUS & DATASET TIMESTAMPS")
        print("══════════════════════════════════════════════════════════════════════════════")
        if running:
            print(f"  • Daemon Status    : 🟢 RUNNING (PID: {pid})")
            next_run = get_next_run_time(args.time)
            print(f"  • Next Scheduled   : {next_run.strftime('%Y-%m-%d %H:%M:%S %Z')}")
        else:
            print("  • Daemon Status    : ⚪ STOPPED")
        print(f"  • Log File         : {LOG_FILE}")
        print("------------------------------------------------------------------------------")
        print(f"  • Datastore (SPY)  : {ts['spy_bars_latest'] or 'None'} | RSP: {ts['rsp_bars_latest'] or 'None'}")
        print(f"  • Port 8786 (RS)   : {ts['rs_db_latest'] or 'None'} ({ts['rs_sessions_count']} daily sessions)")
        print(f"  • Port 8782 (EP)   : {ts['ep_study_latest'] or 'None'} ({ts['ep_events_count']:,} total events)")
        print(f"  • Port 8785 (QM)   : {ts['qm_setups_latest'] or 'None'} ({ts['qm_setups_count']:,} total setups)")
        print(f"  • Port 8789 (ML)   : {ts['pivot_models_ready']} Pivot Models ({ts['pivot_models_latest'] or 'None'})")
        print(f"  • Port 8789 (Tier 1 WL): {ts['tier1_watchlist_count']} stocks (latest: {ts['tier1_watchlist_latest'] or 'None'})")
        print("══════════════════════════════════════════════════════════════════════════════")
        sys.exit(0)

    if args.once:
        setup_logger(log_to_stdout=True)
        res = run_pipeline(full_bars=use_full_bars, force=args.force, retrain_models=args.retrain_models)
        sys.exit(0 if res.get("success") else 1)

    if args.daemon:
        run_daemon(
            target_time_str=args.time,
            run_now=args.now,
            full_bars=use_full_bars,
            force=args.force,
            retrain_models=args.retrain_models,
        )
        sys.exit(0)

    # If no flags provided, show help
    parser.print_help()


if __name__ == "__main__":
    main()
