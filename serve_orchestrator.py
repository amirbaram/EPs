#!/usr/bin/env python3
"""serve_orchestrator.py — Institutional EP Data Orchestrator & Auto-Updater Dashboard (Port 8784).

Provides a comprehensive visual Mission Control for all daily data retrieval pipelines,
model verification, and background automation daemons:
1. Live visual status & start/stop controls for the EOD Daily Updater Daemon.
2. Complete health & freshness matrix across all 5 core databases:
   - Tickers Daily Bars (data/bars/*.parquet)
   - Episodic Pivots (EP) Study & Strategy (ep_combined_study_scored.parquet)
   - Institutional Relative Strength (RS) Database (rs_history/*.parquet)
   - Themes & Sector Performance Database (data/thematic_perf.parquet)
   - ML Pivot Models & Dynamic Trailing Classifiers (data/models/*.pkl)
   - Plus Qullamaggie Momentum (QM) Setups Database (qm_historical_setups.parquet)
3. 1-Click Refresh actions:
   - Run Full Pipeline (all databases + ML check + app reloads)
   - Quick Sync Daily Bars Only
   - Individual database refresh triggers
4. Ecosystem Server Health:
   - Live status & hot-reload controls for all active servers (Ports 8780, 8782, 8783, 8785, 8786, 8787, 8789, 8790).
5. Real-time streaming log console displaying `logs/daily_update.log`.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import math
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template_string, request, Response
from flask.json.provider import DefaultJSONProvider

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
import daily_update
import datastore
import trading_calendar
import update_rs_database
import update_qm_database

PORT = int(os.environ.get("PORT", 8784))
LOG_FILE = ROOT / "logs" / "daily_update.log"
PID_FILE = ROOT / "data" / "daily_updater.pid"

app = Flask(__name__)


class SafeJSONProvider(DefaultJSONProvider):
    def dumps(self, obj, **kwargs):
        def sanitize(o):
            if isinstance(o, float):
                return None if (math.isnan(o) or math.isinf(o)) else o
            elif isinstance(o, dict):
                return {k: sanitize(v) for k, v in o.items()}
            elif isinstance(o, list):
                return [sanitize(v) for v in o]
            elif isinstance(o, tuple):
                return [sanitize(v) for v in o]
            elif isinstance(o, np.generic):
                val = o.item()
                if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
                    return None
                return val
            return o
        return super().dumps(sanitize(obj), **kwargs)


app.json = SafeJSONProvider(app)


@app.after_request
def add_cors_headers(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS, PUT, DELETE"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
    return response

# Global tracking for active background manual jobs
_JOB_LOCK = threading.Lock()
_ACTIVE_JOB: Optional[Dict[str, Any]] = None
_ACTIVE_JOB_PROC: Optional[subprocess.Popen] = None


def _log_to_daily_update(msg: str) -> None:
    """Appends an entry to logs/daily_update.log with Eastern timestamp."""
    try:
        LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        now_str = dt.datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d %H:%M:%S EST")
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(f"[{now_str}] [INFO] {msg}\n")
    except Exception:
        pass


def _execute_job_task(job_type: str, full_bars: bool = False, force: bool = False) -> None:
    """Executes a manual sync job in an isolated subprocess to prevent macOS threading/multiprocessing deadlocks."""
    global _ACTIVE_JOB, _ACTIVE_JOB_PROC
    t0 = time.time()
    py_bin = str(ROOT / ".venv" / "bin" / "python")
    cmd: Optional[List[str]] = None

    try:
        _log_to_daily_update(f"⚡ [MANUAL TRIGGER] Starting task '{job_type}' via Orchestrator...")

        if job_type == "all":
            with _JOB_LOCK:
                if _ACTIVE_JOB:
                    _ACTIVE_JOB["step"] = "Executing full daily update pipeline..."
            cmd = [py_bin, str(ROOT / "daily_update.py"), "--once"]
            if full_bars:
                cmd.append("--full-bars")
            if force:
                cmd.append("--force")

        elif job_type == "bars":
            with _JOB_LOCK:
                if _ACTIVE_JOB:
                    _ACTIVE_JOB["step"] = f"Downloading incremental daily bars (full={full_bars})..."
            cmd = [
                py_bin,
                "-c",
                f"import datastore, daily_update; datastore.update_daily(full={full_bars}); daily_update.reload_server(8789, 'Universal Watchlist Studio')",
            ]

        elif job_type == "rs":
            with _JOB_LOCK:
                if _ACTIVE_JOB:
                    _ACTIVE_JOB["step"] = "Updating Relative Strength (RS) Database..."
            cmd = [py_bin, str(ROOT / "update_rs_database.py")]
            if force:
                cmd.append("--force")

        elif job_type == "ep":
            with _JOB_LOCK:
                if _ACTIVE_JOB:
                    _ACTIVE_JOB["step"] = "Scanning Episodic Pivots & running strategy simulations..."
            cmd = [
                py_bin,
                "-c",
                "import scripts.update_ep_dataset as ep_updater, sim_optimized_ep_strategy, daily_update; "
                "ep_updater.update_pipeline(skip_download=True, full_download=False, dry_run=False); "
                "sim_optimized_ep_strategy.run_optimization(); "
                "daily_update.reload_server(8782, 'Historical EP Review'); "
                "daily_update.reload_server(8783, 'Live EP Tracker'); "
                "daily_update.reload_server(8787, 'Optimized EP Strategy')",
            ]

        elif job_type == "themes":
            with _JOB_LOCK:
                if _ACTIVE_JOB:
                    _ACTIVE_JOB["step"] = "Rebuilding Themes & Sector Momentum Database..."
            cmd = [
                py_bin,
                "-c",
                "import build_perf_history, thematic_engine, daily_update, datetime as dt; "
                "cutoff = (dt.datetime.now() - dt.timedelta(days=45)).strftime('%Y-%m-%d'); "
                "build_perf_history.build(since=cutoff); "
                "thematic_engine.get_thematic_engine(force_rebuild=True); "
                "daily_update.reload_server(8783, 'Live EP Tracker')",
            ]

        elif job_type == "qm":
            with _JOB_LOCK:
                if _ACTIVE_JOB:
                    _ACTIVE_JOB["step"] = "Updating QM Setups & cross-referencing EPs..."
            cmd = [py_bin, str(ROOT / "update_qm_database.py")]
            if force:
                cmd.append("--force")

        elif job_type == "models":
            with _JOB_LOCK:
                if _ACTIVE_JOB:
                    _ACTIVE_JOB["step"] = "Verifying / Retraining ML Pivot Models..."
            cmd = [
                py_bin,
                "-c",
                "import daily_update; daily_update.update_pivot_models_if_needed(force=True); "
                "daily_update.reload_server(8789, 'Universal Watchlist Studio')",
            ]

        elif job_type == "reload_all":
            with _JOB_LOCK:
                if _ACTIVE_JOB:
                    _ACTIVE_JOB["step"] = "Reloading all connected server applications..."
            for port, name in daily_update.TARGET_SERVERS:
                daily_update.reload_server(port, name)
            _log_to_daily_update("✅ All active server applications hot-reloaded.")
            elapsed = round(time.time() - t0, 1)
            _log_to_daily_update(f"🎉 Task '{job_type}' finished successfully in {elapsed}s.")
            return

        if cmd:
            LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
            with open(LOG_FILE, "a", encoding="utf-8") as out:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(ROOT),
                    stdout=out,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                with _JOB_LOCK:
                    _ACTIVE_JOB_PROC = proc

            # Monitor process until termination
            retcode = proc.wait()
            elapsed = round(time.time() - t0, 1)
            if retcode == 0:
                _log_to_daily_update(f"🎉 Task '{job_type}' finished successfully in {elapsed}s.")
            else:
                _log_to_daily_update(f"⚠️ Task '{job_type}' exited with code {retcode} after {elapsed}s.")

    except Exception as e:
        _log_to_daily_update(f"❌ Error during manual task '{job_type}': {e}")
    finally:
        with _JOB_LOCK:
            _ACTIVE_JOB = None
            _ACTIVE_JOB_PROC = None


SCAN_ROOT = Path("/Users/amirbaram/Downloads/scan")

APP_PORT_CONFIGS: Dict[int, Dict[str, Any]] = {
    8780: {
        "name": "Daily Setup Scanner & Point-in-Time Backtester",
        "cwd": SCAN_ROOT,
        "script": "serve.py",
        "script_path": SCAN_ROOT / "serve.py",
        "py_bin": str(SCAN_ROOT / ".venv" / "bin" / "python") if (SCAN_ROOT / ".venv" / "bin" / "python").exists() else sys.executable,
        "args": [],
        "env": {"PORT": "8780"},
    },
    8782: {
        "name": "Historical EP Review & Strategy Backtester",
        "cwd": ROOT,
        "script": "serve_ep.py",
        "script_path": ROOT / "serve_ep.py",
        "py_bin": str(ROOT / ".venv" / "bin" / "python"),
        "args": ["--port", "8782"],
        "env": {},
    },
    8783: {
        "name": "EP Live Follow-Through Tracker",
        "cwd": ROOT,
        "script": "serve_ep_tracker.py",
        "script_path": ROOT / "serve_ep_tracker.py",
        "py_bin": str(ROOT / ".venv" / "bin" / "python"),
        "args": ["--port", "8783"],
        "env": {},
    },
    8785: {
        "name": "QM Setup & EP Cross-Reference Explorer",
        "cwd": ROOT,
        "script": "serve_qm.py",
        "script_path": ROOT / "serve_qm.py",
        "py_bin": str(ROOT / ".venv" / "bin" / "python"),
        "args": ["--port", "8785"],
        "env": {},
    },
    8786: {
        "name": "Institutional RS Universe Explorer",
        "cwd": ROOT,
        "script": "serve_rs.py",
        "script_path": ROOT / "serve_rs.py",
        "py_bin": str(ROOT / ".venv" / "bin" / "python"),
        "args": ["--port", "8786"],
        "env": {},
    },
    8787: {
        "name": "Optimized EP Strategy Explorer",
        "cwd": ROOT,
        "script": "serve_optimized_ep.py",
        "script_path": ROOT / "serve_optimized_ep.py",
        "py_bin": str(ROOT / ".venv" / "bin" / "python"),
        "args": [],
        "env": {},
    },
    8789: {
        "name": "Universal Chart Viewer, Ratio Analyzer & Watchlist Studio",
        "cwd": ROOT,
        "script": "serve_watchlist.py",
        "script_path": ROOT / "serve_watchlist.py",
        "py_bin": str(ROOT / ".venv" / "bin" / "python"),
        "args": ["--port", "8789"],
        "env": {},
    },
    8790: {
        "name": "ML Pivot Ground-Truth Inspector & Training Data Explorer",
        "cwd": ROOT,
        "script": "serve_training_pivots.py",
        "script_path": ROOT / "serve_training_pivots.py",
        "py_bin": str(ROOT / ".venv" / "bin" / "python"),
        "args": ["--port", "8790"],
        "env": {},
    },
    8791: {
        "name": "LBR & Shannon Quantitative Screener & Playbook Studio",
        "cwd": ROOT,
        "script": "serve_lbr.py",
        "script_path": ROOT / "serve_lbr.py",
        "py_bin": str(ROOT / ".venv" / "bin" / "python"),
        "args": ["--port", "8791"],
        "env": {},
    },
    8792: {
        "name": "Martin Luk 5-Layer Stock Selection & Watchlist Studio",
        "cwd": ROOT,
        "script": "serve_luk.py",
        "script_path": ROOT / "serve_luk.py",
        "py_bin": str(ROOT / ".venv" / "bin" / "python"),
        "args": [],
        "env": {"PORT": "8792"},
    },
    8793: {
        "name": "Quantitative Trend, ATH & EMA Alignment Screener",
        "cwd": ROOT,
        "script": "serve_custom_scanner.py",
        "script_path": ROOT / "serve_custom_scanner.py",
        "py_bin": str(ROOT / ".venv" / "bin" / "python"),
        "args": ["--port", "8793"],
        "env": {},
    },
    8794: {
        "name": "Theme & Industry TradingView Watchlist Exporter",
        "cwd": ROOT,
        "script": "serve_themes.py",
        "script_path": ROOT / "serve_themes.py",
        "py_bin": str(ROOT / ".venv" / "bin" / "python"),
        "args": ["--port", "8794"],
        "env": {},
    },
}

APP_PORT_SCRIPTS: Dict[int, str] = {k: v["script"] for k, v in APP_PORT_CONFIGS.items()}


def get_pid_on_port(port: int) -> Optional[int]:
    """Finds the PID of the process listening on a given port."""
    try:
        res = subprocess.run(
            ["lsof", "-ti", f"TCP:{port}", "-sTCP:LISTEN"],
            capture_output=True,
            text=True,
            timeout=2.0,
        )
        out = res.stdout.strip()
        if out:
            pids = [int(p) for p in out.split() if p.isdigit()]
            return pids[0] if pids else None
    except Exception:
        pass

    # Fallback: check pgrep for the specific script path
    cfg = APP_PORT_CONFIGS.get(port)
    if cfg and cfg.get("script_path"):
        try:
            res = subprocess.run(["pgrep", "-f", str(cfg["script_path"])], capture_output=True, text=True, timeout=1.5)
            out = res.stdout.strip()
            if out:
                for p in out.split():
                    if p.isdigit() and int(p) != os.getpid():
                        return int(p)
        except Exception:
            pass

    return None


def start_app_server(port: int) -> Dict[str, Any]:
    """Starts the application corresponding to the target port."""
    if port not in APP_PORT_CONFIGS:
        return {"status": "error", "error": f"Unknown port {port}"}

    existing_pid = get_pid_on_port(port)
    if existing_pid:
        return {"status": "already_running", "port": port, "pid": existing_pid}

    cfg = APP_PORT_CONFIGS[port]
    script_path = cfg["script_path"]
    if not script_path.exists():
        return {"status": "error", "error": f"Script {cfg['script']} not found at {script_path}"}

    log_file = ROOT / "logs" / f"server_{port}.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)

    cmd = [cfg["py_bin"], str(script_path)] + cfg.get("args", [])
    proc_env = dict(os.environ)
    proc_env.update(cfg.get("env", {}))

    try:
        with open(log_file, "a", encoding="utf-8") as out:
            proc = subprocess.Popen(
                cmd,
                cwd=str(cfg["cwd"]),
                env=proc_env,
                stdout=out,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )

        # Poll briefly to confirm binding (ports like 8780 or 8789 load large datasets to RAM)
        for _ in range(25):
            time.sleep(0.2)
            pid = get_pid_on_port(port)
            if pid:
                _log_to_daily_update(f"🚀 Started {cfg['name']} on Port {port} (PID: {pid}).")
                return {"status": "started", "port": port, "pid": pid, "script": cfg["script"]}

        _log_to_daily_update(f"🚀 Launching {cfg['name']} on Port {port} (PID: {proc.pid})...")
        return {"status": "starting", "port": port, "pid": proc.pid, "script": cfg["script"]}
    except Exception as e:
        return {"status": "error", "port": port, "error": str(e)}


def _is_process_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def stop_app_server(port: int) -> Dict[str, Any]:
    """Stops the application process running on the target port."""
    if port == PORT:
        return {"status": "error", "port": port, "error": "Cannot stop the Orchestrator itself via app controls"}

    cfg = APP_PORT_CONFIGS.get(port, {})
    app_name = cfg.get("name", APP_PORT_SCRIPTS.get(port, f"Port {port}"))
    target_pids = set()

    pid = get_pid_on_port(port)
    if pid:
        target_pids.add(pid)

    # Also search by script name or path (crucial for 8780 scanner or hung processes)
    script_path = cfg.get("script_path")
    script_name = cfg.get("script")
    search_terms = []
    if script_path:
        search_terms.append(str(script_path))
    if script_name:
        search_terms.append(script_name)

    for term in search_terms:
        try:
            res = subprocess.run(["pgrep", "-f", term], capture_output=True, text=True, timeout=2.0)
            if res.stdout.strip():
                for p in res.stdout.strip().split():
                    if p.isdigit():
                        ip = int(p)
                        if ip != os.getpid():
                            target_pids.add(ip)
        except Exception:
            pass

    if not target_pids:
        return {"status": "not_running", "port": port}

    try:
        # First send SIGTERM
        for p in list(target_pids):
            try:
                os.kill(p, signal.SIGTERM)
            except ProcessLookupError:
                target_pids.discard(p)

        for _ in range(8):
            time.sleep(0.2)
            remaining = [p for p in target_pids if _is_process_alive(p)]
            if not remaining and not get_pid_on_port(port):
                _log_to_daily_update(f"🛑 Stopped {app_name} on Port {port} (PIDs: {list(target_pids)}).")
                return {"status": "stopped", "port": port, "pid": list(target_pids)[0]}

        # Force kill any stubborn processes still running
        for p in list(target_pids):
            try:
                os.kill(p, signal.SIGKILL)
            except ProcessLookupError:
                pass

        _log_to_daily_update(f"🛑 Force killed {app_name} on Port {port} (PIDs: {list(target_pids)}).")
        return {"status": "stopped", "port": port, "pid": list(target_pids)[0]}
    except Exception as e:
        return {"status": "error", "port": port, "error": str(e)}


def restart_app_server(port: int) -> Dict[str, Any]:
    """Stops and restarts the application on the target port."""
    stop_app_server(port)
    time.sleep(0.5)
    return start_app_server(port)


def reload_app_server(port: int) -> Dict[str, Any]:
    """Sends hot-reload signal to target application, returning status."""
    app_name = dict(daily_update.TARGET_SERVERS).get(port, f"Port {port}")
    pid = get_pid_on_port(port)
    if not pid:
        return {
            "status": "offline",
            "port": port,
            "name": app_name,
            "message": f"Port {port} ({app_name}) is currently offline. Click 'Start App' to launch it."
        }
    return daily_update.reload_server(port, app_name)


def _get_ecosystem_servers_status() -> List[Dict[str, Any]]:
    """Checks the live HTTP connectivity of all target dashboard servers."""
    results = []
    for port, name in daily_update.TARGET_SERVERS:
        url = f"http://127.0.0.1:{port}"
        online = False
        latency_ms = None
        pid = get_pid_on_port(port)
        try:
            t0 = time.time()
            req = urllib.request.Request(url, method="GET")
            with urllib.request.urlopen(req, timeout=1.5) as resp:
                if resp.status in (200, 302):
                    online = True
                    latency_ms = round((time.time() - t0) * 1000, 1)
        except Exception:
            online = False

        results.append({
            "port": port,
            "name": name,
            "url": url,
            "online": online,
            "pid": pid,
            "latency_ms": latency_ms,
        })
    return results


def _get_complete_system_telemetry() -> Dict[str, Any]:
    """Compiles comprehensive status of daemon, databases, and servers."""
    tz = ZoneInfo("America/New_York")
    now_et = dt.datetime.now(tz)
    now_et_str = now_et.strftime("%Y-%m-%d %H:%M:%S ET")

    # 1. Daemon Status
    is_running, pid = daily_update.is_daemon_running()
    target_time_str = "16:45"
    next_run_dt = daily_update.get_next_run_time(target_time_str, now_et=now_et)
    time_diff = next_run_dt - now_et
    total_seconds = max(0, int(time_diff.total_seconds()))
    days, rem = divmod(total_seconds, 86400)
    hours, rem = divmod(rem, 3600)
    minutes, _ = divmod(rem, 60)
    if days > 0:
        countdown_str = f"{days}d {hours}h {minutes}m"
    elif hours > 0:
        countdown_str = f"{hours}h {minutes}m"
    else:
        countdown_str = f"{minutes}m"

    daemon_info = {
        "is_running": is_running,
        "pid": pid,
        "target_time": f"{target_time_str} ET",
        "next_run_dt": next_run_dt.strftime("%A, %b %d, %Y at %H:%M ET"),
        "countdown": countdown_str,
        "seconds_until_run": total_seconds,
    }

    # 2. Dataset Timestamps
    ts = daily_update.get_dataset_timestamps()

    # Determine expected latest settled trading day
    candidate = now_et.date()
    if now_et.time() < dt.time(16, 15) or not trading_calendar.is_trading_day(candidate):
        while True:
            candidate -= dt.timedelta(days=1)
            if trading_calendar.is_trading_day(candidate):
                break
    expected_eod = candidate.strftime("%Y-%m-%d")

    # Assess status per database
    bars_latest = ts.get("spy_bars_latest")
    bars_up_to_date = bool(bars_latest and bars_latest >= expected_eod)

    rs_latest = ts.get("rs_db_latest")
    rs_up_to_date = bool(rs_latest and rs_latest >= expected_eod)

    ep_latest = ts.get("ep_study_latest")
    ep_up_to_date = bool(ep_latest and ep_latest >= expected_eod)

    qm_latest = ts.get("qm_setups_latest")
    qm_up_to_date = bool(qm_latest and qm_latest >= expected_eod)

    # 3. Active manual job
    with _JOB_LOCK:
        active_job = dict(_ACTIVE_JOB) if _ACTIVE_JOB else None

    # 4. Connected Servers
    servers = _get_ecosystem_servers_status()

    # 5. Log file info
    log_size_kb = round(LOG_FILE.stat().st_size / 1024, 1) if LOG_FILE.exists() else 0.0
    log_mtime = (
        dt.datetime.fromtimestamp(LOG_FILE.stat().st_mtime, tz=tz).strftime("%Y-%m-%d %H:%M:%S ET")
        if LOG_FILE.exists()
        else None
    )

    return {
        "status": "ok",
        "now_et": now_et_str,
        "expected_eod": expected_eod,
        "daemon": daemon_info,
        "active_job": active_job,
        "databases": {
            "bars": {
                "name": "Tickers Daily Bars",
                "path": "data/bars/*.parquet",
                "latest_date": bars_latest,
                "expected_date": expected_eod,
                "is_up_to_date": bars_up_to_date,
                "details": f"SPY: {bars_latest or 'N/A'} | RSP: {ts.get('rsp_bars_latest') or 'N/A'}",
            },
            "ep": {
                "name": "Episodic Pivots (EP) Study & Strategy",
                "path": "data/simulations/ep_combined_study_scored.parquet",
                "latest_date": ep_latest,
                "expected_date": expected_eod,
                "is_up_to_date": ep_up_to_date,
                "details": f"{ts.get('ep_events_count', 0):,} events | Strategy Trades: {ts.get('opt_strategy_count', 0):,}",
            },
            "rs": {
                "name": "Institutional RS Universe Database",
                "path": "data/rs_history/rs_*.parquet",
                "latest_date": rs_latest,
                "expected_date": expected_eod,
                "is_up_to_date": rs_up_to_date,
                "details": f"{ts.get('rs_sessions_count', 0):,} daily sessions (10-Yr)",
            },
            "themes": {
                "name": "Themes & Sector Momentum Database",
                "path": "data/thematic_perf.parquet",
                "latest_date": rs_latest,
                "expected_date": expected_eod,
                "is_up_to_date": rs_up_to_date,
                "details": "85 Themes & Sectors tracking relative rotation & leaders",
            },
            "models": {
                "name": "ML Pivot Models & Dynamic Trailers",
                "path": "data/models/*.pkl",
                "latest_date": ts.get("pivot_models_latest"),
                "expected_date": expected_eod,
                "is_up_to_date": True,
                "details": f"{ts.get('pivot_models_ready')} Models Ready (V3, V4, Major Reversals, Climax)",
            },
            "qm": {
                "name": "QM Setups & EP Cross-References",
                "path": "data/simulations/qm_historical_setups.parquet",
                "latest_date": qm_latest,
                "expected_date": expected_eod,
                "is_up_to_date": qm_up_to_date,
                "details": f"{ts.get('qm_setups_count', 0):,} setups mined",
            },
        },
        "servers": servers,
        "log_telemetry": {
            "size_kb": log_size_kb,
            "last_write": log_mtime,
        },
    }


# ==============================================================================
# FLASK ROUTES
# ==============================================================================

@app.route("/")
def index():
    return render_template_string(DASHBOARD_HTML)


@app.route("/api/status")
def api_status():
    return jsonify(_get_complete_system_telemetry())


@app.route("/api/daemon/start", methods=["POST"])
def api_daemon_start():
    running, pid = daily_update.is_daemon_running()
    if running:
        return jsonify({"status": "already_running", "pid": pid})

    try:
        py_bin = str(ROOT / ".venv" / "bin" / "python")
        script = str(ROOT / "daily_update.py")
        cmd = [py_bin, script, "--daemon", "--full-bars"]
        
        LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(LOG_FILE, "a", encoding="utf-8") as out:
            p = subprocess.Popen(
                cmd,
                cwd=str(ROOT),
                stdout=out,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        
        # Give it a second to initialize PID file
        time.sleep(1.0)
        _log_to_daily_update(f"🚀 Started Daily Updater Daemon from Orchestrator (PID: {p.pid}).")
        return jsonify({"status": "started", "pid": p.pid})
    except Exception as e:
        return jsonify({"status": "error", "error": str(e)}), 500


@app.route("/api/daemon/stop", methods=["POST"])
def api_daemon_stop():
    success = daily_update.stop_daemon()
    _log_to_daily_update("🛑 Daily Updater Daemon stopped via Orchestrator.")
    return jsonify({"status": "stopped" if success else "failed"})


@app.route("/api/run_pipeline", methods=["POST"])
def api_run_pipeline():
    global _ACTIVE_JOB
    data = request.get_json(silent=True) or {}
    job_type = str(data.get("job_type", "all"))
    full_bars = bool(data.get("full_bars", False))
    force = bool(data.get("force", False))

    with _JOB_LOCK:
        if _ACTIVE_JOB is not None:
            return jsonify({
                "status": "busy",
                "message": f"Task '{_ACTIVE_JOB.get('type')}' is currently running. Please wait for it to complete.",
                "active_job": _ACTIVE_JOB,
            }), 409

        _ACTIVE_JOB = {
            "type": job_type,
            "step": f"Initializing task '{job_type}'...",
            "started_at": dt.datetime.now().strftime("%H:%M:%S"),
            "full_bars": full_bars,
        }

    t = threading.Thread(
        target=_execute_job_task,
        args=(job_type, full_bars, force),
        daemon=True,
    )
    t.start()

    return jsonify({"status": "started", "job_type": job_type})


@app.route("/api/job/cancel", methods=["POST"])
def api_job_cancel():
    global _ACTIVE_JOB, _ACTIVE_JOB_PROC
    with _JOB_LOCK:
        if _ACTIVE_JOB is None:
            return jsonify({"status": "no_job", "message": "No active job is running."})

        cancelled_job = dict(_ACTIVE_JOB)
        proc = _ACTIVE_JOB_PROC
        if proc is not None:
            try:
                proc.terminate()
                time.sleep(0.3)
                if proc.poll() is None:
                    proc.kill()
            except Exception as e:
                _log_to_daily_update(f"⚠️ Error terminating job process: {e}")

        _ACTIVE_JOB = None
        _ACTIVE_JOB_PROC = None

    _log_to_daily_update(f"🛑 Job '{cancelled_job.get('type')}' was cancelled by user.")
    return jsonify({"status": "cancelled", "job": cancelled_job})


@app.route("/api/reload_server", methods=["POST"])
def api_reload_server():
    data = request.get_json(silent=True) or {}
    port = int(data.get("port") or request.args.get("port", 0))
    if not port:
        return jsonify({"status": "error", "error": "Missing port"}), 400
    res = reload_app_server(port)
    return jsonify(res)


@app.route("/api/start_server", methods=["POST"])
def api_start_server():
    data = request.get_json(silent=True) or {}
    port = int(data.get("port") or request.args.get("port", 0))
    if not port:
        return jsonify({"status": "error", "error": "Missing port"}), 400
    res = start_app_server(port)
    return jsonify(res)


@app.route("/api/stop_server", methods=["POST"])
def api_stop_server():
    data = request.get_json(silent=True) or {}
    port = int(data.get("port") or request.args.get("port", 0))
    if not port:
        return jsonify({"status": "error", "error": "Missing port"}), 400
    res = stop_app_server(port)
    return jsonify(res)


@app.route("/api/restart_server", methods=["POST"])
def api_restart_server():
    data = request.get_json(silent=True) or {}
    port = int(data.get("port") or request.args.get("port", 0))
    if not port:
        return jsonify({"status": "error", "error": "Missing port"}), 400
    res = restart_app_server(port)
    return jsonify(res)


@app.route("/api/start_all_servers", methods=["POST"])
def api_start_all_servers():
    started = []
    already_online = []
    for port, name in daily_update.TARGET_SERVERS:
        if not get_pid_on_port(port):
            res = start_app_server(port)
            started.append({"port": port, "name": name, "result": res})
        else:
            already_online.append(port)
    return jsonify({"status": "ok", "started": started, "already_online": already_online})


@app.route("/api/reload_all_servers", methods=["POST"])
def api_reload_all_servers():
    results = {}
    for port, name in daily_update.TARGET_SERVERS:
        results[str(port)] = reload_app_server(port)
    return jsonify({"status": "ok", "results": results})


@app.route("/api/stop_all_servers", methods=["POST"])
def api_stop_all_servers():
    stopped = []
    already_offline = []
    for port, name in daily_update.TARGET_SERVERS:
        if port == PORT:
            continue
        pid = get_pid_on_port(port)
        if pid:
            res = stop_app_server(port)
            stopped.append({"port": port, "name": name, "result": res})
        else:
            already_offline.append({"port": port, "name": name})
    return jsonify({"status": "ok", "stopped": stopped, "already_offline": already_offline})


@app.route("/api/logs")
def api_logs():
    lines_count = int(request.args.get("lines", 150))
    if not LOG_FILE.exists():
        return jsonify({"status": "ok", "lines": ["Log file empty or not created yet."]})

    try:
        with open(LOG_FILE, "r", encoding="utf-8", errors="replace") as f:
            all_lines = f.readlines()
        tail_lines = all_lines[-lines_count:]
        return jsonify({
            "status": "ok",
            "lines": [l.rstrip("\r\n") for l in tail_lines],
            "total_lines": len(all_lines),
        })
    except Exception as e:
        return jsonify({"status": "error", "error": str(e), "lines": []}), 500


# ==============================================================================
# EMBEDDED DASHBOARD HTML & CLIENT-SIDE JS
# ==============================================================================

DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>⚡ EP System Data Orchestrator & Auto-Updater Control Center</title>
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <link rel="icon" href="data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100'><circle cx='50' cy='50' r='45' fill='%23090d16' stroke='%2306b6d4' stroke-width='6'/><path d='M30 65 L45 35 L58 48 L75 25' stroke='%23f59e0b' stroke-width='6' fill='none' stroke-linecap='round'/></svg>">
  <style>
    :root {
      --bg: #070a12;
      --card-bg: rgba(15, 23, 42, 0.75);
      --card-border: rgba(255, 255, 255, 0.08);
      --text-main: #f8fafc;
      --text-dim: #94a3b8;
      --text-muted: #64748b;
      --cyan: #06b6d4;
      --cyan-glow: rgba(6, 182, 212, 0.25);
      --gold: #f59e0b;
      --green: #10b981;
      --green-glow: rgba(16, 185, 129, 0.2);
      --red: #ef4444;
      --red-glow: rgba(239, 68, 68, 0.2);
      --blue: #3b82f6;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
      background: var(--bg);
      background-image: 
        radial-gradient(circle at 15% 20%, rgba(6, 182, 212, 0.07) 0%, transparent 45%),
        radial-gradient(circle at 85% 80%, rgba(245, 158, 11, 0.05) 0%, transparent 45%);
      color: var(--text-main);
      padding: 24px;
      min-height: 100vh;
    }
    .container {
      max-width: 1400px;
      margin: 0 auto;
      display: flex;
      flex-direction: column;
      gap: 24px;
    }
    /* Header */
    header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 18px 24px;
      background: var(--card-bg);
      border: 1px solid var(--card-border);
      border-radius: 16px;
      backdrop-filter: blur(12px);
    }
    .brand {
      display: flex;
      align-items: center;
      gap: 14px;
    }
    .brand-icon {
      font-size: 28px;
      background: linear-gradient(135deg, #06b6d4, #f59e0b);
      -webkit-background-clip: text;
      -webkit-text-fill-color: transparent;
    }
    .brand h1 {
      font-size: 20px;
      font-weight: 700;
      letter-spacing: -0.5px;
    }
    .brand p {
      font-size: 13px;
      color: var(--text-dim);
    }
    .header-actions {
      display: flex;
      align-items: center;
      gap: 12px;
    }
    /* Buttons */
    .btn {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      padding: 9px 16px;
      border-radius: 8px;
      font-size: 13px;
      font-weight: 600;
      cursor: pointer;
      border: 1px solid transparent;
      transition: all 0.2s ease;
      text-decoration: none;
    }
    .btn:active { transform: scale(0.98); }
    .btn:disabled { opacity: 0.5; cursor: not-allowed; }
    .btn-primary {
      background: linear-gradient(135deg, #0284c7, #06b6d4);
      color: #fff;
      box-shadow: 0 4px 14px var(--cyan-glow);
    }
    .btn-primary:hover:not(:disabled) {
      background: linear-gradient(135deg, #0369a1, #0891b2);
    }
    .btn-green {
      background: rgba(16, 185, 129, 0.15);
      border-color: rgba(16, 185, 129, 0.4);
      color: #34d399;
    }
    .btn-green:hover:not(:disabled) {
      background: rgba(16, 185, 129, 0.25);
    }
    .btn-red {
      background: rgba(239, 68, 68, 0.15);
      border-color: rgba(239, 68, 68, 0.4);
      color: #f87171;
    }
    .btn-red:hover:not(:disabled) {
      background: rgba(239, 68, 68, 0.25);
    }
    .btn-secondary {
      background: rgba(255, 255, 255, 0.05);
      border-color: var(--card-border);
      color: var(--text-main);
    }
    .btn-secondary:hover:not(:disabled) {
      background: rgba(255, 255, 255, 0.1);
    }
    /* Hero / Status Section */
    .hero-grid {
      display: grid;
      grid-template-columns: 1.2fr 1fr;
      gap: 20px;
    }
    @media (max-width: 900px) {
      .hero-grid { grid-template-columns: 1fr; }
    }
    .card {
      background: var(--card-bg);
      border: 1px solid var(--card-border);
      border-radius: 16px;
      padding: 22px;
      backdrop-filter: blur(12px);
      display: flex;
      flex-direction: column;
      gap: 16px;
    }
    .card-title {
      font-size: 15px;
      font-weight: 700;
      color: var(--text-dim);
      text-transform: uppercase;
      letter-spacing: 0.5px;
      display: flex;
      align-items: center;
      justify-content: space-between;
    }
    /* Daemon Banner */
    .daemon-banner {
      display: flex;
      align-items: center;
      gap: 18px;
      padding: 16px 20px;
      border-radius: 12px;
      background: rgba(0, 0, 0, 0.3);
      border: 1px solid rgba(255, 255, 255, 0.05);
    }
    .status-bulb {
      width: 22px;
      height: 22px;
      border-radius: 50%;
      flex-shrink: 0;
      position: relative;
    }
    .status-bulb.active {
      background: #10b981;
      box-shadow: 0 0 16px #10b981;
      animation: pulse-green 2s infinite;
    }
    .status-bulb.stopped {
      background: #ef4444;
      box-shadow: 0 0 12px rgba(239, 68, 68, 0.4);
    }
    @keyframes pulse-green {
      0% { box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.7); }
      70% { box-shadow: 0 0 0 12px rgba(16, 185, 129, 0); }
      100% { box-shadow: 0 0 0 0 rgba(16, 185, 129, 0); }
    }
    .daemon-info h2 {
      font-size: 18px;
      font-weight: 700;
    }
    .daemon-info p {
      font-size: 13px;
      color: var(--text-dim);
      margin-top: 4px;
    }
    .metrics-row {
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 12px;
    }
    .metric-box {
      background: rgba(0, 0, 0, 0.25);
      border: 1px solid rgba(255, 255, 255, 0.04);
      border-radius: 10px;
      padding: 12px 14px;
    }
    .metric-box .label {
      font-size: 11px;
      color: var(--text-muted);
      text-transform: uppercase;
      font-weight: 600;
    }
    .metric-box .val {
      font-size: 16px;
      font-weight: 700;
      color: var(--text-main);
      margin-top: 4px;
      font-feature-settings: "tnum";
    }
    /* Database Grid */
    .section-header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      margin-bottom: 4px;
    }
    .section-header h3 {
      font-size: 17px;
      font-weight: 700;
      display: flex;
      align-items: center;
      gap: 8px;
    }
    .db-grid {
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 18px;
    }
    @media (max-width: 1100px) {
      .db-grid { grid-template-columns: repeat(2, 1fr); }
    }
    @media (max-width: 700px) {
      .db-grid { grid-template-columns: 1fr; }
    }
    .db-card {
      background: var(--card-bg);
      border: 1px solid var(--card-border);
      border-radius: 14px;
      padding: 18px;
      backdrop-filter: blur(12px);
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      gap: 14px;
      transition: border-color 0.2s;
    }
    .db-card:hover {
      border-color: rgba(255, 255, 255, 0.16);
    }
    .db-card-top {
      display: flex;
      align-items: flex-start;
      justify-content: space-between;
      gap: 10px;
    }
    .db-card-title {
      font-size: 15px;
      font-weight: 700;
      color: var(--text-main);
    }
    .db-path {
      font-size: 11px;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      color: var(--text-muted);
      margin-top: 3px;
    }
    .badge {
      display: inline-flex;
      align-items: center;
      gap: 5px;
      padding: 4px 8px;
      border-radius: 6px;
      font-size: 11px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.3px;
    }
    .badge-green { background: rgba(16, 185, 129, 0.15); color: #34d399; border: 1px solid rgba(16, 185, 129, 0.3); }
    .badge-yellow { background: rgba(245, 158, 11, 0.15); color: #fbbf24; border: 1px solid rgba(245, 158, 11, 0.3); }
    .badge-red { background: rgba(239, 68, 68, 0.15); color: #f87171; border: 1px solid rgba(239, 68, 68, 0.3); }
    .db-details {
      font-size: 12px;
      color: var(--text-dim);
      background: rgba(0, 0, 0, 0.2);
      padding: 8px 12px;
      border-radius: 8px;
      border: 1px solid rgba(255, 255, 255, 0.03);
    }
    .db-footer {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
    }
    .db-date {
      font-size: 13px;
      font-weight: 600;
      font-family: ui-monospace, monospace;
    }
    /* Server Ecosystem */
    .servers-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
      gap: 12px;
    }
    .server-card {
      background: var(--card-bg);
      border: 1px solid var(--card-border);
      border-radius: 12px;
      padding: 14px;
      display: flex;
      flex-direction: column;
      gap: 8px;
    }
    .server-port {
      font-size: 16px;
      font-weight: 800;
      font-family: ui-monospace, monospace;
      color: var(--cyan);
      display: flex;
      align-items: center;
      justify-content: space-between;
    }
    .server-name {
      font-size: 11px;
      color: var(--text-dim);
      font-weight: 600;
      line-height: 1.3;
      min-height: 28px;
    }
    .server-link {
      font-size: 11px;
      font-weight: 600;
      color: #38bdf8;
      text-decoration: none;
      display: flex;
      align-items: center;
      gap: 4px;
      margin-top: 4px;
    }
    .server-link:hover { text-decoration: underline; }
    /* Terminal Console */
    .console-card {
      background: #04060a;
      border: 1px solid rgba(255, 255, 255, 0.08);
      border-radius: 14px;
      padding: 16px 20px;
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    }
    .console-header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      margin-bottom: 12px;
      padding-bottom: 10px;
      border-bottom: 1px solid rgba(255, 255, 255, 0.06);
    }
    .console-title {
      font-size: 13px;
      color: var(--text-dim);
      font-weight: 700;
      display: flex;
      align-items: center;
      gap: 8px;
    }
    .console-body {
      background: #020408;
      border: 1px solid rgba(255, 255, 255, 0.03);
      border-radius: 8px;
      padding: 14px;
      height: 280px;
      overflow-y: auto;
      font-size: 11.5px;
      line-height: 1.5;
      color: #cbd5e1;
      white-space: pre-wrap;
      word-break: break-all;
    }
    /* Active Job Progress Banner */
    .job-banner {
      background: linear-gradient(90deg, rgba(6, 182, 212, 0.15), rgba(245, 158, 11, 0.15));
      border: 1px solid rgba(6, 182, 212, 0.4);
      border-radius: 12px;
      padding: 14px 18px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 16px;
    }
    .spinner {
      width: 18px;
      height: 18px;
      border: 3px solid rgba(6, 182, 212, 0.3);
      border-top-color: #06b6d4;
      border-radius: 50%;
      animation: spin 0.8s linear infinite;
    }
    @keyframes spin { to { transform: rotate(360deg); } }
  </style>
</head>
<body>
  <div class="container">
    <!-- Header -->
    <header>
      <div class="brand">
        <div class="brand-icon">⚡</div>
        <div>
          <h1>EP System Data Orchestrator</h1>
          <p>Automated EOD Pipeline, Freshness Telemetry & Server Control Center</p>
        </div>
      </div>
      <div class="header-actions">
        <button class="btn btn-secondary" onclick="fetchStatus()">🔄 Refresh Status</button>
        <button class="btn btn-primary" onclick="triggerJob('all')">⚡ Run All Updates Now</button>
      </div>
    </header>

    <!-- Active Job Notification (Hidden by default) -->
    <div id="job_banner" class="job-banner" style="display: none;">
      <div style="display: flex; align-items: center; gap: 12px;">
        <div class="spinner"></div>
        <div>
          <div style="font-weight: 700; font-size: 14px; color: #38bdf8;" id="job_step_text">Running update task...</div>
          <div style="font-size: 11px; color: var(--text-dim);" id="job_time_text">Started just now</div>
        </div>
      </div>
      <div style="display: flex; align-items: center; gap: 10px;">
        <span class="badge badge-yellow">TASK IN PROGRESS</span>
        <button class="btn btn-red" style="padding: 4px 10px; font-size: 11px; font-weight: 700;" onclick="cancelJob()">⏹ Cancel Job</button>
      </div>
    </div>

    <!-- Hero Status Grid -->
    <div class="hero-grid">
      <!-- Daemon Automation Card -->
      <div class="card">
        <div class="card-title">
          <span>Automated Daily Scheduler</span>
          <span id="daemon_badge" class="badge badge-yellow">CHECKING</span>
        </div>
        <div class="daemon-banner">
          <div id="daemon_bulb" class="status-bulb stopped"></div>
          <div class="daemon-info">
            <h2 id="daemon_heading">Auto-Updater Daemon</h2>
            <p id="daemon_subheading">Checking process status...</p>
          </div>
        </div>
        <div class="metrics-row">
          <div class="metric-box">
            <div class="label">Schedule Target</div>
            <div class="val" id="metric_schedule">16:45 ET</div>
          </div>
          <div class="metric-box">
            <div class="label">Next Auto Run</div>
            <div class="val" id="metric_countdown">--</div>
          </div>
          <div class="metric-box">
            <div class="label">Process ID</div>
            <div class="val" id="metric_pid">--</div>
          </div>
        </div>
        <div style="display: flex; gap: 10px; margin-top: auto;">
          <button id="btn_start_daemon" class="btn btn-green" style="flex: 1;" onclick="startDaemon()">
            ▶ Start Auto-Updater
          </button>
          <button id="btn_stop_daemon" class="btn btn-red" style="flex: 1;" onclick="stopDaemon()">
            ⏹ Stop Daemon
          </button>
        </div>
      </div>

      <!-- Quick Execution & Global Controls -->
      <div class="card">
        <div class="card-title">
          <span>Instant Pipeline Execution</span>
          <span class="badge badge-green">READY</span>
        </div>
        <p style="font-size: 13px; color: var(--text-dim); line-height: 1.5;">
          Trigger real-time synchronization across all institutional databases or targeted components. All updates run asynchronously with zero downtime and live streaming telemetry below.
        </p>
        <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-top: auto;">
          <button class="btn btn-primary" onclick="triggerJob('all')" style="grid-column: span 2;">
            ⚡ Complete Daily Update (All 5 DBs + ML)
          </button>
          <button class="btn btn-secondary" onclick="triggerJob('bars')">
            📊 Sync Daily Bars Only
          </button>
          <button class="btn btn-secondary" onclick="reloadAllServers()">
            🔄 Reload All Running Apps
          </button>
          <button class="btn btn-secondary" onclick="startAllServers()" style="border-color: #059669; color: #34d399;">
            ▶ Start All Offline Apps (8780-8790)
          </button>
          <button class="btn btn-red" onclick="stopAllServers()">
            ⏹ Stop All Running Apps (8780-8790)
          </button>
          <button class="btn btn-red" onclick="stopSingleServer(8780)" style="grid-column: span 2; font-weight: 700; border-color: rgba(239, 68, 68, 0.5);" title="Instantly terminate the 8780 Scanner App process">
            ⏹ Stop 8780 Scanner App
          </button>
        </div>
      </div>
    </div>

    <!-- Core Databases Freshness Matrix -->
    <div>
      <div class="section-header">
        <h3>📂 Core Institutional Databases Freshness Matrix</h3>
        <span style="font-size: 12px; color: var(--text-muted);" id="expected_eod_label">Expected EOD: --</span>
      </div>
      <div class="db-grid" id="db_grid">
        <!-- Rendered by JS -->
      </div>
    </div>

    <!-- Connected Server Ecosystem -->
    <div>
      <div class="section-header">
        <h3>🌐 Connected Dashboard Applications (Zero-Downtime Hot Reload & Lifecycle)</h3>
        <div style="display: flex; gap: 8px; flex-wrap: wrap;">
          <button class="btn btn-secondary" style="padding: 4px 10px; font-size: 11px; border-color: #059669; color: #34d399;" onclick="startAllServers()">
            ▶ Start All Offline
          </button>
          <button class="btn btn-secondary" style="padding: 4px 10px; font-size: 11px;" onclick="reloadAllServers()">
            🔄 Reload All Running
          </button>
          <button class="btn btn-red" style="padding: 4px 10px; font-size: 11px;" onclick="stopAllServers()">
            ⏹ Stop All Running
          </button>
          <button class="btn btn-red" style="padding: 4px 10px; font-size: 11px; font-weight: 700;" onclick="stopSingleServer(8780)" title="Instantly stop the 8780 Scanner process">
            ⏹ Stop 8780 Scanner
          </button>
        </div>
      </div>
      <div class="servers-grid" id="servers_grid">
        <!-- Rendered by JS -->
      </div>
    </div>

    <!-- Real-Time Activity & Log Console -->
    <div class="console-card">
      <div class="console-header">
        <div class="console-title">
          <span>📋 Daily Update Activity Logs (<code>logs/daily_update.log</code>)</span>
        </div>
        <div style="display: flex; gap: 10px; align-items: center;">
          <label style="font-size: 11px; color: var(--text-muted); display: flex; align-items: center; gap: 4px;">
            <input type="checkbox" id="chk_autoscroll" checked> Auto-scroll
          </label>
          <button class="btn btn-secondary" style="padding: 4px 10px; font-size: 11px;" onclick="fetchLogs()">
            🔄 Refresh Log
          </button>
        </div>
      </div>
      <div class="console-body" id="console_output">Loading logs...</div>
    </div>
  </div>

  <script>
    let isJobActive = false;

    async function fetchStatus() {
      try {
        const res = await fetch('/api/status');
        const data = await res.json();
        renderStatus(data);
      } catch (e) {
        console.error('Failed to fetch status:', e);
      }
    }

    function renderStatus(data) {
      // 1. Daemon state
      const d = data.daemon || {};
      const isRunning = d.is_running;
      const bulb = document.getElementById('daemon_bulb');
      const badge = document.getElementById('daemon_badge');
      const heading = document.getElementById('daemon_heading');
      const subheading = document.getElementById('daemon_subheading');
      const btnStart = document.getElementById('btn_start_daemon');
      const btnStop = document.getElementById('btn_stop_daemon');

      if (isRunning) {
        bulb.className = 'status-bulb active';
        badge.className = 'badge badge-green';
        badge.textContent = 'ACTIVE (RUNNING)';
        heading.textContent = 'Auto-Updater Active';
        subheading.textContent = `Daemon PID: ${d.pid} | Automated daily run scheduled for ${d.next_run_dt}`;
        btnStart.disabled = true;
        btnStop.disabled = false;
      } else {
        bulb.className = 'status-bulb stopped';
        badge.className = 'badge badge-red';
        badge.textContent = 'STOPPED';
        heading.textContent = 'Auto-Updater Stopped';
        subheading.textContent = 'Daemon is offline. Click Start to resume scheduled daily retrieval at 16:45 ET.';
        btnStart.disabled = false;
        btnStop.disabled = true;
      }

      document.getElementById('metric_schedule').textContent = d.target_time || '16:45 ET';
      document.getElementById('metric_countdown').textContent = isRunning ? (d.countdown || '--') : 'Paused';
      document.getElementById('metric_pid').textContent = isRunning ? d.pid : 'None';
      document.getElementById('expected_eod_label').textContent = `Latest Expected Settled EOD: ${data.expected_eod}`;

      // 2. Active Job Banner
      const job = data.active_job;
      const jobBanner = document.getElementById('job_banner');
      if (job) {
        isJobActive = true;
        jobBanner.style.display = 'flex';
        document.getElementById('job_step_text').textContent = job.step || 'Running update task...';
        document.getElementById('job_time_text').textContent = `Task '${job.type}' started at ${job.started_at}`;
      } else {
        isJobActive = false;
        jobBanner.style.display = 'none';
      }

      // 3. Databases Grid
      const dbs = data.databases || {};
      const dbGrid = document.getElementById('db_grid');
      let dbHtml = '';
      for (const [key, db] of Object.entries(dbs)) {
        const isUp = db.is_up_to_date;
        const bClass = isUp ? 'badge-green' : 'badge-yellow';
        const bText = isUp ? 'UP TO DATE' : 'NEEDS SYNC';
        const dateStr = db.latest_date ? `Latest: ${db.latest_date}` : 'No date recorded';

        dbHtml += `
          <div class="db-card">
            <div>
              <div class="db-card-top">
                <div>
                  <div class="db-card-title">${db.name}</div>
                  <div class="db-path">${db.path}</div>
                </div>
                <span class="badge ${bClass}">${bText}</span>
              </div>
              <div class="db-details" style="margin-top: 10px;">${db.details}</div>
            </div>
            <div class="db-footer">
              <span class="db-date" style="color: ${isUp ? '#34d399' : '#fbbf24'};">${dateStr}</span>
              <button class="btn btn-secondary" style="padding: 4px 10px; font-size: 11px;" onclick="triggerJob('${key}')">
                🔄 Update
              </button>
            </div>
          </div>
        `;
      }
      dbGrid.innerHTML = dbHtml;

      // 4. Servers Grid
      const servers = data.servers || [];
      const sGrid = document.getElementById('servers_grid');
      let sHtml = '';
      for (const s of servers) {
        const isRunning = s.online || Boolean(s.pid);
        let onBadge = '';
        if (s.online) {
          onBadge = `<span class="badge badge-green" style="font-size: 9px; padding: 2px 5px;">ONLINE ${s.latency_ms ? s.latency_ms + 'ms' : ''} ${s.pid ? '(PID: ' + s.pid + ')' : ''}</span>`;
        } else if (s.pid) {
          onBadge = `<span class="badge badge-yellow" style="font-size: 9px; padding: 2px 5px;">BUSY / RUNNING (PID: ${s.pid})</span>`;
        } else {
          onBadge = `<span class="badge badge-red" style="font-size: 9px; padding: 2px 5px;">OFFLINE</span>`;
        }

        const is8780 = (s.port === 8780);
        const stopBtnLabel = is8780 ? '⏹ Stop Scanner' : '⏹ Stop App';
        let actionBtns = '';
        if (isRunning) {
          actionBtns = `
            ${s.online ? `<button class="btn btn-secondary" style="padding: 3px 8px; font-size: 11px;" onclick="reloadSingleServer(${s.port})" title="Hot-reload in-memory datasets">🔄 Reload</button>` : ''}
            <button class="btn btn-secondary" style="padding: 3px 8px; font-size: 11px;" onclick="restartSingleServer(${s.port})" title="Restart server process">⚡ Restart</button>
            <button class="btn btn-red" style="padding: 3px 9px; font-size: 11px; font-weight: 700;" onclick="stopSingleServer(${s.port})" title="Stop application process">${stopBtnLabel}</button>
          `;
        } else {
          actionBtns = `
            <button class="btn btn-primary" style="padding: 4px 12px; font-size: 11px; font-weight: 700; background: #059669; border-color: #10b981;" onclick="startSingleServer(${s.port})">▶ Start App</button>
            <button class="btn btn-secondary" style="padding: 4px 8px; font-size: 11px; color: #f87171; border-color: rgba(239, 68, 68, 0.4);" onclick="stopSingleServer(${s.port})" title="Force clean up or kill any lingering process">${stopBtnLabel}</button>
          `;
        }

        sHtml += `
          <div class="server-card">
            <div class="server-port">
              <span>Port ${s.port}</span>
              ${onBadge}
            </div>
            <div class="server-name">${s.name}</div>
            <div style="display: flex; justify-content: space-between; align-items: center; margin-top: auto; gap: 8px; flex-wrap: wrap;">
              <a href="${s.url}" target="_blank" class="server-link" style="${s.online ? '' : 'opacity: 0.5; pointer-events: none;'}">Open ↗</a>
              <div style="display: flex; gap: 6px; align-items: center; flex-wrap: wrap;">
                ${actionBtns}
              </div>
            </div>
          </div>
        `;
      }
      sGrid.innerHTML = sHtml;
    }

    async function startDaemon() {
      try {
        const res = await fetch('/api/daemon/start', { method: 'POST' });
        const d = await res.json();
        fetchStatus();
        fetchLogs();
      } catch (e) {
        alert('Failed to start daemon: ' + e);
      }
    }

    async function stopDaemon() {
      if (!confirm('Are you sure you want to stop the Daily Updater Daemon? Scheduled 16:45 ET runs will be paused.')) return;
      try {
        const res = await fetch('/api/daemon/stop', { method: 'POST' });
        fetchStatus();
        fetchLogs();
      } catch (e) {
        alert('Failed to stop daemon: ' + e);
      }
    }

    async function triggerJob(jobType) {
      try {
        const res = await fetch('/api/run_pipeline', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ job_type: jobType })
        });
        const d = await res.json();
        if (d.status === 'busy') {
          alert(d.message);
        } else {
          fetchStatus();
          fetchLogs();
        }
      } catch (e) {
        alert('Error triggering task: ' + e);
      }
    }

    async function cancelJob() {
      if (!confirm('Are you sure you want to cancel the active update task?')) return;
      try {
        const res = await fetch('/api/job/cancel', { method: 'POST' });
        const d = await res.json();
        fetchStatus();
        fetchLogs();
      } catch (e) {
        alert('Error cancelling job: ' + e);
      }
    }

    async function reloadAllServers() {
      try {
        const res = await fetch('/api/reload_all_servers', { method: 'POST' });
        const d = await res.json();
        const results = d.results || {};
        let reloaded = [];
        let offline = [];
        for (const [p, r] of Object.entries(results)) {
          if (r.status === 'reloaded' || r.status === 'ok') {
            reloaded.push(p);
          } else if (r.status === 'offline') {
            offline.push(p);
          }
        }
        let msg = '';
        if (reloaded.length) {
          msg += `✅ Hot-reloaded ${reloaded.length} running app(s): Ports ${reloaded.join(', ')}.\n`;
        }
        if (offline.length) {
          msg += `ℹ️ ${offline.length} app(s) are currently offline: Ports ${offline.join(', ')}.\nClick 'Start App' on their cards or 'Start All Offline' to launch them.`;
        }
        if (!reloaded.length && !offline.length) {
          msg = 'No target apps found.';
        }
        alert(msg);
        fetchStatus();
      } catch (e) {
        alert('Error reloading servers: ' + e);
      }
    }

    async function startAllServers() {
      try {
        const res = await fetch('/api/start_all_servers', { method: 'POST' });
        const d = await res.json();
        const started = (d.started || []).map(x => x.port);
        if (started.length) {
          alert(`🚀 Launching ${started.length} offline app(s): Ports ${started.join(', ')}.\nStatus will update momentarily.`);
        } else {
          alert('All dashboard applications are already online.');
        }
        setTimeout(fetchStatus, 1500);
        setTimeout(fetchLogs, 1500);
      } catch (e) {
        alert('Error starting servers: ' + e);
      }
    }

    async function stopAllServers() {
      if (!confirm("Are you sure you want to stop all running dashboard applications (8780-8790)?")) return;
      try {
        const res = await fetch('/api/stop_all_servers', { method: 'POST' });
        const d = await res.json();
        const stopped = (d.stopped || []).map(x => x.port);
        if (stopped.length) {
          alert(`🛑 Stopped ${stopped.length} running app(s): Ports ${stopped.join(', ')}.`);
        } else {
          alert('All dashboard applications are already stopped.');
        }
        setTimeout(fetchStatus, 800);
        setTimeout(fetchLogs, 800);
      } catch (e) {
        alert('Error stopping servers: ' + e);
      }
    }

    async function reloadSingleServer(port) {
      try {
        const res = await fetch('/api/reload_server', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ port: port })
        });
        const d = await res.json();
        if (d.status === 'reloaded' || d.status === 'ok') {
          alert(`✅ Hot-reloaded Port ${port} (${d.name || ''}) successfully.`);
        } else if (d.status === 'offline') {
          if (confirm(`Port ${port} (${d.name || ''}) is currently offline.\n\nWould you like to start it now?`)) {
            startSingleServer(port);
          }
        } else {
          alert(`⚠️ Port ${port}: ${d.status || d.error || JSON.stringify(d)}`);
        }
        fetchStatus();
        fetchLogs();
      } catch (e) {
        alert(`Error reloading port ${port}: ` + e);
      }
    }

    async function startSingleServer(port) {
      try {
        const res = await fetch('/api/start_server', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ port: port })
        });
        const d = await res.json();
        if (d.status === 'started' || d.status === 'starting' || d.status === 'already_running') {
          setTimeout(fetchStatus, 1000);
          setTimeout(fetchLogs, 1000);
        } else {
          alert(`Failed to start Port ${port}: ${d.error || JSON.stringify(d)}`);
        }
      } catch (e) {
        alert(`Error starting port ${port}: ` + e);
      }
    }

    async function stopSingleServer(port) {
      const name = (port === 8780) ? '8780 Daily Setup Scanner App' : `application on Port ${port}`;
      if (!confirm(`Are you sure you want to stop the ${name}?`)) return;
      try {
        const res = await fetch('/api/stop_server', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ port: port })
        });
        const d = await res.json();
        if (d.status === 'stopped') {
          // cleanly stopped
        } else if (d.status === 'not_running') {
          alert(`Port ${port} is not running.`);
        }
        setTimeout(fetchStatus, 600);
        setTimeout(fetchLogs, 600);
      } catch (e) {
        alert(`Error stopping port ${port}: ` + e);
      }
    }

    async function restartSingleServer(port) {
      try {
        const res = await fetch('/api/restart_server', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ port: port })
        });
        const d = await res.json();
        setTimeout(fetchStatus, 1500);
        setTimeout(fetchLogs, 1500);
      } catch (e) {
        alert(`Error restarting port ${port}: ` + e);
      }
    }

    async function fetchLogs() {
      try {
        const res = await fetch('/api/logs?lines=120');
        const data = await res.json();
        const box = document.getElementById('console_output');
        if (data.lines && data.lines.length) {
          box.textContent = data.lines.join('\\n');
        } else {
          box.textContent = 'No log entries found.';
        }
        if (document.getElementById('chk_autoscroll').checked) {
          box.scrollTop = box.scrollHeight;
        }
      } catch (e) {
        console.error('Failed to fetch logs:', e);
      }
    }

    // Auto-refresh loop
    fetchStatus();
    fetchLogs();
    setInterval(fetchStatus, 3000);
    setInterval(fetchLogs, 2500);
  </script>
</body>
</html>
"""

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="EP Data Orchestrator & Auto-Updater Dashboard")
    parser.add_argument("--port", type=int, default=PORT, help=f"HTTP port (default {PORT})")
    args = parser.parse_args()

    print("══════════════════════════════════════════════════════════════════════════════")
    print(f"🚀 EP SYSTEM DATA ORCHESTRATOR & AUTO-UPDATER CONTROL CENTER")
    print(f"   URL: http://127.0.0.1:{args.port}")
    print("══════════════════════════════════════════════════════════════════════════════")
    app.run(host="127.0.0.1", port=args.port, debug=False)
