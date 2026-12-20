#!/usr/bin/env python3
"""serve_orchestrator.py — EP System Data Orchestrator (Port 8784).

Provides a visual Mission Control for manual data retrieval pipelines and dashboard server management:
1. Health & freshness matrix across the 4 core databases:
   - Tickers Daily Bars (data/bars/*.parquet)
   - Episodic Pivots (EP) Study & Strategy (ep_combined_study_scored.parquet)
   - Institutional Relative Strength (RS) Database (rs_history/*.parquet)
   - Themes & Sector Performance Database (data/perf_history/groups.parquet)
2. 1-Click Manual Refresh actions:
   - Run Full Pipeline (Bars, RS, EP, Themes, Luk watchlists + app reloads)
   - Quick Sync Daily Bars Only
   - Individual database refresh triggers
3. Ecosystem Server Health:
   - Live status, start/stop/restart, & hot-reload controls for active servers (8780, 8786, 8787, 8789, 8791-8799).
4. Real-time streaming log console displaying `logs/daily_update.log`.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import math
import os
import signal
import socket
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

PORT = int(os.environ.get("PORT", 8784))
LOG_FILE = ROOT / "logs" / "daily_update.log"
LUK_LEADING_PATH = ROOT / "data" / "watchlists" / "luk_leading.txt"
LUK_ALL_LEADING_PATH = ROOT / "data" / "watchlists" / "luk_all_leading.txt"
VALID_JOB_TYPES = {"all", "bars", "rs", "ep", "themes", "reload_all"}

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

_PROXY_ENV_KEYS = {
    "http_proxy",
    "https_proxy",
    "all_proxy",
    "curl_ca_bundle",
    "ssl_cert_file",
    "requests_ca_bundle",
    "aws_ca_bundle",
    "git_ssl_cainfo",
    "grpc_default_ssl_roots_file_path",
    "node_extra_ca_certs",
    "pip_cert",
    "npm_config_cafile",
}


def _clean_subprocess_env(extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """Returns a copy of os.environ without proxy/cert env vars that can break local or yfinance requests."""
    cleaned = {k: v for k, v in os.environ.items() if k.lower() not in _PROXY_ENV_KEYS}
    if extra:
        cleaned.update(extra)
    return cleaned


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
                f"import datastore, daily_update; datastore.update_daily(full={full_bars}); "
                "[daily_update.reload_server(p, n) for p, n in daily_update.TARGET_SERVERS]",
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
                "daily_update.reload_server(8786, 'Institutional RS Universe Explorer'); "
                "daily_update.reload_server(8787, 'Optimized EP Strategy Explorer'); "
                "daily_update.reload_server(8789, 'Universal Chart Viewer, Ratio Analyzer & Watchlist Studio')",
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
                "daily_update.reload_server(8786, 'Institutional RS Universe Explorer'); "
                "daily_update.reload_server(8787, 'Optimized EP Strategy Explorer'); "
                "daily_update.reload_server(8789, 'Universal Chart Viewer, Ratio Analyzer & Watchlist Studio'); "
                "daily_update.reload_server(8796, 'Institutional Multi-Setup Viewer')",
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
                    env=_clean_subprocess_env(),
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
    8795: {
        "name": "CFTC Commitments of Traders (COT) Dashboard & Interpreter",
        "cwd": ROOT,
        "script": "serve_cot.py",
        "script_path": ROOT / "serve_cot.py",
        "py_bin": str(ROOT / ".venv" / "bin" / "python"),
        "args": ["--port", "8795"],
        "env": {},
    },
    8796: {
        "name": "Institutional Multi-Setup Viewer (EP, QM, HTF, Flat Base)",
        "cwd": ROOT,
        "script": "serve_setups.py",
        "script_path": ROOT / "serve_setups.py",
        "py_bin": str(ROOT / ".venv" / "bin" / "python"),
        "args": ["--port", "8796"],
        "env": {},
    },
    8797: {
        "name": "Intraday & EOD High Volume Close (HVC) Long Studio",
        "cwd": ROOT,
        "script": "serve_hvc.py",
        "script_path": ROOT / "serve_hvc.py",
        "py_bin": str(ROOT / ".venv" / "bin" / "python"),
        "args": ["--port", "8797"],
        "env": {},
    },
    8798: {
        "name": "Bookmap Order-Flow, DOM & IBKR Execution Studio",
        "cwd": ROOT,
        "script": "serve_bookmap.py",
        "script_path": ROOT / "serve_bookmap.py",
        "py_bin": str(ROOT / ".venv" / "bin" / "python"),
        "args": ["--port", "8798"],
        "env": {},
    },
    8799: {
        "name": "Live Watchlist, Multi-TF Charts & DAS Execution Studio",
        "cwd": ROOT,
        "script": "serve_live_charts.py",
        "script_path": ROOT / "serve_live_charts.py",
        "py_bin": str(ROOT / ".venv" / "bin" / "python"),
        "args": ["--port", "8799"],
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
    proc_env = _clean_subprocess_env(cfg.get("env"))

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


_LOCAL_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _get_ecosystem_servers_status() -> List[Dict[str, Any]]:
    """Checks live connectivity of all target dashboard servers via lightweight TCP connect (no GET / churn)."""
    results = []
    for port, name in daily_update.TARGET_SERVERS:
        url = f"http://127.0.0.1:{port}"
        online = False
        latency_ms = None
        pid = get_pid_on_port(port)
        try:
            t0 = time.time()
            with socket.create_connection(("127.0.0.1", int(port)), timeout=0.35):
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
    """Compiles comprehensive status of databases and servers."""
    tz = ZoneInfo("America/New_York")
    now_et = dt.datetime.now(tz)
    now_et_str = now_et.strftime("%Y-%m-%d %H:%M:%S ET")

    # 1. Dataset Timestamps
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

    themes_latest = ts.get("themes_latest") or rs_latest
    themes_up_to_date = bool(themes_latest and themes_latest >= expected_eod)

    # 2. Active manual job
    with _JOB_LOCK:
        active_job = dict(_ACTIVE_JOB) if _ACTIVE_JOB else None

    # 3. Connected Servers
    servers = _get_ecosystem_servers_status()

    # 4. Log file info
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
                "path": "data/perf_history/groups.parquet",
                "latest_date": themes_latest,
                "expected_date": expected_eod,
                "is_up_to_date": themes_up_to_date,
                "details": "Themes & Sectors tracking relative rotation & leaders",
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


@app.route("/api/run_pipeline", methods=["POST"])
def api_run_pipeline():
    global _ACTIVE_JOB
    data = request.get_json(silent=True) or {}
    job_type = str(data.get("job_type", "all")).strip()
    if job_type not in VALID_JOB_TYPES:
        return jsonify({
            "status": "error",
            "error": f"Unsupported job_type '{job_type}'. Valid values: {sorted(VALID_JOB_TYPES)}",
        }), 400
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


def build_strong_tv_combo(
    min_dvol_m: float = 100.0,
    min_adr_pct: float = 3.5,
    group_by_theme: bool = True,
) -> Tuple[List[Dict[str, Any]], str, Dict[str, Any]]:
    """Combine Luk Leading (8792) + 8793 Bullish filtered by $Vol and ADR%."""
    import custom_scanner_engine
    import labels
    import serve_themes
    import tv_export

    labels.load()
    exch_map = tv_export.get_exchange_map()

    # 1. Luk Leading (8792)
    luk_syms: set[str] = set()
    luk_path = LUK_LEADING_PATH if LUK_LEADING_PATH.exists() else LUK_ALL_LEADING_PATH
    if luk_path.exists():
        try:
            for line in luk_path.read_text(encoding="utf-8").splitlines():
                s = line.strip()
                if s and not s.startswith("#"):
                    luk_syms.add(s.split(":")[-1].strip().upper())
        except Exception:
            pass

    # 2. Live universe lookup table for $Vol, ADR%, and RS score (filtering & sorting only)
    rows_8794 = serve_themes._compute_leading_stocks_universe()
    live_map: Dict[str, Dict[str, Any]] = {str(r["symbol"]).upper(): r for r in rows_8794 if r.get("symbol")}

    # 3. Port 8793 Bullish tickers (Price > EMA20 > EMA50 or Super Ribbon)
    cs_bull_syms: set[str] = set()
    try:
        cs_df: Optional[pd.DataFrame] = None
        if custom_scanner_engine.SNAPSHOT_FILE.exists():
            cs_df = pd.read_parquet(custom_scanner_engine.SNAPSHOT_FILE)
        else:
            cs_df = custom_scanner_engine.build_universe_snapshot(force_refresh=False)
        if cs_df is not None and not cs_df.empty and "symbol" in cs_df.columns:
            sym_s = cs_df["symbol"].dropna().astype(str).str.upper()
            bull_mask = pd.Series(False, index=cs_df.index)
            if "stack_bull_20_50" in cs_df.columns:
                bull_mask |= cs_df["stack_bull_20_50"].fillna(False).astype(bool)
            elif "ema20" in cs_df.columns and "ema50" in cs_df.columns:
                bull_mask |= (cs_df["close"] > cs_df["ema20"]) & (cs_df["ema20"] > cs_df["ema50"])
            if "stack_bull_full" in cs_df.columns:
                bull_mask |= cs_df["stack_bull_full"].fillna(False).astype(bool)
            cs_bull_syms = set(sym_s.loc[bull_mask])
    except Exception:
        pass

    union_syms = luk_syms | cs_bull_syms
    items: List[Dict[str, Any]] = []
    for sym in sorted(union_syms):
        m = live_map.get(sym)
        if m is None:
            m = serve_themes._get_live_bar_metrics(sym)
        if not m:
            continue
        dv = m.get("dollar_vol_m")
        adr = m.get("adr_pct")
        if dv is None or adr is None:
            continue
        dv_val = float(dv)
        adr_val = float(adr)
        if dv_val <= float(min_dvol_m) or adr_val <= float(min_adr_pct):
            continue

        rs_val = m.get("rs_score")
        if rs_val is None:
            rs_val = serve_themes._get_rs_score(sym, m)

        sources: List[str] = []
        if sym in luk_syms:
            sources.append("Luk Leading")
        if sym in cs_bull_syms:
            sources.append("8793 Bullish")

        th_list = labels.themes(sym) or []
        items.append({
            "symbol": sym,
            "tv_symbol": tv_export.format_tv_symbol(sym, exchange_map=exch_map),
            "rs_score": int(rs_val) if rs_val is not None else None,
            "dollar_vol_m": round(dv_val, 1),
            "adr_pct": round(adr_val, 2),
            "theme": th_list[0] if th_list else "",
            "sector": labels.sector(sym) or "",
            "sources": sources,
        })

    items.sort(key=lambda x: (-(x["rs_score"] if x["rs_score"] is not None else -1), -x["dollar_vol_m"], x["symbol"]))

    as_of_date = time.strftime("%Y-%m-%d")
    try:
        spy_df = datastore.load_bars("SPY")
        if spy_df is not None and not spy_df.empty:
            as_of_date = str(spy_df.index[-1].date())
    except Exception:
        pass

    header = (
        f"Strong TV Combo ({len(items)} tickers | Luk Leading + 8793 Bullish "
        f"| $Vol>${int(min_dvol_m)}M, ADR>{min_adr_pct}%)"
    )
    tv_text = tv_export.build_tv_watchlist_text(items, header_comment=header, group_by_theme=group_by_theme)
    meta = {
        "as_of_date": as_of_date,
        "luk_leading_count": len(luk_syms),
        "bullish_8793_count": len(cs_bull_syms),
        "union_raw_count": len(union_syms),
        "filtered_count": len(items),
        "min_dvol_m": float(min_dvol_m),
        "min_adr_pct": float(min_adr_pct),
    }
    return items, tv_text, meta


@app.route("/api/export_strong_tv")
def api_export_strong_tv():
    """Exports Strong TradingView combo watchlist (Luk Leading + 8793 Bullish)."""
    min_dvol_m = request.args.get("min_dvol_m", default=100.0, type=float)
    min_adr_pct = request.args.get("min_adr_pct", default=3.5, type=float)
    group_by_theme = request.args.get("group", "theme").strip().lower() != "flat"
    out_fmt = request.args.get("format", "txt").strip().lower()

    items, tv_text, meta = build_strong_tv_combo(
        min_dvol_m=min_dvol_m,
        min_adr_pct=min_adr_pct,
        group_by_theme=group_by_theme,
    )
    if out_fmt == "json":
        return jsonify({
            "status": "ok",
            "count": len(items),
            "meta": meta,
            "items": items,
            "tv_text": tv_text,
        })

    filename = f"strong_tv_combo_{meta['as_of_date']}.txt"
    return Response(
        tv_text,
        mimetype="text/plain; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


# ==============================================================================
# EMBEDDED DASHBOARD HTML & CLIENT-SIDE JS
# ==============================================================================

DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>⚡ EP System Data Orchestrator</title>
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
    /* Pipeline Actions Card */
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
    .pipeline-actions-grid {
      display: grid;
      grid-template-columns: 2fr 1fr 1fr;
      gap: 12px;
    }
    @media (max-width: 900px) {
      .pipeline-actions-grid { grid-template-columns: 1fr; }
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
      grid-template-columns: repeat(4, 1fr);
      gap: 18px;
    }
    @media (max-width: 1100px) {
      .db-grid { grid-template-columns: repeat(2, 1fr); }
    }
    @media (max-width: 650px) {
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
          <p>Manual Data Pipeline, Freshness Telemetry &amp; App Control Center</p>
        </div>
      </div>
      <div class="header-actions">
        <button id="btn_export_strong_tv" class="btn btn-green" onclick="exportStrongTvList()" title="Export TradingView .txt combo: Luk Leading (8792) + Bullish (8793), filtered by $Vol>$100M &amp; ADR>3.5%">⬇️ Export Strong TV List</button>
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

    <!-- Manual Pipeline Actions -->
    <div class="card">
      <div class="card-title">
        <span>Manual Pipeline Actions</span>
        <span class="badge badge-green">ON-DEMAND</span>
      </div>
      <p style="font-size: 13px; color: var(--text-dim); line-height: 1.5;">
        Run manual synchronization across your core datasets (Daily Bars, RS, EP Study, Themes, and Luk Watchlists) with live streaming telemetry below.
      </p>
      <div class="pipeline-actions-grid">
        <button class="btn btn-primary" onclick="triggerJob('all')">
          ⚡ Run Daily Update (Active Universe — Bars, RS, EP, Themes, Luk)
        </button>
        <button class="btn btn-secondary" onclick="triggerJob('bars')">
          📊 Sync Daily Bars Only
        </button>
        <button class="btn btn-secondary" onclick="reloadAllServers()">
          🔄 Reload All Running Apps
        </button>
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
      document.getElementById('expected_eod_label').textContent = `Latest Expected Settled EOD: ${data.expected_eod}`;

      // 1. Active Job Banner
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
      if (!confirm("Are you sure you want to stop all running dashboard applications?")) return;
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

    async function exportStrongTvList() {
      const btn = document.getElementById('btn_export_strong_tv');
      const origHtml = btn ? btn.innerHTML : '⬇️ Export Strong TV List';
      if (btn) {
        btn.disabled = true;
        btn.innerHTML = '⏳ Exporting Strong TV...';
      }
      try {
        const res = await fetch('/api/export_strong_tv?format=json');
        const data = await res.json();
        if (data.status !== 'ok') {
          alert('Failed to export Strong TV list.');
          if (btn) btn.innerHTML = origHtml;
          return;
        }
        const dt = (data.meta && data.meta.as_of_date) ? data.meta.as_of_date : new Date().toISOString().slice(0, 10);
        const blob = new Blob([data.tv_text || ''], { type: 'text/plain;charset=utf-8' });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = `strong_tv_combo_${dt}.txt`;
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        URL.revokeObjectURL(url);
        if (btn) {
          btn.innerHTML = `✅ Exported ${data.count} Tickers`;
          setTimeout(() => { btn.innerHTML = origHtml; }, 3000);
        }
      } catch (e) {
        alert('Error exporting Strong TV list: ' + e);
        if (btn) btn.innerHTML = origHtml;
      } finally {
        if (btn) btn.disabled = false;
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

    // Adaptive auto-refresh loop (slower when idle to avoid server churn)
    async function scheduleStatusPoll() {
      await fetchStatus();
      setTimeout(scheduleStatusPoll, isJobActive ? 3000 : 10000);
    }
    async function scheduleLogsPoll() {
      await fetchLogs();
      setTimeout(scheduleLogsPoll, isJobActive ? 2500 : 15000);
    }
    scheduleStatusPoll();
    scheduleLogsPoll();
  </script>
</body>
</html>
"""

if __name__ == "__main__":
    for _k in list(os.environ.keys()):
        if _k.lower() in _PROXY_ENV_KEYS:
            os.environ.pop(_k, None)

    parser = argparse.ArgumentParser(description="EP System Data Orchestrator Dashboard")
    parser.add_argument("--port", type=int, default=PORT, help=f"HTTP port (default {PORT})")
    args = parser.parse_args()

    print("══════════════════════════════════════════════════════════════════════════════")
    print(f"🚀 EP SYSTEM DATA ORCHESTRATOR CONTROL CENTER")
    print(f"   URL: http://127.0.0.1:{args.port}")
    print("══════════════════════════════════════════════════════════════════════════════")
    app.run(host="127.0.0.1", port=args.port, debug=False)
