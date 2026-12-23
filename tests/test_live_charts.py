#!/usr/bin/env python3
"""tests/test_live_charts.py — Unit, integration & WebSocket tests for Live Charts (Port 8799)."""

from __future__ import annotations

import asyncio
import datetime as dt
import json
from pathlib import Path
import socket
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from zoneinfo import ZoneInfo

import uvicorn
import websockets

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bookmap.config import resolve_instrument
from live_charts.alerts_engine import AlertsEngine, SymbolRefStats, compute_rvol
from live_charts.bar_cache import (
    BarSeries,
    compute_bar_levels,
    compute_overlays,
    generate_synthetic_bars,
    load_bars_parquet,
    normalize_tf,
    save_bars_parquet,
)
from live_charts.ib_watchlist_client import normalize_ibkr_symbol
from live_charts.indicator_store import IndicatorStore
from live_charts.rvol_engine import (
    BO_FRACS,
    GAP_FRACS,
    TimeMatchedRvolEngine,
    classify_daily_volume_bars,
    gap_front_load_mult,
    interp_curve,
)
from live_charts.watchlist_store import BUILTIN_PRESETS, WatchlistStore
import serve_live_charts

ET_TZ = ZoneInfo("America/New_York")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _http_json(url: str, method: str = "GET", payload: dict | None = None, timeout: float = 10.0):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="ignore")
        try:
            parsed = json.loads(body)
        except Exception:
            parsed = {"raw": body}
        return exc.code, parsed


class TestWatchlistStore(unittest.TestCase):
    def test_presets_and_eps_imports(self):
        with tempfile.TemporaryDirectory() as td:
            store = WatchlistStore(path=Path(td) / "wl.json")
            wls = store.list_watchlists()
            for name in BUILTIN_PRESETS:
                self.assertIn(name, wls)
                self.assertTrue(wls[name]["editable"])
                self.assertEqual(wls[name]["source"], "preset")
            self.assertIn("MBT", store.get_symbols("Weekend / Overnight"))
            self.assertIn("MNQ", store.get_symbols("Futures Core"))
            self.assertIn("NNQ", store.get_symbols("Futures Core"))
            self.assertIn("NES", store.get_symbols("Futures Core"))
            self.assertIn("1OZ", store.get_symbols("Futures Core"))

    def test_crud_custom_watchlist(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "wl.json"
            store = WatchlistStore(path=p)
            with self.assertRaises(ValueError):
                store.create_watchlist("Weekend / Overnight", ["NVDA"])
            # Presets support copy-on-write editing and reset via delete_watchlist
            edited_preset = store.add_symbol("Futures Core", "RTY")
            self.assertIn("RTY", edited_preset)
            self.assertTrue(store.list_watchlists()["Futures Core"]["customized"])
            reloaded_p = WatchlistStore(path=p)
            self.assertIn("RTY", reloaded_p.get_symbols("Futures Core"))
            self.assertTrue(reloaded_p.delete_watchlist("Futures Core"))
            self.assertNotIn("RTY", reloaded_p.get_symbols("Futures Core"))

            syms = store.create_watchlist("My Swing", ["nvda", "NVDA", "msft", "/mnq"])
            self.assertEqual(syms, ["NVDA", "MSFT", "MNQ"])
            syms = store.add_symbol("My Swing", "aapl")
            self.assertIn("AAPL", syms)
            syms = store.remove_symbol("My Swing", "MSFT")
            self.assertNotIn("MSFT", syms)

            # Persistence check
            reloaded = WatchlistStore(path=p)
            self.assertEqual(reloaded.get_symbols("My Swing"), ["NVDA", "MNQ", "AAPL"])
            self.assertTrue(reloaded.delete_watchlist("My Swing"))
            self.assertFalse(reloaded.delete_watchlist("My Swing"))

    def test_stream_plan_multi_watchlist_dedupe_and_cap(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "wl.json"
            sp = Path(td) / "stream.json"
            store = WatchlistStore(path=p, stream_config_path=sp)
            store.create_watchlist("Alpha", ["NVDA", "AAPL", "MSFT"])
            store.create_watchlist("Beta", ["AAPL", "TSLA", "AMD", "PLTR"])
            store.set_stream_config(["Alpha", "Beta"], max_l1_lines=5)

            # Active watchlist not in pool; pinned lists take priority and cap at 5
            plan = store.compute_stream_plan(active_watchlist="Futures Core", active_symbol="MBT")
            self.assertEqual(plan["streamed_count"], 5)
            self.assertEqual(plan["total_unique"], 7)  # MBT + NVDA, AAPL, MSFT, TSLA, AMD, PLTR
            self.assertEqual(plan["active_symbols"][0], "MBT")
            self.assertEqual(len(plan["overflow_symbols"]), 2)

            # Reload persists config
            store2 = WatchlistStore(path=p, stream_config_path=sp)
            self.assertEqual(store2.max_l1_lines, 5)
            self.assertEqual(store2.streamed_watchlists, ["Alpha", "Beta"])


class TestBarCache(unittest.TestCase):
    def test_synthetic_overlays_and_parquet_roundtrip(self):
        spec = resolve_instrument("NVDA")
        bars = generate_synthetic_bars(spec, tf="5m", count=220, seed=7)
        self.assertEqual(len(bars), 220)
        self.assertEqual(normalize_tf("1d"), "1D")
        self.assertEqual(normalize_tf("60m"), "1h")

        ov = compute_overlays(bars)
        for key in ("ema8", "ema21", "sma50", "sma200", "vwap"):
            self.assertIn(key, ov)
            self.assertGreater(len(ov[key]), 0)

        ser = BarSeries("NVDA", "5m", spec.min_tick, bars)
        last_t = ser.bars[-1]["time"]
        updated = ser.update_live_tick(ser.bars[-1]["close"] + 0.25, 100.0, ts_sec=last_t + 10)
        self.assertEqual(updated["time"], last_t)
        self.assertGreaterEqual(updated["high"], updated["close"])
        new_bar = ser.update_live_tick(updated["close"] + 0.50, 50.0, ts_sec=last_t + 305)
        self.assertGreater(new_bar["time"], last_t)
        prior = ser.prior_completed_bar()
        self.assertIsNotNone(prior)
        self.assertEqual(prior["time"], last_t)

        with tempfile.TemporaryDirectory() as td:
            cdir = Path(td)
            out_path = save_bars_parquet("NVDA", "5m", ser.bars, cache_dir=cdir)
            self.assertIsNotNone(out_path)
            self.assertTrue(out_path.exists())
            loaded = load_bars_parquet("NVDA", "5m", cache_dir=cdir)
            self.assertEqual(len(loaded), len(ser.bars))
            self.assertAlmostEqual(loaded[-1]["close"], ser.bars[-1]["close"], places=4)

    def test_et_session_vwap_reset_and_bar_levels(self):
        # Equity 04:00 ET reset
        t_pre = int(dt.datetime(2026, 12, 18, 3, 55, tzinfo=ET_TZ).timestamp())
        t_open = int(dt.datetime(2026, 12, 18, 4, 5, tzinfo=ET_TZ).timestamp())
        eq_bars = [
            {"time": t_pre, "open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0, "volume": 1000.0},
            {"time": t_open, "open": 200.0, "high": 200.0, "low": 200.0, "close": 200.0, "volume": 10.0},
        ]
        ov_eq = compute_overlays(eq_bars, is_future=False, tf="5m")
        self.assertAlmostEqual(ov_eq["vwap"][-1]["value"], 200.0, places=3)
        lvls_eq = compute_bar_levels(eq_bars, is_future=False)
        self.assertEqual(lvls_eq["PDH"], 100.0)
        self.assertEqual(lvls_eq["HOD"], 200.0)

        # Futures 18:00 ET Globex reset
        t_f1 = int(dt.datetime(2026, 12, 17, 17, 55, tzinfo=ET_TZ).timestamp())
        t_f2 = int(dt.datetime(2026, 12, 17, 18, 5, tzinfo=ET_TZ).timestamp())
        fut_bars = [
            {"time": t_f1, "open": 40000.0, "high": 40000.0, "low": 40000.0, "close": 40000.0, "volume": 500.0},
            {"time": t_f2, "open": 42000.0, "high": 42000.0, "low": 42000.0, "close": 42000.0, "volume": 5.0},
        ]
        ov_fut = compute_overlays(fut_bars, is_future=True, tf="5m")
        self.assertAlmostEqual(ov_fut["vwap"][-1]["value"], 42000.0, places=2)
        lvls_fut = compute_bar_levels(fut_bars, is_future=True)
        self.assertEqual(lvls_fut["PDC"], 40000.0)
        self.assertEqual(lvls_fut["LOD"], 42000.0)

        # 1D / 1W have no intraday session VWAP
        self.assertEqual(compute_overlays(eq_bars, is_future=False, tf="1D")["vwap"], [])
        self.assertEqual(compute_overlays(eq_bars, is_future=False, tf="1W")["vwap"], [])

    def test_yahoo_symbol_normalization(self):
        self.assertEqual(normalize_ibkr_symbol("CL=F"), "CL")
        self.assertEqual(normalize_ibkr_symbol("BTC=F"), "MBT")
        self.assertEqual(normalize_ibkr_symbol("GC=F"), "GC")
        self.assertEqual(normalize_ibkr_symbol("/mnq"), "MNQ")
        self.assertIsNone(normalize_ibkr_symbol("^GSPC"))
        self.assertIsNone(normalize_ibkr_symbol("EURUSD=X"))
        self.assertIsNone(normalize_ibkr_symbol("UNKNOWN=F"))


class TestAlertsEngine(unittest.TestCase):
    def test_rvol_pullback_transition_and_cooldown(self):
        now_rth = dt.datetime(2026, 12, 18, 10, 0, tzinfo=ET_TZ)  # 30m into RTH (~18% vol curve)
        self.assertGreater(compute_rvol(500_000, 1_000_000, now_et=now_rth), 2.5)

        with tempfile.TemporaryDirectory() as td:
            refs = SymbolRefStats()
            refs.set_stats("NVDA", {"avg_vol_20d": 1_000_000.0, "ema21": 140.0, "pdh": 145.0, "pdl": 135.0, "pdc": 141.0})
            eng = AlertsEngine(path=Path(td) / "alerts.json", ref_stats=refs)
            self.assertGreaterEqual(len(eng.list_rules()), 3)

            # First quote above EMA21 but high RVOL -> only RVOL fires
            wl_map = {"US Leaders": {"NVDA"}}
            ev1 = eng.evaluate_quote({"symbol": "NVDA", "last": 142.0, "volume": 600_000.0, "pct_chg": 0.7}, now_et=now_rth, watchlist_map=wl_map)
            self.assertTrue(any(e["rule_id"] == "r_rvol_25" for e in ev1))
            self.assertFalse(any(e["rule_id"] == "r_pb_ema21" for e in ev1))

            # Second quote repeats high RVOL -> suppressed by cooldown; crosses below EMA21 -> pullback fires
            ev2 = eng.evaluate_quote({"symbol": "NVDA", "last": 139.5, "volume": 650_000.0, "pct_chg": -1.1}, now_et=now_rth, watchlist_map=wl_map)
            self.assertFalse(any(e["rule_id"] == "r_rvol_25" for e in ev2))
            self.assertTrue(any(e["rule_id"] == "r_pb_ema21" for e in ev2))

            # Staying below EMA21 does NOT re-fire
            ev3 = eng.evaluate_quote({"symbol": "NVDA", "last": 139.0, "volume": 700_000.0, "pct_chg": -1.4}, now_et=now_rth, watchlist_map=wl_map)
            self.assertEqual(ev3, [])

    def test_named_watchlist_scope_fires_across_lists(self):
        with tempfile.TemporaryDirectory() as td:
            refs = SymbolRefStats()
            refs.set_stats("AAPL", {"avg_vol_20d": 1_000_000.0, "ema21": 340.0, "pdc": 345.0})
            refs.set_stats("MBT", {"avg_vol_20d": 50_000.0, "ema21": 46000.0, "pdc": 46500.0})
            eng = AlertsEngine(path=Path(td) / "alerts.json", ref_stats=refs)
            eng.rules = []
            eng.add_rule({
                "id": "r_us_pb",
                "name": "US Leaders PB",
                "scope": "list:US Leaders",
                "condition": "pullback_below_ema",
                "ma_period": "ema21",
            })
            wl_map = {"US Leaders": {"AAPL", "NVDA"}, "Futures Core": {"MBT", "MNQ"}}
            # Viewing Futures Core, MBT quote must NOT fire US Leaders rule
            ev_mbt = eng.evaluate_quote(
                {"symbol": "MBT", "last": 45500.0, "volume": 1000.0, "pct_chg": -2.0},
                active_watchlist_syms=wl_map["Futures Core"],
                watchlist_map=wl_map,
            )
            self.assertEqual(ev_mbt, [])
            # AAPL quote MUST fire US Leaders rule even while active_watchlist is Futures Core!
            ev_aapl = eng.evaluate_quote(
                {"symbol": "AAPL", "last": 338.0, "volume": 5000.0, "pct_chg": -1.0},
                active_watchlist_syms=wl_map["Futures Core"],
                watchlist_map=wl_map,
            )
            self.assertEqual(len(ev_aapl), 1)
            self.assertEqual(ev_aapl[0]["watchlist"], "US Leaders")

    def test_custom_ma_vwap_avwap_and_owl_alerts(self):
        with tempfile.TemporaryDirectory() as td:
            refs = SymbolRefStats()
            refs.set_stats(
                "NVDA",
                {
                    "vol_avg_50d": 100_000.0,
                    "ema10": 140.0,
                    "sma150": 120.0,
                    "pdc": 141.0,
                    "max_down_10": 90_000.0,
                    "max_down_5": 70_000.0,
                },
            )
            eng = AlertsEngine(path=Path(td) / "alerts.json", ref_stats=refs)
            eng.rules = []
            eng.add_rule({
                "id": "r_ema10_pb",
                "name": "PB EMA10",
                "scope": "NVDA",
                "condition": "pullback_below_ma",
                "ma_type": "ema",
                "ma_len": 10,
            })
            eng.add_rule({
                "id": "r_vwap_x",
                "name": "VWAP Cross",
                "scope": "NVDA",
                "condition": "cross_above_vwap",
            })
            eng.add_rule({
                "id": "r_avwap_x",
                "name": "AVWAP Cross",
                "scope": "NVDA",
                "condition": "cross_above_avwap",
            })
            eng.add_rule({
                "id": "r_pp10",
                "name": "PP10",
                "scope": "NVDA",
                "condition": "pocket_pivot_10",
            })
            # First tick seeds prev price below VWAP/AVWAP, pulls back under EMA10
            now_after = dt.datetime(2026, 12, 18, 16, 5, tzinfo=ET_TZ)
            ev1 = eng.evaluate_quote(
                {"symbol": "NVDA", "last": 139.0, "volume": 50_000.0, "pct_chg": -1.4},
                now_et=now_after,
                live_vwap=140.0,
                live_avwaps=[("AVWAP Lo", 140.5)],
            )
            self.assertTrue(any(e["rule_id"] == "r_ema10_pb" for e in ev1))
            # Second tick crosses above VWAP, AVWAP, and prints up-day volume > max_down_10 (PP10)
            ev2 = eng.evaluate_quote(
                {"symbol": "NVDA", "last": 142.0, "volume": 120_000.0, "pct_chg": 0.7},
                now_et=now_after,
                live_vwap=140.0,
                live_avwaps=[("AVWAP Lo", 140.5)],
            )
            ids2 = {e["rule_id"] for e in ev2}
            self.assertIn("r_vwap_x", ids2)
            self.assertIn("r_avwap_x", ids2)
            self.assertIn("r_pp10", ids2)


class TestRvolAndIndicatorStore(unittest.TestCase):
    def test_curves_time_matched_5m_and_owl_classification(self):
        self.assertAlmostEqual(interp_curve(0.0, BO_FRACS), 0.0)
        self.assertAlmostEqual(interp_curve(30.0, BO_FRACS), 0.133, places=3)
        self.assertAlmostEqual(interp_curve(30.0, GAP_FRACS), 0.190, places=3)
        self.assertAlmostEqual(interp_curve(390.0, BO_FRACS), 1.0)
        self.assertGreater(gap_front_load_mult(30.0), 1.35)

        eng = TimeMatchedRvolEngine()
        # 5 historical sessions where first 60m is 200 out of 1000 RTH vol (20%)
        profile = {}
        dvol_map = {}
        for day in range(10, 16):
            d = dt.date(2026, 12, day)
            if d.weekday() >= 5:
                continue
            profile[d] = [(570.0 + i * 5.0, 20.0 if i < 12 else 12.12) for i in range(78)]
            dvol_map[d] = 1200.0
        # Ensure at least 5 weekday sessions
        for d in (dt.date(2026, 12, 7), dt.date(2026, 12, 8)):
            profile[d] = [(570.0 + i * 5.0, 20.0 if i < 12 else 12.12) for i in range(78)]
            dvol_map[d] = 1200.0
        eng.set_5m_profile("TEST", profile)

        now_rth = dt.datetime(2026, 12, 18, 10, 30, tzinfo=ET_TZ)  # 60m after open
        stats = {"vol_avg_50d": 1200.0, "max_down_10": 1000.0, "max_down_5": 900.0}
        # Normal day: today_rth=480, ext=50 -> time-matched RVOL > 1.5x
        res_tm = eng.compute(
            symbol="TEST",
            live_vol=530.0,
            last_price=105.0,
            open_price=101.0,
            prev_close=100.0,
            daily_stats=stats,
            now_et=now_rth,
            today_rth_vol_override=480.0,
            daily_vol_map=dvol_map,
        )
        self.assertEqual(res_tm["mode"], "tm_5m")
        self.assertIsNotNone(res_tm["rvol_tod"])
        self.assertGreater(res_tm["rvol"], 1.5)
        self.assertTrue(res_tm["is_pp10"])

        # Gap day (+6%) triggers gap front-load adjustment
        res_gap = eng.compute(
            symbol="TEST",
            live_vol=530.0,
            last_price=107.0,
            open_price=106.0,
            prev_close=100.0,
            daily_stats=stats,
            now_et=now_rth,
            today_rth_vol_override=480.0,
            daily_vol_map=dvol_map,
        )
        self.assertEqual(res_gap["mode"], "tm_gap")
        self.assertTrue(res_gap["gap_adj"])
        self.assertLess(res_gap["rvol"], res_tm["rvol"])

        # Unknown symbol falls back to calibrated U-curve
        res_cv = eng.compute(
            symbol="NOCACHE",
            live_vol=215.0,
            last_price=100.0,
            open_price=100.0,
            prev_close=100.0,
            daily_stats={"vol_avg_50d": 1000.0},
            now_et=now_rth,
        )
        self.assertEqual(res_cv["mode"], "curve")
        self.assertAlmostEqual(res_cv["rvol"], 1.0, places=1)

        # OWL daily volume classification covers VDU & HVE
        daily = []
        base_t = 1790000000
        for i in range(60):
            daily.append({"time": base_t + i * 86400, "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5, "volume": 1000.0})
        daily[-2]["volume"] = 500.0  # VDU (<= 650)
        daily[-1]["volume"] = 5000.0  # HVE
        cls_bars = classify_daily_volume_bars(daily)
        self.assertEqual(cls_bars[-2]["signal"], "VDU")
        self.assertEqual(cls_bars[-1]["hv_tag"], "HVE")

    def test_indicator_store_crud_and_dynamic_overlays(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "ind.json"
            store = IndicatorStore(path=p)
            store.update_config(
                ma_configs=[
                    {"id": "ema_10", "type": "ema", "period": 10, "color": "#f472b6", "enabled": True},
                    {"id": "sma_150", "type": "sma", "period": 150, "color": "#38bdf8", "enabled": True},
                ],
                show_owl_volume=True,
            )
            spec = resolve_instrument("NVDA")
            bars = generate_synthetic_bars(spec, tf="1D", count=200, seed=11)
            av = store.add_avwap("NVDA", bars[120]["time"], label="AVWAP Test")
            reloaded = IndicatorStore(path=p)
            self.assertEqual(len(reloaded.get_avwaps("NVDA")), 1)
            ov = compute_overlays(
                bars,
                is_future=False,
                tf="1D",
                ma_configs=reloaded.get_config()["ma_configs"],
                anchored_vwaps=reloaded.get_avwaps("NVDA"),
            )
            self.assertIn("ema_10", ov["mas"])
            self.assertIn("sma_150", ov["mas"])
            self.assertEqual(len(ov["avwaps"]), 1)
            self.assertEqual(len(ov["avwaps"][0]["points"]), 80)
            self.assertEqual(len(ov["owl_volume"]), 200)
            self.assertTrue(reloaded.remove_avwap("NVDA", av["id"]))
            self.assertEqual(reloaded.get_avwaps("NVDA"), [])


class TestLiveChartsServer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.port = _free_port()
        cls.base = f"http://127.0.0.1:{cls.port}"
        cls.ws_url = f"ws://127.0.0.1:{cls.port}/ws/stream"
        cfg = uvicorn.Config(serve_live_charts.app, host="127.0.0.1", port=cls.port, log_level="error")
        cls.server = uvicorn.Server(cfg)
        cls.thread = threading.Thread(target=cls.server.run, daemon=True)
        cls.thread.start()
        deadline = time.time() + 10.0
        while time.time() < deadline:
            try:
                code, data = _http_json(f"{cls.base}/api/health", timeout=1.0)
                if code == 200 and data.get("status") == "ok":
                    break
            except Exception:
                time.sleep(0.1)
        else:
            raise RuntimeError("serve_live_charts test server failed to start")

    @classmethod
    def tearDownClass(cls):
        cls.server.should_exit = True
        cls.thread.join(timeout=5.0)

    def test_pages_health_bars_and_watchlist(self):
        with urllib.request.urlopen(f"{self.base}/", timeout=5.0) as resp:
            self.assertEqual(resp.status, 200)
            html = resp.read().decode("utf-8")
            self.assertIn("chart", html.lower())

        code, health = _http_json(f"{self.base}/api/health")
        self.assertEqual(code, 200)
        self.assertEqual(health["app"], "serve_live_charts")
        self.assertEqual(health["mode"], "replay")

        code, rel = _http_json(f"{self.base}/api/reload_dataset", method="POST", payload={})
        self.assertEqual(code, 200)
        self.assertEqual(rel["status"], "reloaded")

        code, bars_resp = _http_json(f"{self.base}/api/bars?symbol=NVDA&tf=5m")
        self.assertEqual(code, 200)
        self.assertEqual(bars_resp["symbol"], "NVDA")
        self.assertGreater(len(bars_resp["bars"]), 100)
        self.assertIn("ema8", bars_resp["overlays"])

        # 2m timeframe support
        self.assertEqual(normalize_tf("2min"), "2m")
        code, bars_2m = _http_json(f"{self.base}/api/bars?symbol=NVDA&tf=2m")
        self.assertEqual(code, 200)
        self.assertEqual(bars_2m["tf"], "2m")
        self.assertGreater(len(bars_2m["bars"]), 100)

        code, wl_resp = _http_json(f"{self.base}/api/watchlist/select", method="POST", payload={"name": "Futures Core"})
        self.assertEqual(code, 200)
        self.assertEqual(wl_resp["active_watchlist"], "Futures Core")
        self.assertIn("MNQ", wl_resp["watchlist_symbols"])

        # Alerts CRUD + test alert API
        code, al_get = _http_json(f"{self.base}/api/alerts")
        self.assertEqual(code, 200)
        self.assertIn("rules", al_get)

        code, al_add = _http_json(
            f"{self.base}/api/alerts/rule",
            method="POST",
            payload={"id": "r_tmp_test", "name": "Temp Test", "scope": "NVDA", "condition": "price_above", "threshold": 500.0},
        )
        self.assertEqual(code, 200)
        self.assertTrue(any(r["id"] == "r_tmp_test" for r in al_add["rules"]))

        code, al_tog = _http_json(f"{self.base}/api/alerts/rule/toggle", method="POST", payload={"id": "r_tmp_test", "enabled": False})
        self.assertEqual(code, 200)
        self.assertFalse(al_tog["rule"]["enabled"])

        code, al_tst = _http_json(f"{self.base}/api/alerts/test", method="POST", payload={"symbol": "NVDA"})
        self.assertEqual(code, 200)
        self.assertEqual(al_tst["alert"]["symbol"], "NVDA")

        code, al_del = _http_json(f"{self.base}/api/alerts/rule/delete", method="POST", payload={"id": "r_tmp_test"})
        self.assertEqual(code, 200)
        self.assertFalse(any(r["id"] == "r_tmp_test" for r in al_del["rules"]))

        # Stream pool config GET/POST + restore original config
        code, sc_orig = _http_json(f"{self.base}/api/stream/config")
        self.assertEqual(code, 200)
        orig_plan = sc_orig["stream_plan"]
        self.assertIn("active_symbols", orig_plan)
        try:
            code, sc_set = _http_json(
                f"{self.base}/api/stream/config",
                method="POST",
                payload={"streamed_watchlists": ["Weekend / Overnight", "Futures Core"], "max_l1_lines": 50},
            )
            self.assertEqual(code, 200)
            self.assertEqual(sc_set["stream_plan"]["max_l1_lines"], 50)
            self.assertEqual(sc_set["stream_plan"]["streamed_watchlists"], ["Weekend / Overnight", "Futures Core"])
        finally:
            _http_json(
                f"{self.base}/api/stream/config",
                method="POST",
                payload={
                    "streamed_watchlists": orig_plan["streamed_watchlists"],
                    "max_l1_lines": orig_plan["max_l1_lines"],
                },
            )

        # Indicators & Anchored VWAP API CRUD (restore original config cleanly)
        code, ind_orig = _http_json(f"{self.base}/api/indicators/config")
        self.assertEqual(code, 200)
        orig_cfg = ind_orig["config"]
        try:
            custom_mas = list(orig_cfg["ma_configs"]) + [
                {"id": "ema_10_tmp", "type": "ema", "period": 10, "color": "#f472b6", "enabled": True}
            ]
            code, ind_set = _http_json(
                f"{self.base}/api/indicators/config",
                method="POST",
                payload={"ma_configs": custom_mas, "show_bid_ask": False},
            )
            self.assertEqual(code, 200)
            self.assertIn("ema_10_tmp", ind_set["chart"]["overlays"]["mas"])
            self.assertFalse(ind_set["config"]["show_bid_ask"])

            anchor_ts = int(ind_set["chart"]["bars"][-30]["time"])
            code, av_add = _http_json(
                f"{self.base}/api/indicators/avwap/add",
                method="POST",
                payload={"symbol": "NVDA", "anchor_ts": anchor_ts, "label": "TmpAV"},
            )
            self.assertEqual(code, 200)
            av_id = av_add["avwap"]["id"]
            self.assertTrue(any(a["id"] == av_id for a in av_add["chart"]["overlays"]["avwaps"]))

            code, av_rm = _http_json(
                f"{self.base}/api/indicators/avwap/remove",
                method="POST",
                payload={"symbol": "NVDA", "id": av_id},
            )
            self.assertEqual(code, 200)
            self.assertFalse(any(a["id"] == av_id for a in av_rm["chart"]["overlays"]["avwaps"]))
        finally:
            _http_json(f"{self.base}/api/indicators/config", method="POST", payload=orig_cfg)

    def test_das_entry_risk_sizing_actions_and_connect_failure(self):
        # Reset risk config to deterministic risk mode
        code, _ = _http_json(
            f"{self.base}/api/risk/config",
            method="POST",
            payload={
                "sizing_mode": "risk",
                "default_risk_dollars": 250.0,
                "max_notional_usd": 50000.0,
                "split_bracket": True,
            },
        )
        self.assertEqual(code, 200)

        code, bars_resp = _http_json(f"{self.base}/api/bars?symbol=NVDA&tf=5m")
        self.assertEqual(code, 200)
        ref = float(bars_resp["bars"][-1]["close"])
        stop_px = round(ref - 2.00, 2)

        # Equalized risk ($250 / $2 = 125 shares) & notional cap respected
        code, entry_resp = _http_json(
            f"{self.base}/api/order/das-entry",
            method="POST",
            payload={
                "symbol": "NVDA",
                "action": "BUY",
                "entry_mode": "lmt",
                "entry_price": round(ref, 2),
                "stop_price": stop_px,
                "attach_bracket": True,
            },
        )
        self.assertEqual(code, 200, f"das-entry failed: {entry_resp}")
        self.assertTrue(entry_resp["ok"])
        expected_max_notional_qty = max(1, int(50000.0 // ref))
        self.assertLessEqual(entry_resp["qty"], min(125, expected_max_notional_qty))
        self.assertGreaterEqual(len(entry_resp["orders"]), 1)

        # Fill a market position directly so scale_25, trail_prior_bar, breakeven, flatten work
        code, mkt_resp = _http_json(
            f"{self.base}/api/order/das-entry",
            method="POST",
            payload={
                "symbol": "NVDA",
                "action": "BUY",
                "entry_mode": "mkt",
                "stop_price": stop_px,
                "qty": 8,
                "attach_bracket": True,
            },
        )
        self.assertEqual(code, 200, f"mkt das-entry failed: {mkt_resp}")

        code, scale_resp = _http_json(
            f"{self.base}/api/order/action",
            method="POST",
            payload={"symbol": "NVDA", "action": "scale_25"},
        )
        self.assertEqual(code, 200, f"scale_25 failed: {scale_resp}")
        self.assertEqual(scale_resp["qty"], 2)

        ser_5m = serve_live_charts.runtime._ensure_series("NVDA", "5m")
        pb_5m = ser_5m.prior_completed_bar()
        saved_q5 = dict(serve_live_charts.runtime.quotes.get("NVDA", {}))
        if pb_5m:
            serve_live_charts.runtime.quotes["NVDA"] = {
                **saved_q5,
                "bid": float(pb_5m["low"]) + 1.00,
                "ask": float(pb_5m["low"]) + 1.05,
                "last": float(pb_5m["low"]) + 1.02,
            }
        try:
            code, trail_resp = _http_json(
                f"{self.base}/api/order/action",
                method="POST",
                payload={"symbol": "NVDA", "action": "trail_prior_bar"},
            )
            self.assertEqual(code, 200, f"trail_prior_bar failed: {trail_resp}")
            self.assertIn("stop_price", trail_resp)
            self.assertEqual(trail_resp["tf"], "5m")
        finally:
            serve_live_charts.runtime.quotes["NVDA"] = saved_q5

        code, be_resp = _http_json(
            f"{self.base}/api/order/action",
            method="POST",
            payload={"symbol": "NVDA", "action": "breakeven"},
        )
        self.assertEqual(code, 200, f"breakeven failed: {be_resp}")

        code, flat_resp = _http_json(
            f"{self.base}/api/order/action",
            method="POST",
            payload={"symbol": "NVDA", "action": "flatten"},
        )
        self.assertEqual(code, 200, f"flatten failed: {flat_resp}")

        # Anti-reversal regression test: Buy 10 with bracket, scale_50 -> remaining SL & TP <= 5
        code, b2m = _http_json(f"{self.base}/api/bars?symbol=NVDA&tf=2m")
        self.assertEqual(code, 200)
        ref2 = float(b2m["bars"][-1]["close"])
        code, mkt10 = _http_json(
            f"{self.base}/api/order/das-entry",
            method="POST",
            payload={
                "symbol": "NVDA",
                "action": "BUY",
                "entry_mode": "mkt",
                "stop_price": round(ref2 - 2.00, 2),
                "qty": 10,
                "attach_bracket": True,
                "split_bracket": True,
            },
        )
        self.assertEqual(code, 200, f"mkt10 failed: {mkt10}")
        time.sleep(0.30)  # Clear 250ms click-debounce window after prior scale_25
        code, sc50 = _http_json(
            f"{self.base}/api/order/action",
            method="POST",
            payload={"symbol": "NVDA", "action": "scale_50"},
        )
        self.assertEqual(code, 200, f"scale_50 failed: {sc50}")
        self.assertEqual(sc50["remaining_qty"], 5)
        code, st_after = _http_json(f"{self.base}/api/orders/sync", method="POST", payload={})
        self.assertEqual(code, 200)
        open_nvda = [o for o in st_after["orders"] if o["symbol"] == "NVDA" and o["status"] in ("PreSubmitted", "Submitted", "PendingSubmit")]
        sl_sum = sum(o["qty"] for o in open_nvda if o["order_type"] in ("STP", "STP LMT") and o["action"] == "SELL")
        tp_sum = sum(o["qty"] for o in open_nvda if o["order_type"] == "LMT" and o["parent_id"] != 0 and o["action"] == "SELL")
        self.assertLessEqual(sl_sum, 5, f"Remaining SL qty {sl_sum} exceeds remaining position 5!")
        self.assertLessEqual(tp_sum, 5, f"Remaining TP qty {tp_sum} exceeds remaining position 5!")

        # Trail safety test: rejects moving Long stop to/above current market
        ser_2m = serve_live_charts.runtime._ensure_series("NVDA", "2m")
        pb_2m = ser_2m.prior_completed_bar()
        if pb_2m:
            saved_q = dict(serve_live_charts.runtime.quotes.get("NVDA", {}))
            try:
                serve_live_charts.runtime.quotes["NVDA"] = {
                    **saved_q,
                    "bid": float(pb_2m["low"]) - 0.50,
                    "ask": float(pb_2m["low"]) - 0.40,
                    "last": float(pb_2m["low"]) - 0.45,
                }
                code, bad_trail = _http_json(
                    f"{self.base}/api/order/action",
                    method="POST",
                    payload={"symbol": "NVDA", "action": "trail_prior_bar"},
                )
                self.assertEqual(code, 400)
                self.assertIn("trigger immediately", bad_trail.get("error", ""))
            finally:
                serve_live_charts.runtime.quotes["NVDA"] = saved_q

        # Custom scale_pct validation & execution (33% of 5 -> 2 closed, 3 remaining; invalid 0/150 -> 400)
        code, bad_zero = _http_json(
            f"{self.base}/api/order/action",
            method="POST",
            payload={"symbol": "NVDA", "action": "scale_pct", "pct": 0},
        )
        self.assertEqual(code, 400)
        code, bad_over = _http_json(
            f"{self.base}/api/order/action",
            method="POST",
            payload={"symbol": "NVDA", "action": "scale_pct", "pct": 150},
        )
        self.assertEqual(code, 400)
        code, sc33 = _http_json(
            f"{self.base}/api/order/action",
            method="POST",
            payload={"symbol": "NVDA", "action": "scale_pct", "pct": 33},
        )
        self.assertEqual(code, 200, f"scale_pct 33 failed: {sc33}")
        self.assertEqual(sc33["qty"], 2)
        self.assertEqual(sc33["remaining_qty"], 3)
        code, sc100 = _http_json(
            f"{self.base}/api/order/action",
            method="POST",
            payload={"symbol": "NVDA", "action": "scale_pct", "pct": 100},
        )
        self.assertEqual(code, 200, f"scale_pct 100 failed: {sc100}")
        self.assertEqual(sc100["qty"], 3)
        self.assertEqual(sc100["remaining_qty"], 0)

        # Clean up Sim state
        _http_json(f"{self.base}/api/order/action", method="POST", payload={"symbol": "NVDA", "action": "flatten"})

        # Auto-Trail rejects when flat
        code, flat_at = _http_json(
            f"{self.base}/api/order/auto-trail",
            method="POST",
            payload={"symbol": "NVDA", "enabled": True, "tf": "2m", "buffer": 0.25, "buffer_unit": "$"},
        )
        self.assertEqual(code, 400)

        # Manual buffer threshold ($0.25 below prior 2m low) + Auto-Trail arm / ratchet-up / ratchet-skip / stop
        ser_2m = serve_live_charts.runtime._ensure_series("NVDA", "2m")
        last_t = int(ser_2m.bars[-1]["time"])
        base_px = float(ser_2m.bars[-1]["close"])
        saved_q_at = dict(serve_live_charts.runtime.quotes.get("NVDA", {}))
        saved_bars = list(ser_2m.bars)
        try:
            serve_live_charts.runtime.quotes["NVDA"] = {
                **saved_q_at,
                "bid": base_px + 2.00,
                "ask": base_px + 2.05,
                "last": base_px + 2.02,
            }
            serve_live_charts.runtime.sim_exec.update_market("NVDA", base_px + 2.02, base_px + 2.00, base_px + 2.05)
            time.sleep(0.30)
            code, mkt_at = _http_json(
                f"{self.base}/api/order/das-entry",
                method="POST",
                payload={
                    "symbol": "NVDA",
                    "action": "BUY",
                    "entry_mode": "mkt",
                    "stop_price": round(base_px - 3.00, 2),
                    "qty": 6,
                    "attach_bracket": True,
                    "split_bracket": True,
                },
            )
            self.assertEqual(code, 200, f"mkt_at failed: {mkt_at}")

            # Arm Auto-Trail on 2m with $0.25 buffer
            code, at_on = _http_json(
                f"{self.base}/api/order/auto-trail",
                method="POST",
                payload={"symbol": "NVDA", "enabled": True, "tf": "2m", "buffer": 0.25, "buffer_unit": "$"},
            )
            self.assertEqual(code, 200, f"auto-trail arm failed: {at_on}")
            self.assertTrue(at_on["auto_trails"]["NVDA"]["enabled"])

            # Simulate a higher completed 2m candle (low = base_px + 0.50 -> target = base_px + 0.25)
            ser_2m.bars.append({"time": last_t + 120, "open": base_px + 0.60, "high": base_px + 1.50, "low": base_px + 0.50, "close": base_px + 1.20, "volume": 100.0})
            ser_2m.bars.append({"time": last_t + 240, "open": base_px + 1.20, "high": base_px + 2.10, "low": base_px + 1.10, "close": base_px + 2.00, "volume": 50.0})
            time.sleep(1.1)  # Allow _auto_trail_loop (0.5s tick) to trigger
            st_trail = serve_live_charts.runtime.sim_exec.get_open_orders("NVDA")
            sl_stops = [o.stop_price for o in st_trail if o.order_type in ("STP", "STP LMT") and o.action == "SELL"]
            self.assertGreaterEqual(len(sl_stops), 2)
            for sp in sl_stops:
                self.assertAlmostEqual(sp, round(base_px + 0.25, 2), places=2)

            # Simulate a LOWER completed 2m candle (low = base_px - 1.00) -> ratchet-only MUST NOT lower stops!
            ser_2m.bars.append({"time": last_t + 360, "open": base_px + 1.90, "high": base_px + 2.00, "low": base_px - 1.00, "close": base_px + 1.80, "volume": 100.0})
            ser_2m.bars.append({"time": last_t + 480, "open": base_px + 1.80, "high": base_px + 2.20, "low": base_px + 1.70, "close": base_px + 2.05, "volume": 50.0})
            time.sleep(1.1)
            st_trail2 = serve_live_charts.runtime.sim_exec.get_open_orders("NVDA")
            sl_stops2 = [o.stop_price for o in st_trail2 if o.order_type in ("STP", "STP LMT") and o.action == "SELL"]
            for sp in sl_stops2:
                self.assertAlmostEqual(sp, round(base_px + 0.25, 2), places=2)

            # Manual Stop button disables Auto-Trail
            code, at_off = _http_json(
                f"{self.base}/api/order/auto-trail",
                method="POST",
                payload={"symbol": "NVDA", "enabled": False},
            )
            self.assertEqual(code, 200)
            self.assertNotIn("NVDA", at_off["auto_trails"])

            # Re-arm and verify FLATTEN auto-disarms
            _http_json(
                f"{self.base}/api/order/auto-trail",
                method="POST",
                payload={"symbol": "NVDA", "enabled": True, "tf": "2m", "buffer": 4, "buffer_unit": "tks"},
            )
            _http_json(f"{self.base}/api/order/action", method="POST", payload={"symbol": "NVDA", "action": "flatten"})
            code, at_chk = _http_json(f"{self.base}/api/order/auto-trail")
            self.assertNotIn("NVDA", at_chk["auto_trails"])
        finally:
            ser_2m.bars = saved_bars
            serve_live_charts.runtime.quotes["NVDA"] = saved_q_at
            serve_live_charts.runtime.auto_trails.clear()

        # Unreachable IBKR port returns 400 and stays in replay mode
        code, conn_resp = _http_json(
            f"{self.base}/api/connection/connect",
            method="POST",
            payload={"mode": "ibkr", "ibkr_target": "custom", "ibkr_host": "127.0.0.1", "ibkr_port": 1},
        )
        self.assertEqual(code, 400)
        self.assertFalse(conn_resp["ok"])
        self.assertEqual(conn_resp["health"]["mode"], "replay")

    def test_websocket_init_state(self):
        async def _check():
            async with websockets.connect(self.ws_url, open_timeout=5.0) as ws:
                raw = await asyncio.wait_for(ws.recv(), timeout=5.0)
                msg = json.loads(raw)
                self.assertEqual(msg.get("type"), "init_state")
                self.assertIn("state", msg)
                self.assertIn("watchlists", msg["state"])
                await ws.send("ping")
                pong = json.loads(await asyncio.wait_for(ws.recv(), timeout=5.0))
                while pong.get("type") != "pong":
                    pong = json.loads(await asyncio.wait_for(ws.recv(), timeout=5.0))
                self.assertEqual(pong.get("type"), "pong")

        asyncio.run(_check())

    def test_per_ticker_indicator_and_avwap_isolation_api(self):
        saved_store = serve_live_charts.runtime.indicators
        try:
            with tempfile.TemporaryDirectory() as td:
                serve_live_charts.runtime.indicators = IndicatorStore(path=Path(td) / "ind.json")

                # Add AVWAP, custom MA EMA 13, and Pine flags ONLY on AAPL
                code, res_cfg = _http_json(
                    f"{self.base}/api/indicators/config",
                    method="POST",
                    payload={
                        "symbol": "AAPL",
                        "ma_configs": [{"id": "ema_13", "type": "ema", "period": 13, "color": "#f472b6", "enabled": True}],
                        "show_bid_ask": False,
                        "pine_indicators": {"morales_620": True, "ticker_info": True, "uc_ma_gap": True, "bb_ss": True},
                    },
                )
                self.assertEqual(code, 200)
                self.assertTrue(res_cfg["config"]["is_custom"])
                self.assertTrue(res_cfg["chart"]["pine"]["morales_620"]["enabled"])
                self.assertTrue(res_cfg["chart"]["pine"]["ticker_info"]["enabled"])

                code, res_av = _http_json(
                    f"{self.base}/api/indicators/avwap/add",
                    method="POST",
                    payload={"symbol": "AAPL", "anchor_ts": 1790000000, "label": "AAPL Anchor"},
                )
                self.assertEqual(code, 200)
                self.assertEqual(len(res_av["chart"]["avwaps"]), 1)

                # Check NVDA: MUST NOT receive AAPL's AVWAP, EMA 13, show_bid_ask=False, or Pine flags!
                code, nv_bars = _http_json(f"{self.base}/api/bars?symbol=NVDA&tf=1D")
                self.assertEqual(code, 200)
                self.assertEqual(nv_bars["avwaps"], [])
                self.assertFalse(nv_bars["indicator_config"]["is_custom"])
                self.assertTrue(nv_bars["indicator_config"]["show_bid_ask"])
                self.assertNotIn("ema_13", [m["id"] for m in nv_bars["indicator_config"]["ma_configs"]])
                self.assertFalse(nv_bars["indicator_config"]["pine_indicators"]["morales_620"])
                self.assertNotIn("morales_620", nv_bars["pine"])

                # Switch back to AAPL: MUST retain ALL custom settings & AVWAP
                code, aa_bars = _http_json(f"{self.base}/api/bars?symbol=AAPL&tf=5m")
                self.assertEqual(code, 200)
                self.assertEqual(len(aa_bars["avwaps"]), 1)
                self.assertEqual(aa_bars["avwaps"][0]["label"], "AAPL Anchor")
                self.assertTrue(aa_bars["indicator_config"]["is_custom"])
                self.assertFalse(aa_bars["indicator_config"]["show_bid_ask"])
                self.assertEqual([m["id"] for m in aa_bars["indicator_config"]["ma_configs"]], ["ema_13"])
                self.assertTrue(aa_bars["pine"]["morales_620"]["enabled"])

                # Reset AAPL back to default template
                code, rst = _http_json(f"{self.base}/api/indicators/reset", method="POST", payload={"symbol": "AAPL"})
                self.assertEqual(code, 200)
                self.assertFalse(rst["config"]["is_custom"])
                self.assertFalse(rst["config"]["pine_indicators"]["morales_620"])
        finally:
            serve_live_charts.runtime.indicators = saved_store

    def test_stop_modes_atr_pct_usd_and_custom_risk(self):
        import math
        # Verify tf_atr14 differs across timeframes on NVDA
        code, b5 = _http_json(f"{self.base}/api/bars?symbol=NVDA&tf=5m")
        self.assertEqual(code, 200)
        code, b1d = _http_json(f"{self.base}/api/bars?symbol=NVDA&tf=1D")
        self.assertEqual(code, 200)
        atr5 = b5.get("tf_atr14")
        atr1d = b1d.get("tf_atr14")
        self.assertIsNotNone(atr5)
        self.assertIsNotNone(atr1d)
        self.assertGreater(atr5, 0.0)
        self.assertGreater(atr1d, 0.0)
        self.assertNotAlmostEqual(atr5, atr1d, places=3)

        # Switch back to 5m so active_tf is 5m for atr stop mode
        code, b5 = _http_json(f"{self.base}/api/bars?symbol=NVDA&tf=5m")
        self.assertEqual(code, 200)
        ref = round(float(b5["bars"][-1]["close"]), 2)
        atr5 = float(b5["tf_atr14"])

        # Custom arbitrary $175 risk
        code, _ = _http_json(
            f"{self.base}/api/risk/config",
            method="POST",
            payload={"sizing_mode": "risk", "default_risk_dollars": 175.0, "max_notional_usd": 250000.0, "max_pos_cap_enabled": False},
        )
        self.assertEqual(code, 200)

        # 1) ATR mode (1.5x current 5m ATR)
        code, r_atr = _http_json(
            f"{self.base}/api/order/das-entry",
            method="POST",
            payload={
                "symbol": "NVDA",
                "action": "BUY",
                "entry_mode": "lmt",
                "entry_price": ref,
                "stop_mode": "atr",
                "stop_value": 1.5,
                "attach_bracket": True,
                "override_fat_finger": True,
            },
        )
        self.assertEqual(code, 200, f"atr mode failed: {r_atr}")
        exp_atr_sl = round(ref - max(0.01, atr5 * 1.5), 2)
        self.assertAlmostEqual(r_atr["stop_price"], exp_atr_sl, delta=0.02)
        exp_atr_qty = max(1, math.floor(175.0 / abs(ref - r_atr["stop_price"])))
        self.assertEqual(r_atr["qty"], exp_atr_qty)

        # 2) % Price mode (1.5%)
        code, r_pct = _http_json(
            f"{self.base}/api/order/das-entry",
            method="POST",
            payload={
                "symbol": "NVDA",
                "action": "BUY",
                "entry_mode": "lmt",
                "entry_price": ref,
                "stop_mode": "pct",
                "stop_value": 1.5,
                "attach_bracket": True,
                "override_fat_finger": True,
            },
        )
        self.assertEqual(code, 200, f"pct mode failed: {r_pct}")
        exp_pct_sl = round(ref - max(0.01, ref * 0.015), 2)
        self.assertAlmostEqual(r_pct["stop_price"], exp_pct_sl, delta=0.02)
        exp_pct_qty = max(1, math.floor(175.0 / abs(ref - r_pct["stop_price"])))
        self.assertEqual(r_pct["qty"], exp_pct_qty)

        # 3) $ Distance mode ($2.50)
        code, r_usd = _http_json(
            f"{self.base}/api/order/das-entry",
            method="POST",
            payload={
                "symbol": "NVDA",
                "action": "SELL",
                "entry_mode": "lmt",
                "entry_price": ref,
                "stop_mode": "usd",
                "stop_value": 2.50,
                "attach_bracket": True,
                "override_fat_finger": True,
            },
        )
        self.assertEqual(code, 200, f"usd mode failed: {r_usd}")
        self.assertAlmostEqual(r_usd["stop_price"], round(ref + 2.50, 2), places=2)
        self.assertEqual(r_usd["qty"], 70)  # floor(175 / 2.50) == 70

    def test_adaptive_order_mode_persists_and_attaches(self):
        code, cfg_r = _http_json(
            f"{self.base}/api/risk/config",
            method="POST",
            payload={"adaptive_mode": "Patient"},
        )
        self.assertEqual(code, 200)
        self.assertEqual(cfg_r["risk"]["adaptive_mode"], "Patient")

        code, h = _http_json(f"{self.base}/api/health")
        self.assertEqual(code, 200)
        self.assertEqual(h["risk"]["adaptive_mode"], "Patient")

        code, b5 = _http_json(f"{self.base}/api/bars?symbol=NVDA&tf=5m")
        self.assertEqual(code, 200)
        ref = round(float(b5["bars"][-1]["close"]), 2)

        # Bracket entry with explicit Urgent adaptive
        code, r_urg = _http_json(
            f"{self.base}/api/order/das-entry",
            method="POST",
            payload={
                "symbol": "NVDA",
                "action": "BUY",
                "entry_mode": "lmt",
                "entry_price": ref,
                "stop_mode": "usd",
                "stop_value": 1.0,
                "attach_bracket": True,
                "adaptive": "Urgent",
                "override_fat_finger": True,
            },
        )
        self.assertEqual(code, 200, f"urgent adaptive bracket failed: {r_urg}")
        entries = [o for o in r_urg["orders"] if o["role"] == "ENTRY"]
        self.assertTrue(entries and all(o["adaptive"] == "Urgent" for o in entries))

        # Naked entry with Normal adaptive
        code, r_nrm = _http_json(
            f"{self.base}/api/order/das-entry",
            method="POST",
            payload={
                "symbol": "NVDA",
                "action": "BUY",
                "entry_mode": "lmt",
                "entry_price": ref,
                "qty": 5,
                "attach_bracket": False,
                "adaptive": "Normal",
                "override_fat_finger": True,
            },
        )
        self.assertEqual(code, 200, f"normal adaptive naked failed: {r_nrm}")
        self.assertEqual(r_nrm["order"]["adaptive"], "Normal")

        # Invalid adaptive value safely coerces to Off (sleep past 250ms duplicate-click debounce)
        time.sleep(0.30)
        code, r_bad = _http_json(
            f"{self.base}/api/order/das-entry",
            method="POST",
            payload={
                "symbol": "NVDA",
                "action": "BUY",
                "entry_mode": "lmt",
                "entry_price": ref,
                "qty": 5,
                "attach_bracket": False,
                "adaptive": "BogusMode",
                "override_fat_finger": True,
            },
        )
        self.assertEqual(code, 200, f"invalid adaptive coercion failed: {r_bad}")
        self.assertEqual(r_bad["order"]["adaptive"], "Off")

        # Cleanup orders/position & restore Off so subsequent tests start flat
        _http_json(f"{self.base}/api/order/action", method="POST", payload={"symbol": "NVDA", "action": "flatten"})
        _http_json(f"{self.base}/api/order/action", method="POST", payload={"symbol": "NVDA", "action": "cancel_all"})
        _http_json(f"{self.base}/api/risk/config", method="POST", payload={"adaptive_mode": "Off"})

    def test_das_entry_stp_stplmt_and_modify_order_type(self):
        code, b5 = _http_json(f"{self.base}/api/bars?symbol=NVDA&tf=5m")
        self.assertEqual(code, 200)
        ref = round(float(b5["bars"][-1]["close"]), 2)

        # STP entry
        code, r_stp = _http_json(
            f"{self.base}/api/order/das-entry",
            method="POST",
            payload={
                "symbol": "NVDA",
                "action": "BUY",
                "entry_mode": "stp",
                "entry_price": round(ref + 0.50, 2),
                "qty": 3,
                "attach_bracket": False,
                "override_fat_finger": True,
            },
        )
        self.assertEqual(code, 200, f"stp entry failed: {r_stp}")
        self.assertEqual(r_stp["order"]["order_type"], "STP")
        self.assertIsNotNone(r_stp["order"]["stop_price"])
        oid = r_stp["order"]["order_id"]

        # STP LMT entry
        time.sleep(0.30)
        code, r_sl = _http_json(
            f"{self.base}/api/order/das-entry",
            method="POST",
            payload={
                "symbol": "NVDA",
                "action": "BUY",
                "entry_mode": "stp_lmt",
                "entry_price": round(ref + 0.75, 2),
                "qty": 3,
                "attach_bracket": False,
                "override_fat_finger": True,
            },
        )
        self.assertEqual(code, 200, f"stp_lmt entry failed: {r_sl}")
        self.assertEqual(r_sl["order"]["order_type"], "STP LMT")
        self.assertIsNotNone(r_sl["order"]["limit_price"])
        self.assertIsNotNone(r_sl["order"]["stop_price"])

        # Modify working STP -> LMT -> MKT (fills in SIM)
        code, m_lmt = _http_json(
            f"{self.base}/api/order/modify-batch",
            method="POST",
            payload={"modifications": [{"order_id": oid, "symbol": "NVDA", "new_order_type": "LMT"}]},
        )
        self.assertEqual(code, 200, f"modify STP->LMT failed: {m_lmt}")
        self.assertEqual(m_lmt["orders"][0]["order_type"], "LMT")

        code, m_mkt = _http_json(
            f"{self.base}/api/order/modify-batch",
            method="POST",
            payload={"modifications": [{"order_id": oid, "symbol": "NVDA", "new_order_type": "MKT"}]},
        )
        self.assertEqual(code, 200, f"modify LMT->MKT failed: {m_mkt}")
        self.assertEqual(m_mkt["orders"][0]["order_type"], "MKT")
        self.assertEqual(m_mkt["orders"][0]["status"], "Filled")

        # Cleanup flat
        _http_json(f"{self.base}/api/order/action", method="POST", payload={"symbol": "NVDA", "action": "flatten"})
        _http_json(f"{self.base}/api/order/action", method="POST", payload={"symbol": "NVDA", "action": "cancel_all"})

        # Verify buffer_unit="pts" matches "$" in compute_trail_target
        t_pts, pb_pts = serve_live_charts.runtime.compute_trail_target("NVDA", "5m", 10, buffer=0.25, buffer_unit="pts")
        t_usd, pb_usd = serve_live_charts.runtime.compute_trail_target("NVDA", "5m", 10, buffer=0.25, buffer_unit="$")
        self.assertIsNotNone(pb_pts)
        self.assertAlmostEqual(t_pts, t_usd, places=4)
        self.assertAlmostEqual(t_pts, round(float(pb_pts["low"]) - 0.25, 2), places=2)

    def test_das_entry_rejects_over_budget_risk_sizing(self):
        orig_risk = (
            serve_live_charts.runtime.risk_cfg.sizing_mode,
            serve_live_charts.runtime.risk_cfg.default_risk_dollars,
            serve_live_charts.runtime.risk_cfg.split_bracket,
        )
        try:
            code, _ = _http_json(
                f"{self.base}/api/risk/config",
                method="POST",
                payload={"sizing_mode": "risk", "default_risk_dollars": 10.0, "split_bracket": True},
            )
            self.assertEqual(code, 200)
            code, resp = _http_json(
                f"{self.base}/api/order/das-entry",
                method="POST",
                payload={
                    "symbol": "MNQ",
                    "action": "BUY",
                    "entry_mode": "lmt",
                    "entry_price": 28236.0,
                    "stop_price": 28211.0,  # 25 pts * $2/pt = $50/u > $10 budget
                    "attach_bracket": True,
                    "split_bracket": True,
                    "override_fat_finger": True,
                },
            )
            self.assertEqual(code, 400)
            self.assertFalse(resp["ok"])
            self.assertIn("$50.00/u", resp["error"])
        finally:
            _http_json(
                f"{self.base}/api/risk/config",
                method="POST",
                payload={
                    "sizing_mode": orig_risk[0],
                    "default_risk_dollars": orig_risk[1],
                    "split_bracket": orig_risk[2],
                },
            )


class TestPerTickerAndPineIndicators(unittest.TestCase):
    def test_indicator_store_per_symbol_and_default_promotion(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "ind.json"
            # Seed legacy flat format to verify migration
            p.write_text(json.dumps({
                "ma_configs": [{"id": "ema_9", "type": "ema", "period": 9, "color": "#38bdf8", "enabled": True}],
                "show_vwap": False,
                "anchored_vwaps": {"MSFT": [{"id": "av1", "anchor_ts": 1790000000, "label": "MSFT AV", "color": "#e879f9"}]},
            }), encoding="utf-8")
            st = IndicatorStore(path=p)
            self.assertFalse(st.get_config("NVDA")["show_vwap"])
            self.assertEqual(len(st.get_avwaps("MSFT")), 1)
            self.assertEqual(st.get_avwaps("NVDA"), [])

            # Customize TSLA only
            st.update_config(symbol="TSLA", show_vwap=True, pine_indicators={"bb_ss": True})
            self.assertTrue(st.get_config("TSLA")["is_custom"])
            self.assertTrue(st.get_config("TSLA")["show_vwap"])
            self.assertTrue(st.get_config("TSLA")["pine_indicators"]["bb_ss"])
            self.assertFalse(st.get_config("NVDA")["show_vwap"])
            self.assertFalse(st.get_config("NVDA")["pine_indicators"]["bb_ss"])

            # Promote TSLA as default
            st.update_config(symbol="TSLA", apply_as_default=True)
            self.assertTrue(st.get_config("NVDA")["show_vwap"])
            self.assertTrue(st.get_config("NVDA")["pine_indicators"]["bb_ss"])

            # Reload from disk and verify persistence
            st2 = IndicatorStore(path=p)
            self.assertTrue(st2.get_config("AMD")["pine_indicators"]["bb_ss"])
            self.assertEqual(len(st2.get_avwaps("MSFT")), 1)

    def test_morales_620_and_bb_ss_and_uc_and_ticker_info(self):
        import math
        from live_charts.pine_indicators import (
            compute_bb_ss,
            compute_morales_620,
            compute_ticker_info,
            compute_uc_ma_gap,
        )
        from live_charts.bar_cache import load_local_daily_bars

        # Synthetic wave bars -> guarantees EMA 6/20 & MACD flips + Back Burner fire
        base_t = 1790000000
        wave_bars = []
        for i in range(90):
            px = 100.0 + 8.0 * math.sin(i * 0.28) + i * 0.12
            wave_bars.append({
                "time": base_t + i * 300,
                "open": round(px - 0.3, 2),
                "high": round(px + 1.2, 2),
                "low": round(px - 1.4, 2),
                "close": round(px, 2),
                "volume": 1000.0 + i * 10.0,
            })

        r620 = compute_morales_620(wave_bars, is_future=False, tf="5m")
        self.assertTrue(r620["enabled"])
        self.assertEqual([l["id"] for l in r620["lines"]], ["p620_ema6", "p620_ema20"])
        self.assertGreater(len(r620["markers"]), 0)

        # Force sharp drop on final bar below pOS after rising wave to test BB_SS
        r_bb = compute_bb_ss("SYNTH", wave_bars, tf="5m", min_tick=0.01)
        self.assertTrue(r_bb["enabled"])
        self.assertEqual([l["id"] for l in r_bb["lines"]], ["bb_ema12", "bb_ema50"])
        self.assertEqual(len(r_bb["grid"]), 7)
        self.assertIsNotNone(r_bb["latest"]["pos_px"])
        self.assertIsNotNone(r_bb["latest"]["pob_px"])

        # Synthetic extreme oversold across 3 intraday TFs -> Superstack OS
        down_bars = []
        for i in range(80):
            px = 200.0 - i * 1.5
            down_bars.append({"time": base_t + i * 300, "open": px + 0.5, "high": px + 0.8, "low": px - 0.5, "close": px, "volume": 500.0})
        r_ss = compute_bb_ss("SYNTH", down_bars, tf="5m", min_tick=0.01, series_lookup=lambda s, t: down_bars)
        self.assertTrue(r_ss["latest"]["superstack_os"])
        self.assertGreaterEqual(r_ss["latest"]["os_depth"], 3)

        # Real NVDA daily bars -> UC_MA_GAP & tickerInfo
        nv_daily = load_local_daily_bars("NVDA", tf="1D", limit=260)
        if nv_daily:
            r_uc = compute_uc_ma_gap("NVDA", nv_daily, tf="1D")
            self.assertTrue(r_uc["enabled"])
            self.assertIsNotNone(r_uc["latest"]["atr14"])
            self.assertIn("ema10", r_uc["latest"]["ma_details"])
            self.assertIsInstance(r_uc["gap_boxes"], list)

            r_info = compute_ticker_info("NVDA")
            self.assertTrue(r_info["enabled"])
            self.assertIsNotNone(r_info["metrics"]["adr_pct"])
            self.assertIsNotNone(r_info["metrics"]["ud_ratio_50d"])
            self.assertGreaterEqual(len(r_info["rows"]), 10)

    def test_pine_alert_conditions_trigger(self):
        with tempfile.TemporaryDirectory() as td:
            eng = AlertsEngine(path=Path(td) / "alerts.json")
            eng.rules = []
            for cid, cond, thr in [
                ("r_m", "pine_620_macd_bull", 0.0),
                ("r_bb", "pine_bb_fire", 0.0),
                ("r_ss", "pine_bb_superstack_os", 0.0),
                ("r_ucm", "pine_uc_ma", 0.0),
                ("r_ucg", "pine_uc_gap", 0.0),
                ("r_ud", "pine_ud_ratio_above", 1.2),
            ]:
                eng.add_rule({"id": cid, "name": cid, "scope": "NVDA", "condition": cond, "threshold": thr})

            evs = eng.evaluate_quote(
                {"symbol": "NVDA", "last": 140.0, "volume": 1000.0},
                pine_signals={
                    "620": {"macd_bull": True},
                    "bb": {"bb_fire": True, "superstack_os": True, "ss_label": "1H OS", "os_depth": 4},
                    "uc": {"uc_ma_fire": True, "uc_gap_fire": True, "uc_any_fire": True, "ma_triggered": ["ema10"]},
                    "info": {"ud_ratio_50d": 1.45, "dist_50sma_atr": 0.6},
                },
            )
            ids = {e["rule_id"] for e in evs}
            self.assertEqual(ids, {"r_m", "r_bb", "r_ss", "r_ucm", "r_ucg", "r_ud"})

    def test_hide_past_labels_and_alert_timeframes(self):
        import math
        from live_charts.pine_indicators import compute_enabled_pine_indicators

        base_t = 1790000000
        wave_bars = []
        for i in range(90):
            px = 100.0 + 8.0 * math.sin(i * 0.28) + i * 0.12
            wave_bars.append({
                "time": base_t + i * 300,
                "open": round(px - 0.3, 2),
                "high": round(px + 1.2, 2),
                "low": round(px - 1.4, 2),
                "close": round(px, 2),
                "volume": 1000.0 + i * 10.0,
            })

        res_all = compute_enabled_pine_indicators(
            "SYNTH", wave_bars, "5m", 0.01, False,
            {"morales_620": True, "bb_ss": True},
            hide_past_labels=False,
        )
        res_cur = compute_enabled_pine_indicators(
            "SYNTH", wave_bars, "5m", 0.01, False,
            {"morales_620": True, "bb_ss": True},
            hide_past_labels=True,
        )
        self.assertGreater(len(res_all["markers"]), 0)
        last_ts = wave_bars[-1]["time"]
        for m in res_cur["markers"]:
            self.assertEqual(int(m["time"]), last_ts)
        # Lines & grid still intact even when past labels are hidden
        self.assertEqual(len(res_cur["lines"]), len(res_all["lines"]))
        self.assertEqual(len(res_cur["bb_ss"]["grid"]), 7)

        # Alert rule timeframe normalization
        with tempfile.TemporaryDirectory() as td:
            eng = AlertsEngine(path=Path(td) / "alerts.json")
            eng.rules = []
            r_ma5 = eng.add_rule({"id": "r_ma5", "scope": "NVDA", "condition": "pullback_below_ma", "ma_type": "ema", "ma_len": 9, "tf": "5m"})
            r_620 = eng.add_rule({"id": "r_620", "scope": "NVDA", "condition": "pine_620_macd_bull", "tf": "15m"})
            r_rv = eng.add_rule({"id": "r_rv", "scope": "NVDA", "condition": "rvol_above", "tf": "5m"})
            r_ss = eng.add_rule({"id": "r_ss", "scope": "NVDA", "condition": "pine_bb_superstack_os", "tf": "1D"})
            r_vw = eng.add_rule({"id": "r_vw", "scope": "NVDA", "condition": "cross_above_vwap", "tf": "1D"})
            self.assertEqual(r_ma5.tf, "5m")
            self.assertEqual(r_620.tf, "15m")
            self.assertEqual(r_rv.tf, "1D")
            self.assertEqual(r_ss.tf, "MTF")
            self.assertEqual(r_vw.tf, "Session")

    def test_shielded_bar_fetch_dedupe_and_chart_refresh(self):
        async def _run():
            rt = serve_live_charts.LiveChartsRuntime()
            rt.active_symbol = "NNQ"
            rt.active_tf = "5m"
            rt.series_map.pop("NNQ:5m", None)
            rt._bars_fetched_at.pop("NNQ:5m:0", None)

            call_count = 0
            release = asyncio.Event()
            started = asyncio.Event()
            base_t = 1790000000
            fake_bars = [
                {
                    "time": base_t + i * 300,
                    "open": 28250.0 + i,
                    "high": 28252.0 + i,
                    "low": 28249.0 + i,
                    "close": 28251.0 + i,
                    "volume": 100.0 + i,
                }
                for i in range(12)
            ]

            async def _fake_fetch(sym, tf, use_rth, use_overnight):
                nonlocal call_count
                call_count += 1
                started.set()
                await release.wait()
                return list(fake_bars)

            rt.ib_data.fetch_bars = _fake_fetch

            t1 = rt.ensure_bar_fetch_task("NNQ", "5m", False, True)
            t2 = rt.ensure_bar_fetch_task("NNQ", "5m", False, True)
            self.assertIs(t1, t2, "concurrent calls must reuse the same in-flight task")

            await started.wait()
            with self.assertRaises(asyncio.TimeoutError):
                await asyncio.wait_for(asyncio.shield(t1), timeout=0.05)
            self.assertFalse(t1.done(), "shielded timeout must not cancel background fetch")

            release.set()
            await t1
            self.assertEqual(call_count, 1)
            self.assertIn("NNQ:5m", rt.series_map)
            self.assertEqual(len(rt.series_map["NNQ:5m"].bars), 12)
            self.assertIn("NNQ:5m:0", rt._bars_fetched_at)
            self.assertNotIn("NNQ:5m:0", rt._bar_fetch_tasks)

            msg = rt._immediate_queue.get_nowait()
            self.assertEqual(msg["type"], "chart_refresh")
            self.assertEqual(msg["chart"]["symbol"], "NNQ")
            self.assertEqual(msg["chart"]["tf"], "5m")
            self.assertEqual(len(msg["chart"]["bars"]), 12)

            # Switching away before fetch completes still caches bars, without stale push
            rt.active_symbol = "MNQ"
            rt.series_map.pop("NES:5m", None)
            rt._bars_fetched_at.pop("NES:5m:0", None)
            t3 = rt.ensure_bar_fetch_task("NES", "5m", False, True)
            await t3
            self.assertIn("NES:5m", rt.series_map)
            self.assertEqual(len(rt.series_map["NES:5m"].bars), 12)
            self.assertTrue(rt._immediate_queue.empty(), "inactive symbol must not emit chart_refresh")

        asyncio.run(_run())

    def test_default_tws_live_auto_connect_fallback_and_safety_lock(self):
        from unittest.mock import AsyncMock, patch
        import serve_live_charts

        rt = serve_live_charts.runtime
        fresh_cfg = serve_live_charts.LiveChartsRuntime().ibkr_cfg
        self.assertEqual(fresh_cfg.target, "tws_live")
        self.assertEqual(fresh_cfg.resolve_port(), 7496)
        orig_mode = rt.app_mode
        orig_target = rt.ibkr_cfg.target
        orig_port = rt.ibkr_cfg.port
        orig_armed = rt.risk_cfg.live_armed
        try:
            rt.risk_cfg.live_armed = True
            with patch.object(rt.ib_data, "connect", new=AsyncMock(return_value=(False, "refused"))), \
                 patch.object(rt.ib_exec, "connect", new=AsyncMock(return_value=(False, "refused"))):
                asyncio.run(serve_live_charts._auto_connect_tws_live())
            self.assertEqual(rt.app_mode, "replay")
            self.assertFalse(rt.risk_cfg.live_armed)

            rt.risk_cfg.live_armed = True
            with patch.object(rt.ib_data, "connect", new=AsyncMock(return_value=(True, "ok"))), \
                 patch.object(rt.ib_exec, "connect", new=AsyncMock(return_value=(True, "ok"))), \
                 patch.object(rt.ib_data, "subscribe_watchlist", new=AsyncMock(return_value=None)), \
                 patch.object(rt.ib_data, "fetch_bars", new=AsyncMock(return_value=[])):
                asyncio.run(serve_live_charts._auto_connect_tws_live())
            self.assertEqual(rt.app_mode, "ibkr")
            self.assertEqual(rt.ibkr_cfg.target, "tws_live")
            self.assertEqual(rt.ibkr_cfg.resolve_port(), 7496)
            self.assertFalse(rt.risk_cfg.live_armed)
        finally:
            rt.app_mode = orig_mode
            rt.ibkr_cfg.target = orig_target
            rt.ibkr_cfg.port = orig_port
            rt.risk_cfg.live_armed = orig_armed


if __name__ == "__main__":
    unittest.main()
