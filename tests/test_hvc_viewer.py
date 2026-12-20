#!/usr/bin/env python3
"""tests/test_hvc_viewer.py — Offline unit & API contract tests for serve_hvc.py (Port 8797)."""
from __future__ import annotations

import ast
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import serve_hvc


def _synthetic_report() -> dict:
    return {
        "mode": "live",
        "now_et": "2026-12-03 15:40:00 ET",
        "session_date": "2026-12-03",
        "elapsed_vol_frac_breakout": 0.81,
        "elapsed_vol_frac_gap": 0.89,
        "spy": {"live_close": 740.0, "live_chg_pct": 0.5, "bull_50": True},
        "hot_clusters": [
            {
                "group": "Cybersecurity",
                "strong_count": 12,
                "hvc_count": 10,
                "total_liquid": 16,
                "breadth_pct": 75.0,
                "top_tickers": "PANW(+16.8%), NET(+17.4%)",
            }
        ],
        "funnel": {
            "local_liquid": 1989,
            "yf_1d_received": 1987,
            "pass2a_candidates": 49,
            "pass2b_5m_received": 49,
            "qualified": 2,
            "developing": 1,
        },
        "elapsed_sec": 12.4,
        "hits": [
            {
                "tier": "A",
                "status": "QUALIFIED",
                "score": 84.5,
                "symbol": "PANW",
                "yf_symbol": "PANW",
                "exchange": "NASDAQ",
                "price": 472.65,
                "open": 445.00,
                "high": 475.00,
                "low": 444.45,
                "prev_close": 404.60,
                "chg_pct": 16.82,
                "gap_pct": 9.99,
                "body_pct": 6.21,
                "dcr": 0.923,
                "cum_vol": 18_500_000,
                "proj_vol": 20_786_516,
                "vol_frac": 0.89,
                "raw_rvol": 2.9,
                "proj_rvol": 3.3,
                "med_rvol": 3.8,
                "eff_rvol": 3.8,
                "hv_tag": "HVQ",
                "bar_rng_atr": 1.65,
                "ext50_atr": 1.34,
                "prior_10d_rng_pct": 9.8,
                "prior_5d_vol_ratio": 0.78,
                "med_dvol20_m": 1950.0,
                "rs_score": 95,
                "peer_group": "Cybersecurity",
                "peer_strong_count": 11,
                "peer_hvc_count": 9,
                "peer_breadth_pct": 75.0,
                "peer_examples": "NET +17.4%, FTNT +14.5%",
                "last_vs_vwap_pct": 1.89,
                "above_vwap_pct": 91.0,
                "pm_new_high": True,
                "late_vol_ratio": 1.05,
                "archetype": "Cluster Reclaim HVC",
                "entry_style": "EOD Starter (3:50-3:59 PM)",
                "stop_px": 444.45,
                "risk_pct": 5.97,
                "sector": "Software - Infrastructure",
                "theme": "Cybersecurity",
                "stage2": True,
                "flags": "PEER_CLUSTER",
            },
            {
                "tier": "B",
                "status": "QUALIFIED",
                "score": 66.0,
                "symbol": "VOR",
                "yf_symbol": "VOR",
                "exchange": "NASDAQ",
                "price": 22.33,
                "open": 21.00,
                "high": 22.40,
                "low": 20.51,
                "prev_close": 21.06,
                "chg_pct": 6.03,
                "gap_pct": -0.28,
                "body_pct": 6.33,
                "dcr": 0.96,
                "cum_vol": 5_000_000,
                "proj_vol": 6_172_839,
                "vol_frac": 0.81,
                "raw_rvol": 5.0,
                "proj_rvol": 6.2,
                "med_rvol": 6.5,
                "eff_rvol": 6.5,
                "hv_tag": "HV1",
                "bar_rng_atr": 1.46,
                "ext50_atr": 3.45,
                "prior_10d_rng_pct": 14.0,
                "prior_5d_vol_ratio": 0.82,
                "med_dvol20_m": 65.0,
                "rs_score": 92,
                "peer_group": "Biotech",
                "peer_strong_count": 2,
                "peer_hvc_count": 1,
                "peer_breadth_pct": 4.1,
                "peer_examples": "BIIB +15.8%",
                "last_vs_vwap_pct": 5.30,
                "above_vwap_pct": 95.0,
                "pm_new_high": True,
                "late_vol_ratio": 0.95,
                "archetype": "Stage2 Momentum HVC",
                "entry_style": "Day+1 Delayed BO (> HOD)",
                "stop_px": 20.51,
                "risk_pct": 8.15,
                "sector": "Biotechnology",
                "theme": "Biotech",
                "stage2": True,
                "flags": "EXTENDED",
            },
            {
                "tier": "WATCH",
                "status": "DEVELOPING",
                "score": 52.0,
                "symbol": "NSIT",
                "yf_symbol": "NSIT",
                "exchange": "NASDAQ",
                "price": 172.40,
                "open": 159.60,
                "high": 172.50,
                "low": 158.49,
                "prev_close": 159.78,
                "chg_pct": 7.90,
                "gap_pct": -0.11,
                "body_pct": 8.02,
                "dcr": 0.99,
                "cum_vol": 900_000,
                "proj_vol": 1_111_111,
                "vol_frac": 0.81,
                "raw_rvol": 1.4,
                "proj_rvol": 1.7,
                "med_rvol": 1.9,
                "eff_rvol": 1.9,
                "hv_tag": "--",
                "bar_rng_atr": 1.50,
                "ext50_atr": -1.01,
                "prior_10d_rng_pct": 23.5,
                "prior_5d_vol_ratio": 1.05,
                "med_dvol20_m": 45.0,
                "rs_score": 89,
                "peer_group": "--",
                "peer_strong_count": 0,
                "peer_hvc_count": 0,
                "peer_breadth_pct": 0.0,
                "peer_examples": "--",
                "last_vs_vwap_pct": 3.51,
                "above_vwap_pct": 88.0,
                "pm_new_high": False,
                "late_vol_ratio": 0.42,
                "archetype": "Base Turn / Reclaim",
                "entry_style": "Day+1 Delayed BO (> HOD)",
                "stop_px": 158.49,
                "risk_pct": 8.07,
                "sector": "Technology",
                "theme": "Hardware",
                "stage2": False,
                "flags": "PINNED_HOD,LOOSE_BASE,FRONT_LOADED",
            },
        ],
    }


class TestHVCViewer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        serve_hvc.app.config["TESTING"] = True
        cls.client = serve_hvc.app.test_client()

    def setUp(self):
        self._orig_report = serve_hvc._REPORT
        serve_hvc.set_report(_synthetic_report())

    def tearDown(self):
        serve_hvc.set_report(self._orig_report)

    def test_index_renders_studio_ui(self):
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        html = resp.get_data(as_text=True)
        self.assertIn("EOD HVC Long Studio", html)
        self.assertIn("Scan Live", html)
        self.assertIn("Export TradingView", html)
        self.assertIn("ArrowDown", html)
        self.assertIn("ArrowUp", html)
        self.assertIn("rightOffset", html)
        self.assertIn("getVisibleLogicalRange", html)
        self.assertIn("setVisibleLogicalRange", html)
        self.assertIn("priceScale('right').applyOptions({ autoScale: false })", html)
        self.assertIn("autoScale: true", html)
        self.assertIn("requestAnimationFrame", html)

    def test_api_snapshot_filtering_and_sorting(self):
        r_all = self.client.get("/api/snapshot").get_json()
        self.assertTrue(r_all["has_snapshot"])
        self.assertEqual(r_all["count"], 3)
        self.assertEqual([x["symbol"] for x in r_all["results"]], ["PANW", "VOR", "NSIT"])

        r_a = self.client.get("/api/snapshot?tier=A").get_json()
        self.assertEqual([x["symbol"] for x in r_a["results"]], ["PANW"])

        r_peer = self.client.get("/api/snapshot?peer_cluster_only=true").get_json()
        self.assertEqual([x["symbol"] for x in r_peer["results"]], ["PANW"])

        r_no_ext = self.client.get("/api/snapshot?exclude_extended=true").get_json()
        self.assertEqual([x["symbol"] for x in r_no_ext["results"]], ["PANW", "NSIT"])

        r_cyb = self.client.get("/api/snapshot?theme=Cybersecurity").get_json()
        self.assertEqual([x["symbol"] for x in r_cyb["results"]], ["PANW"])

        r_scr = self.client.get("/api/snapshot?min_score=65").get_json()
        self.assertEqual([x["symbol"] for x in r_scr["results"]], ["PANW", "VOR"])

        r_q = self.client.get("/api/snapshot?search=nsit").get_json()
        self.assertEqual([x["symbol"] for x in r_q["results"]], ["NSIT"])

        r_px = self.client.get("/api/snapshot?min_price=100").get_json()
        self.assertEqual([x["symbol"] for x in r_px["results"]], ["PANW", "NSIT"])

        r_chg = self.client.get("/api/snapshot?min_chg_pct=10").get_json()
        self.assertEqual([x["symbol"] for x in r_chg["results"]], ["PANW"])

        r_rv = self.client.get("/api/snapshot?min_proj_rvol=5.0").get_json()
        self.assertEqual([x["symbol"] for x in r_rv["results"]], ["VOR"])

        r_s2 = self.client.get("/api/snapshot?stage2_only=true").get_json()
        self.assertEqual([x["symbol"] for x in r_s2["results"]], ["PANW", "VOR"])

    def test_api_export_tradingview_formats(self):
        r_theme = self.client.get("/api/export/tradingview?format=grouped_theme")
        self.assertEqual(r_theme.status_code, 200)
        txt_th = r_theme.get_data(as_text=True)
        self.assertIn("### Cybersecurity (1)", txt_th)
        self.assertIn("NASDAQ:PANW", txt_th)
        self.assertIn("NASDAQ:VOR", txt_th)

        r_tier = self.client.get("/api/export/tradingview?format=grouped_tier")
        txt_tr = r_tier.get_data(as_text=True)
        self.assertIn("### Tier A (1)", txt_tr)
        self.assertIn("### Tier B (1)", txt_tr)
        self.assertIn("### Tier WATCH (1)", txt_tr)

        r_flat = self.client.get("/api/export/tradingview?format=flat&include_exchange=0&limit=2")
        self.assertEqual(r_flat.get_data(as_text=True).strip(), "PANW, VOR")

    def test_api_chart_1d_splices_live_bar_and_highlights_hvq(self):
        dates = pd.bdate_range("2026-06-01", periods=120)
        # Ensure all historical bars end before 2026-12-03 so live splice appends 2026-12-03
        dates = dates[dates < pd.Timestamp("2026-12-03")]
        px = np.linspace(300.0, 405.0, len(dates))
        synth_df = pd.DataFrame(
            {
                "open": px - 1.0,
                "high": px + 2.0,
                "low": px - 2.0,
                "close": px,
                "volume": np.full(len(dates), 5_000_000.0),
            },
            index=dates,
        )

        with patch("datastore.load_bars", return_value=synth_df):
            resp = self.client.get("/api/chart/PANW?tf=1d")
            self.assertEqual(resp.status_code, 200)
            data = resp.get_json()
            self.assertTrue(data["live_spliced"])
            self.assertEqual(data["candles"][-1]["time"], "2026-12-03")
            self.assertAlmostEqual(data["candles"][-1]["close"], 472.65, places=2)
            # Live spliced volume (18.5M) > prior 63-bar max (5.0M) -> highlighted in TradingView blue
            self.assertEqual(data["volumes"][-1]["color"], "rgba(59, 130, 246, 0.88)")
            self.assertTrue(len(data["ema10"]) > 0)
            self.assertTrue(len(data["ema20"]) > 0)
            self.assertTrue(len(data["sma50"]) > 0)
            self.assertEqual(data["levels"]["hvc_level"], 472.65)
            self.assertEqual(data["levels"]["stop_px"], 444.45)

    def test_api_scan_status_and_no_tiingo(self):
        resp = self.client.get("/api/scan/status")
        self.assertEqual(resp.status_code, 200)
        st = resp.get_json()
        for k in ("running", "phase", "pct", "message", "elapsed_sec"):
            self.assertIn(k, st)

        src = Path(serve_hvc.__file__).read_text()
        tree = ast.parse(src)
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name.lower())
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.lower())
        self.assertFalse(any("tiingo" in m for m in imported))
        self.assertNotIn("tiingo_live", sys.modules)

    def test_scan_start_defaults_daily_only_and_5m_on_demand_metrics(self):
        html = self.client.get("/").get_data(as_text=True)
        self.assertIn("Fetch 5m Tape in Scan", html)
        self.assertIn("Gap-Down Reversals", html)
        self.assertIn("sp-rvol", html)
        self.assertIn("sp-price", html)
        self.assertIn("chk-stage2", html)

        # Verify _build_5m_chart_payload populates intraday_metrics on demand
        import datetime as dt
        idx = pd.date_range("2026-12-03 09:30", periods=30, freq="5min")
        prices = np.linspace(445.0, 472.65, 30)
        df_5m = pd.DataFrame(
            {
                "Open": prices - 0.2,
                "High": prices + 0.4,
                "Low": prices - 0.4,
                "Close": prices,
                "Volume": np.full(30, 250_000.0),
            },
            index=idx,
        )
        serve_hvc._INTRADAY_5M_CACHE.clear()
        with patch("yfinance.download", return_value=df_5m):
            resp = self.client.get("/api/chart/PANW?tf=5m")
            self.assertEqual(resp.status_code, 200)
            data = resp.get_json()
            self.assertEqual(len(data["candles"]), 30)
            self.assertEqual(len(data["vwap"]), 30)
            im = data.get("intraday_metrics")
            self.assertIsNotNone(im)
            for k in ("vwap", "last_vs_vwap_pct", "above_vwap_pct", "pm_new_high"):
                self.assertIn(k, im)

    def test_max_ext50_filter_and_live_extended_exclusion(self):
        html = self.client.get("/").get_data(as_text=True)
        self.assertIn("f-max-ext50", html)
        self.assertIn("setSort('ext50_atr')", html)

        rep = _synthetic_report()
        rep["hits"].append(
            {
                **rep["hits"][0],
                "symbol": "BIIB",
                "tier": "B",
                "score": 64.5,
                "ext50_atr": 8.05,
                "prev_ext50_atr": 2.18,
                "flags": "LIVE_EXTENDED,WIDE_CLIMAX",
            }
        )
        serve_hvc.set_report(rep)

        r_max = self.client.get("/api/snapshot?max_ext50_atr=2.5").get_json()
        syms_max = [x["symbol"] for x in r_max["results"]]
        self.assertEqual(syms_max, ["PANW", "NSIT"])
        self.assertNotIn("BIIB", syms_max)
        self.assertNotIn("VOR", syms_max)

        r_no_ext = self.client.get("/api/snapshot?exclude_extended=true").get_json()
        syms_no_ext = [x["symbol"] for x in r_no_ext["results"]]
        self.assertEqual(syms_no_ext, ["PANW", "NSIT"])
        self.assertNotIn("BIIB", syms_no_ext)

    def test_min_proj_rvol_filters_strictly_on_mean_proj_rvol(self):
        rep = _synthetic_report()
        rep["hits"].append(
            {
                **rep["hits"][0],
                "symbol": "EZPW",
                "tier": "WATCH",
                "status": "DEVELOPING",
                "score": 28.3,
                "proj_rvol": 1.35,
                "med_rvol": 1.64,
                "eff_rvol": 1.64,
                "vol_frac": 0.351,
                "vol_curve_src": "stock_50d",
            }
        )
        serve_hvc.set_report(rep)

        r_filt = self.client.get("/api/snapshot?min_proj_rvol=1.5").get_json()
        syms = [x["symbol"] for x in r_filt["results"]]
        self.assertNotIn("EZPW", syms)
        self.assertIn("PANW", syms)

    def test_healthz_read_only_basic_auth_upload_and_1d_fallback(self):
        import base64
        import os
        import tempfile

        # 1) Health check works cleanly
        r_hz = self.client.get("/healthz")
        self.assertEqual(r_hz.status_code, 200)
        hz = r_hz.get_json()
        self.assertTrue(hz["ok"])
        self.assertTrue(hz["has_snapshot"])

        # 2) Read-only mode blocks POST /api/scan/start and hides scan UI controls
        with patch.dict(os.environ, {"HVC_READ_ONLY": "1"}):
            r_ro_scan = self.client.post("/api/scan/start", json={"mode": "live"})
            self.assertEqual(r_ro_scan.status_code, 403)
            html_ro = self.client.get("/").get_data(as_text=True)
            self.assertIn("VIEWER", html_ro)
            self.assertNotIn('id="btn-scan-live"', html_ro)
            self.assertNotIn('id="scan-params-bar"', html_ro)
            self.assertIn("replayInp && !replayInp.value", html_ro)
            self.assertNotIn("!document.getElementById('inp-replay-date').value", html_ro)

        # 3) Optional Basic Auth protects UI/API while leaving /healthz open
        with patch.dict(os.environ, {"HVC_ACCESS_PASSWORD": "secret123"}):
            self.assertEqual(self.client.get("/").status_code, 401)
            self.assertEqual(self.client.get("/healthz").status_code, 200)
            tok = base64.b64encode(b":secret123").decode("ascii")
            self.assertEqual(
                self.client.get("/", headers={"Authorization": f"Basic {tok}"}).status_code,
                200,
            )

        # 4) Snapshot upload validation & persistence to HVC_SNAPSHOT_PATH
        with tempfile.TemporaryDirectory() as tmp:
            snap_file = Path(tmp) / "uploaded_snap.json"
            with patch.dict(os.environ, {"HVC_SNAPSHOT_PATH": str(snap_file)}):
                os.environ.pop("HVC_UPLOAD_TOKEN", None)
                self.assertEqual(
                    self.client.post("/api/snapshot/upload", json={"session_date": "2026-12-05", "hits": []}).status_code,
                    503,
                )
            with patch.dict(os.environ, {"HVC_UPLOAD_TOKEN": "tok-xyz", "HVC_SNAPSHOT_PATH": str(snap_file)}):
                self.assertEqual(
                    self.client.post(
                        "/api/snapshot/upload",
                        headers={"Authorization": "Bearer wrong"},
                        json={"session_date": "2026-12-05", "hits": []},
                    ).status_code,
                    401,
                )
                self.assertEqual(
                    self.client.post(
                        "/api/snapshot/upload",
                        headers={"Authorization": "Bearer tok-xyz"},
                        json={"bad": True},
                    ).status_code,
                    400,
                )
                uploaded_payload = _synthetic_report()
                uploaded_payload["session_date"] = "2026-12-05"
                r_up = self.client.post(
                    "/api/snapshot/upload",
                    headers={"Authorization": "Bearer tok-xyz"},
                    json=uploaded_payload,
                )
                self.assertEqual(r_up.status_code, 200)
                self.assertTrue(r_up.get_json()["ok"])
                self.assertTrue(snap_file.exists())
                self.assertEqual(self.client.get("/api/snapshot").get_json()["session_date"], "2026-12-05")

        # 5) On-demand 1D yfinance fallback when datastore.load_bars returns None
        dates_1d = pd.bdate_range("2025-12-01", periods=60)
        close_1d = np.linspace(420.0, 445.0, len(dates_1d))
        df_1d = pd.DataFrame(
            {
                "Open": close_1d - 1.0,
                "High": close_1d + 2.0,
                "Low": close_1d - 2.0,
                "Close": close_1d,
                "Volume": np.full(len(dates_1d), 2_000_000.0),
            },
            index=dates_1d,
        )
        serve_hvc._DAILY_1D_CACHE.clear()
        with patch("datastore.load_bars", return_value=None), patch("yfinance.download", return_value=df_1d):
            r_1d = self.client.get("/api/chart/PANW?tf=1d")
            self.assertEqual(r_1d.status_code, 200)
            j_1d = r_1d.get_json()
            self.assertTrue(j_1d["live_spliced"])
            self.assertGreaterEqual(len(j_1d["candles"]), 60)


if __name__ == "__main__":
    unittest.main()
