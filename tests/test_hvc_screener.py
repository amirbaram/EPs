#!/usr/bin/env python3
"""tests/test_hvc_screener.py — Offline regression tests for hvc_screener.py."""
from __future__ import annotations

import datetime as dt
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import hvc_screener as hs


def _make_baseline(
    symbol: str = "TEST",
    last_close: float = 100.0,
    atr14: float = 3.0,
    vol_avg50: float = 1_000_000.0,
    vol_med50: float | None = None,
    vol_max20: float = 1_800_000.0,
    vol_max63: float = 2_200_000.0,
    vol_max252: float = 3_000_000.0,
    vol_max_all: float = 4_000_000.0,
    max_down_vol10: float = 1_200_000.0,
    med_dvol20_m: float = 120.0,
    sma50: float = 97.0,
    sma200: float = 85.0,
    sma200_rising: bool = True,
    ema10: float | None = None,
    hi5: float | None = None,
    hi20: float = 101.0,
    hi60: float = 102.0,
    hi252: float = 104.0,
    prior_10d_rng_pct: float = 7.5,
    prior_5d_vol_ratio: float = 0.75,
    prev_ext_sma50_atr: float = 1.0,
    rs_score: float | None = 92.0,
    themes_list: list[str] | None = None,
) -> dict:
    return {
        "symbol": symbol,
        "yf_symbol": symbol,
        "exchange": "NASDAQ",
        "sector": "Technology",
        "theme": "Semiconductors",
        "themes_list": themes_list if themes_list is not None else ["Semiconductors"],
        "rs_score": rs_score,
        "contraction_tier": "Coiling",
        "contraction_score": 78.0,
        "last_local_date": "2026-12-02",
        "last_local_close": last_close,
        "vol_avg50": vol_avg50,
        "vol_med50": vol_med50 if vol_med50 is not None else vol_avg50,
        "vol_max20": vol_max20,
        "vol_max63": vol_max63,
        "vol_max252": vol_max252,
        "vol_max_all": vol_max_all,
        "max_down_vol10": max_down_vol10,
        "med_dvol20_m": med_dvol20_m,
        "atr14": atr14,
        "adr20_pct": 4.5,
        "sma50": sma50,
        "sma200": sma200,
        "sma200_rising": sma200_rising,
        "ema10": ema10 if ema10 is not None else last_close * 0.99,
        "ema20": last_close * 0.98,
        "hi5": hi5 if hi5 is not None else last_close * 1.01,
        "hi20": hi20,
        "hi60": hi60,
        "hi252": hi252,
        "ath": hi252,
        "prior_10d_rng_pct": prior_10d_rng_pct,
        "prior_5d_ret_pct": 1.2,
        "prior_5d_vol_ratio": prior_5d_vol_ratio,
        "prev_ext_sma50_atr": prev_ext_sma50_atr,
        "prev_stage2": True,
    }


def _make_5m_session(
    session_date: dt.date,
    volumes: list[float],
    prices: list[float],
) -> pd.DataFrame:
    """Create a 5m DataFrame starting at 09:30 ET with given prices & volumes."""
    start = dt.datetime.combine(session_date, dt.time(9, 30))
    idx = pd.date_range(start, periods=len(volumes), freq="5min")
    p = np.asarray(prices, dtype=float)
    v = np.asarray(volumes, dtype=float)
    return pd.DataFrame(
        {
            "Open": p - 0.1,
            "High": p + 0.2,
            "Low": p - 0.2,
            "Close": p,
            "Volume": v,
        },
        index=idx,
    )


class TestHVCScreener(unittest.TestCase):
    def test_no_tiingo_dependency(self):
        import ast

        src = Path(hs.__file__).read_text()
        tree = ast.parse(src)
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name.lower())
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.lower())
        self.assertFalse(any("tiingo" in m for m in imported))
        self.assertNotIn("api.tiingo.com", src.lower())
        self.assertNotIn("tiingo_live", sys.modules)

    def test_volume_projection_curves(self):
        midday = dt.datetime(2026, 12, 3, 12, 30)
        late = dt.datetime(2026, 12, 3, 15, 30)
        after_close = dt.datetime(2026, 12, 3, 16, 15)
        weekend = dt.datetime(2026, 12, 5, 12, 30)

        bo_mid = hs.session_volume_fraction(midday, gap_pct=1.0)
        gap_mid = hs.session_volume_fraction(midday, gap_pct=5.5)
        bo_late = hs.session_volume_fraction(late, gap_pct=1.0)
        gap_late = hs.session_volume_fraction(late, gap_pct=5.5)

        self.assertGreater(gap_mid, bo_mid)
        self.assertGreater(gap_late, bo_late)
        self.assertAlmostEqual(bo_late, 0.800, places=3)
        self.assertAlmostEqual(gap_late, 0.86, places=3)
        self.assertEqual(hs.session_volume_fraction(after_close, gap_pct=0.0), 1.0)
        self.assertEqual(hs.session_volume_fraction(weekend, gap_pct=0.0), 1.0)

        t1130 = dt.datetime(2026, 12, 4, 11, 30)
        front_curve = [(0.0, 0.0), (120.0, 0.45), (180.0, 0.60), (390.0, 1.0)]
        self.assertAlmostEqual(hs.session_volume_fraction(t1130, gap_pct=0.0, stock_curve=front_curve), 0.45, places=3)
        # On gap >= 4%, stock_curve <= gap_curve takes max(stock_frac, gap_frac)
        slow_curve = [(0.0, 0.0), (120.0, 0.25), (390.0, 1.0)]
        self.assertAlmostEqual(hs.session_volume_fraction(t1130, gap_pct=5.0, stock_curve=slow_curve), 0.45, places=3)

    def test_red_body_disqualified(self):
        b = _make_baseline()
        # Gapped up +8% to 108, faded to 106 (still +6% on day and DCR=0.80), 4x vol -> must reject
        live = {"open": 108.0, "high": 109.0, "low": 97.0, "close": 106.0, "volume": 4_000_000.0, "prev_close": 100.0}
        now_et = dt.datetime(2026, 12, 3, 15, 45)
        res = hs.evaluate_hvc_candidate(b, live, intraday=None, now_et=now_et)
        self.assertIsNone(res)

    def test_fresh_stage2_beats_extended_and_loose(self):
        now_et = dt.datetime(2026, 12, 3, 15, 45)
        intraday_good = {
            "rth_open": 100.8,
            "rth_high": 106.2,
            "rth_low": 100.4,
            "rth_last": 105.5,
            "rth_cum_vol": 3_400_000.0,
            "last_bar_ts": "2026-12-03T15:40:00",
            "vwap": 103.5,
            "last_vs_vwap_pct": 1.93,
            "above_vwap_pct": 0.92,
            "pm_new_high": True,
            "recent_60m_vol_share": 0.25,
            "recent_60m_drift_pct": 1.1,
            "late_vol_ratio": 1.1,
        }
        live_bar = {"open": 100.8, "high": 106.2, "low": 100.4, "close": 105.5, "volume": 3_400_000.0, "prev_close": 100.0}

        fresh_b = _make_baseline(symbol="FRESH", prev_ext_sma50_atr=0.8, prior_10d_rng_pct=7.0, prior_5d_vol_ratio=0.72)
        ext_b = _make_baseline(symbol="EXT", prev_ext_sma50_atr=3.6, prior_10d_rng_pct=9.0, prior_5d_vol_ratio=0.80)
        loose_b = _make_baseline(symbol="LOOSE", prev_ext_sma50_atr=1.0, prior_10d_rng_pct=30.0, prior_5d_vol_ratio=1.20)

        r_fresh = hs.evaluate_hvc_candidate(fresh_b, live_bar, intraday_good, now_et)
        r_ext = hs.evaluate_hvc_candidate(ext_b, live_bar, intraday_good, now_et)
        r_loose = hs.evaluate_hvc_candidate(loose_b, live_bar, intraday_good, now_et)

        self.assertIsNotNone(r_fresh)
        self.assertEqual(r_fresh["tier"], "A")
        self.assertEqual(r_fresh["status"], "QUALIFIED")
        self.assertIn("EXTENDED", r_ext["flags"])
        self.assertIn("LOOSE_BASE", r_loose["flags"])
        self.assertGreater(r_fresh["score"], r_ext["score"])
        self.assertGreater(r_fresh["score"], r_loose["score"])

    def test_narrow_bar_stop_floor(self):
        # ATR14 = 4.0 -> 1.25 * ATR = 5.0. Day low is only 1.0 below last -> stop must floor at last - 5.0.
        b = _make_baseline(atr14=4.0, last_close=100.0)
        live = {"open": 102.0, "high": 103.6, "low": 101.8, "close": 103.3, "volume": 3_500_000.0, "prev_close": 100.0}
        now_et = dt.datetime(2026, 12, 3, 15, 45)
        res = hs.evaluate_hvc_candidate(b, live, intraday=None, now_et=now_et)
        self.assertIsNotNone(res)
        self.assertAlmostEqual(res["stop_px"], 103.3 - 5.0, places=2)

    def test_intraday_5m_tape_metrics(self):
        d = dt.date(2026, 12, 3)
        # 78 bars = full 6.5h session (09:30 to 15:55)
        # Case 1: Strong afternoon push + back-loaded volume
        prices_up = np.linspace(100.0, 108.0, 78)
        vols_back = [20_000.0] * 66 + [80_000.0] * 12
        df_back = _make_5m_session(d, vols_back, prices_up)
        m_back = hs.compute_intraday_tape_metrics(df_back, d)
        self.assertIsNotNone(m_back)
        self.assertTrue(m_back["pm_new_high"])
        self.assertGreater(m_back["above_vwap_pct"], 0.85)
        self.assertGreater(m_back["late_vol_ratio"], 0.8)

        # Case 2: Huge morning spike + dead last hour (<12% volume in last hour)
        prices_am_peak = np.concatenate([np.linspace(100.0, 110.0, 20), np.linspace(109.0, 107.0, 58)])
        vols_front = [200_000.0] * 18 + [5_000.0] * 60
        df_front = _make_5m_session(d, vols_front, prices_am_peak)
        m_front = hs.compute_intraday_tape_metrics(df_front, d)
        self.assertIsNotNone(m_front)
        self.assertFalse(m_front["pm_new_high"])
        self.assertLess(m_front["late_vol_ratio"], 0.50)

    def test_quad_witching_flag(self):
        # Dec 18, 2026 is the 3rd Friday of December
        qw_date = dt.date(2026, 12, 18)
        norm_date = dt.date(2026, 12, 11)
        self.assertTrue(hs.is_quad_witching(qw_date))
        self.assertFalse(hs.is_quad_witching(norm_date))

        b = _make_baseline()
        live = {"open": 101.0, "high": 106.0, "low": 100.5, "close": 105.5, "volume": 3_500_000.0, "prev_close": 100.0}
        res_qw = hs.evaluate_hvc_candidate(b, live, None, dt.datetime.combine(qw_date, dt.time(15, 45)))
        res_nm = hs.evaluate_hvc_candidate(b, live, None, dt.datetime.combine(norm_date, dt.time(15, 45)))
        self.assertIn("QUAD_WITCHING", res_qw["flags"])
        self.assertNotIn("QUAD_WITCHING", res_nm["flags"])

    def test_offline_date_scan_smoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            bars_dir = tmp_dir / "bars"
            bars_dir.mkdir()
            dates = pd.bdate_range("2025-11-03", periods=260)
            target_dt = dates[-1].date()

            # SPY baseline
            spy_px = np.linspace(500.0, 600.0, len(dates))
            spy_df = pd.DataFrame(
                {"open": spy_px, "high": spy_px + 2, "low": spy_px - 2, "close": spy_px, "volume": np.full(len(dates), 50e6)},
                index=dates,
            )
            spy_df.to_parquet(bars_dir / "SPY.parquet")

            # Qualifying HVC stock on final bar
            px = np.linspace(60.0, 100.0, len(dates))
            o = px - 0.3
            h = px + 0.8
            l = px - 0.8
            v = np.full(len(dates), 1_000_000.0)
            # Final bar: breaks out strongly on 4x volume and closes near high
            o[-1] = 100.5
            h[-1] = 107.0
            l[-1] = 100.0
            px[-1] = 106.2
            v[-1] = 4_200_000.0
            sym_df = pd.DataFrame({"open": o, "high": h, "low": l, "close": px, "volume": v}, index=dates)
            sym_df.to_parquet(bars_dir / "ACME.parquet")

            rep = hs.run_offline_scan(
                target_date=target_dt,
                bars_dir=bars_dir,
                universe_csv=tmp_dir / "missing_universe.csv",
                rs_path=tmp_dir / "missing_rs.parquet",
            )
            self.assertEqual(rep["mode"], "offline")
            self.assertEqual(rep["funnel"]["qualified"], 1)
            self.assertEqual(rep["hits"][0]["symbol"], "ACME")
            self.assertIn(rep["hits"][0]["tier"], ("A", "B", "C"))

    def test_panw_tenb_peer_cluster_reclaim(self):
        now_et = dt.datetime(2026, 11, 18, 16, 0)
        # PANW-style HVQ EMA10 reclaim above rising 200 SMA (below 50 SMA)
        panw_b = _make_baseline(
            symbol="PANW", last_close=309.29, atr14=19.76,
            vol_avg50=5_995_936.0, vol_med50=5_300_000.0,
            vol_max20=9_000_000.0, vol_max63=13_800_800.0, vol_max252=43_667_300.0,
            max_down_vol10=7_453_900.0, med_dvol20_m=1958.7,
            sma50=366.6, sma200=278.6, sma200_rising=True, ema10=327.1,
            hi5=332.0, hi20=406.9, hi60=432.3, hi252=432.3,
            prior_10d_rng_pct=19.6, prior_5d_vol_ratio=0.97, prev_ext_sma50_atr=-2.9,
            rs_score=None, themes_list=["Cybersecurity"],
        )
        panw_bar = {"open": 313.75, "high": 342.36, "low": 311.63, "close": 339.92, "volume": 17_234_500.0, "prev_close": 309.29}

        # TENB-style Pocket Pivot SMA50 reclaim with outlier-inflated vol_avg50 (4.16M avg vs 3.1M median)
        tenb_b = _make_baseline(
            symbol="TENB", last_close=38.60, atr14=3.28,
            vol_avg50=4_164_984.0, vol_med50=3_100_000.0,
            vol_max20=4_200_000.0, vol_max63=24_005_100.0, vol_max252=24_005_100.0,
            max_down_vol10=3_590_300.0, med_dvol20_m=141.9,
            sma50=39.98, sma200=30.01, sma200_rising=True, ema10=42.04,
            hi5=41.70, hi20=53.22, hi60=53.22, hi252=53.22,
            prior_10d_rng_pct=28.0, prior_5d_vol_ratio=0.71, prev_ext_sma50_atr=-0.42,
            rs_score=None, themes_list=["Cybersecurity"],
        )
        # Note: ADR20 ~ 6.8% for TENB -> 28 / 6.8 = 4.1 <= 4.5 (not flagged LOOSE_BASE)
        tenb_b["adr20_pct"] = 6.79
        tenb_bar = {"open": 39.05, "high": 45.14, "low": 39.00, "close": 44.68, "volume": 4_921_700.0, "prev_close": 38.60}

        # Build peer cluster with 3 additional strong Cybersecurity peers
        baselines = {"PANW": panw_b, "TENB": tenb_b}
        live_bars = {"PANW": panw_bar, "TENB": tenb_bar}
        for i, psym in enumerate(["OKTA", "QLYS", "CRWD"]):
            baselines[psym] = _make_baseline(symbol=psym, last_close=100.0, vol_avg50=1_000_000.0, vol_med50=1_000_000.0, themes_list=["Cybersecurity"])
            live_bars[psym] = {"open": 100.5, "high": 110.0, "low": 100.0, "close": 109.0 + i, "volume": 1_500_000.0, "prev_close": 100.0}

        peer_map, hot_clusters = hs.compute_peer_clusters(baselines, live_bars, now_et)
        self.assertTrue(any(c["group"] == "Cybersecurity" and c["strong_count"] >= 5 for c in hot_clusters))

        r_panw_cluster = hs.evaluate_hvc_candidate(panw_b, panw_bar, None, now_et, peer_ctx=peer_map["PANW"])
        r_panw_solo = hs.evaluate_hvc_candidate(panw_b, panw_bar, None, now_et, peer_ctx=None)
        r_tenb = hs.evaluate_hvc_candidate(tenb_b, tenb_bar, None, now_et, peer_ctx=peer_map["TENB"])

        self.assertIsNotNone(r_panw_cluster)
        self.assertIsNotNone(r_tenb)
        self.assertEqual(r_panw_cluster["status"], "QUALIFIED")
        self.assertEqual(r_tenb["status"], "QUALIFIED")
        self.assertIn(r_panw_cluster["tier"], ("A", "B"))
        self.assertIn(r_tenb["tier"], ("A", "B"))
        self.assertEqual(r_panw_cluster["entry_style"], "EOD Starter (3:50-3:59 PM)")
        self.assertEqual(r_tenb["entry_style"], "EOD Starter (3:50-3:59 PM)")
        self.assertIn("PEER_CLUSTER", r_panw_cluster["flags"])
        self.assertIn("PEER_CLUSTER", r_tenb["flags"])
        self.assertGreater(r_panw_cluster["score"], r_panw_solo["score"])

    def test_labels_thread_safety_in_build_baselines(self):
        import labels
        labels._SECTOR = None
        labels._SYMS_BY_SECTOR = None
        labels._THEMES_BY_SYM = None
        labels._SYMS_BY_THEME = None
        labels._RAW_INDUSTRIES = None
        labels._ETF_SET = None
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_dir = Path(tmp)
                bars_dir = tmp_dir / "bars"
                bars_dir.mkdir()
                dates = pd.bdate_range("2025-11-03", periods=80)
                px = np.linspace(50.0, 80.0, len(dates))
                for sym in ["NVDA", "PANW", "CRWD", "SPY"]:
                    df = pd.DataFrame(
                        {"open": px, "high": px + 1, "low": px - 1, "close": px, "volume": np.full(len(dates), 2_000_000.0)},
                        index=dates,
                    )
                    df.to_parquet(bars_dir / f"{sym}.parquet")
                baselines, _ = hs.build_local_baselines(
                    cutoff_date=dates[-1].date() + dt.timedelta(days=1),
                    bars_dir=bars_dir,
                    universe_csv=tmp_dir / "missing_universe.csv",
                    rs_path=tmp_dir / "missing_rs.parquet",
                    max_workers=4,
                )
                self.assertIn("NVDA", baselines)
                self.assertIn("PANW", baselines)
                self.assertIsNotNone(labels._THEMES_BY_SYM)
        finally:
            labels.reload()

    def test_live_scan_skips_5m_by_default(self):
        from unittest.mock import patch

        sess_d = dt.date(2026, 12, 3)
        prev_d = dt.date(2026, 12, 2)
        spy_1d = pd.DataFrame(
            {"open": [735.0, 738.0], "high": [739.0, 741.0], "low": [734.0, 737.0], "close": [738.0, 740.0], "volume": [40e6, 30e6]},
            index=pd.to_datetime([prev_d, sess_d]),
        )
        acme_1d = pd.DataFrame(
            {"open": [100.0, 101.0], "high": [101.0, 108.0], "low": [99.0, 100.5], "close": [100.0, 107.2], "volume": [1_000_000.0, 3_500_000.0]},
            index=pd.to_datetime([prev_d, sess_d]),
        )
        acme_5m = _make_5m_session(sess_d, [80_000.0] * 30, list(np.linspace(101.0, 107.2, 30)))

        calls = []

        def fake_dl(yf_syms, period, interval, batch_size, prepost=False, progress_cb=None):
            calls.append((tuple(yf_syms), period, interval))
            if interval == "5m":
                return {"ACME": acme_5m}
            if yf_syms == ["SPY"]:
                return {"SPY": spy_1d}
            return {"ACME": acme_1d}

        fake_baselines = {"ACME": _make_baseline(symbol="ACME", last_close=100.0)}
        fake_spy_ctx = {"latest_local_date": prev_d, "prev_close": 738.0, "sma50": 720.0, "bull_50": True}

        with patch.object(hs, "_download_yf_batches", side_effect=fake_dl), \
             patch.object(hs, "build_local_baselines", return_value=(fake_baselines, fake_spy_ctx)):
            rep_daily = hs.run_live_scan(fetch_5m=False)
            self.assertFalse(rep_daily["fetch_5m"])
            self.assertEqual(rep_daily["funnel"]["pass2b_5m_received"], 0)
            self.assertEqual(len(rep_daily["hits"]), 1)
            self.assertFalse(any(iv == "5m" for _, _, iv in calls))

            calls.clear()
            rep_5m = hs.run_live_scan(fetch_5m=True)
            self.assertTrue(rep_5m["fetch_5m"])
            self.assertEqual(rep_5m["funnel"]["pass2b_5m_received"], 1)
            self.assertTrue(any(iv == "5m" for _, _, iv in calls))

    def test_gap_down_reversal_and_custom_rvol(self):
        # SN-like gap-down reversal: gap=-1.87%, chg=+0.26%, body=+2.17%, dcr=0.82, proj_rvol=1.4x
        now_et = dt.datetime(2026, 12, 3, 13, 30)  # frac=0.54 for breakout curve
        b = _make_baseline(
            symbol="SNLIKE",
            last_close=256.05,
            atr14=9.5,
            vol_avg50=1_770_000.0,
            vol_med50=1_320_000.0,
            vol_max20=19_000_000.0,
            vol_max63=19_000_000.0,
            max_down_vol10=1_900_000.0,
        )
        # At 13:30 (frac=0.54), vol=1.35M -> proj_vol=2.5M -> proj_rvol=1.41x
        bar = {"open": 251.27, "high": 258.06, "low": 250.82, "close": 256.72, "volume": 1_350_000.0, "prev_close": 256.05}

        # Strict min_chg_pct=2.0 + min_rvol=2.5 without gap_down_reversal rejects it
        self.assertIsNone(hs.evaluate_hvc_candidate(b, bar, None, now_et, min_rvol=2.5, min_chg_pct=2.0, allow_gap_down_reversal=False))

        # Loosened RVOL + Gap-Down Reversals enabled (or min_chg_pct=0.0) detects it with GAP_DOWN_REVERSAL flag
        hit = hs.evaluate_hvc_candidate(b, bar, None, now_et, min_rvol=1.3, min_chg_pct=2.0, allow_gap_down_reversal=True)
        self.assertIsNotNone(hit)
        self.assertIn("GAP_DOWN_REVERSAL", hit["flags"])
        self.assertTrue(hs._passes_pass2a_filter(b, bar, now_et, None, min_chg_pct=2.0, min_rvol=1.3, allow_gap_down_reversal=True))

        # Pure HVC defaults (min_chg_pct=0.0, min_rvol=1.5) also detect green gap-down reversals automatically
        hit_pure = hs.evaluate_hvc_candidate(b, bar, None, now_et, min_rvol=1.3, min_chg_pct=0.0)
        self.assertIsNotNone(hit_pure)

    def test_quantum_sub10_leaders_and_cluster_detected(self):
        from unittest.mock import patch

        sess_d = dt.date(2026, 12, 3)
        prev_d = dt.date(2026, 12, 2)
        spy_1d = pd.DataFrame(
            {"open": [735.0, 738.0], "high": [739.0, 741.0], "low": [734.0, 737.0], "close": [738.0, 740.0], "volume": [40e6, 30e6]},
            index=pd.to_datetime([prev_d, sess_d]),
        )
        # Sub-$10 liquid quantum stocks (RGTI $9.92, QBTS $8.80) + IONQ ($27.89)
        dates = pd.bdate_range("2025-11-03", periods=250)
        dates = dates[dates.date < sess_d]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            bars_dir = tmp_dir / "bars"
            bars_dir.mkdir()
            spy_px = np.linspace(600.0, 738.0, len(dates))
            pd.DataFrame({"open": spy_px, "high": spy_px + 2, "low": spy_px - 2, "close": spy_px, "volume": np.full(len(dates), 40e6)}, index=dates).to_parquet(bars_dir / "SPY.parquet")

            specs = [
                ("RGTI", 9.92, 18e6, 10.89, 12.14, 10.73, 11.95, 10.36, 42_351_049.0),
                ("QBTS", 8.80, 17e6, 9.93, 10.91, 9.80, 10.64, 9.38, 40_767_906.0),
                ("IONQ", 27.89, 22e6, 30.90, 34.67, 30.41, 34.53, 28.79, 56_639_616.0),
            ]
            live_1d_map = {"SPY": spy_1d}
            for sym, loc_c, base_v, o1, h1, l1, c1, pc1, v1 in specs:
                px = np.linspace(loc_c * 1.1, loc_c, len(dates))
                px[-1] = loc_c
                # High-ADR ~8% swings so prior_10d_rng is ~25% (must NOT be flagged LOOSE_BASE)
                hi_s = px * 1.04
                lo_s = px * 0.96
                hi_s[-10:] = loc_c * 1.12
                lo_s[-10:] = loc_c * 0.88
                pd.DataFrame({"open": px, "high": hi_s, "low": lo_s, "close": px, "volume": np.full(len(dates), base_v)}, index=dates).to_parquet(bars_dir / f"{sym}.parquet")
                live_1d_map[sym] = pd.DataFrame(
                    {"open": [pc1 - 0.1, o1], "high": [pc1 + 0.2, h1], "low": [pc1 - 0.2, l1], "close": [pc1, c1], "volume": [base_v, v1]},
                    index=pd.to_datetime([prev_d, sess_d]),
                )

            def fake_dl(yf_syms, period, interval, batch_size, prepost=False, progress_cb=None):
                return {s: live_1d_map[s] for s in yf_syms if s in live_1d_map}

            with patch.object(hs, "_download_yf_batches", side_effect=fake_dl):
                rep = hs.run_live_scan(
                    bars_dir=bars_dir,
                    universe_csv=tmp_dir / "missing_universe.csv",
                    rs_path=tmp_dir / "missing_rs.parquet",
                )
            syms_out = {h["symbol"]: h for h in rep["hits"]}
            self.assertIn("RGTI", syms_out)
            self.assertIn("QBTS", syms_out)
            self.assertIn("IONQ", syms_out)
            self.assertTrue(any(c["group"] == "Quantum Computing" and c["strong_count"] >= 3 for c in rep["hot_clusters"]))
            for sym in ("RGTI", "QBTS", "IONQ"):
                self.assertEqual(syms_out[sym]["status"], "QUALIFIED")
                self.assertIn(syms_out[sym]["tier"], ("A", "B"))
                self.assertNotIn("LOOSE_BASE", syms_out[sym]["flags"])

    def test_biib_style_live_extended_climax_blocked_from_tier_a(self):
        now_et = dt.datetime(2026, 12, 3, 15, 50)
        b = _make_baseline(
            symbol="BIIB",
            last_close=259.67,
            atr14=7.73,
            vol_avg50=1_225_000.0,
            vol_med50=1_150_000.0,
            vol_max20=1_900_000.0,
            vol_max63=3_800_000.0,
            vol_max252=8_000_000.0,
            vol_max_all=12_000_000.0,
            max_down_vol10=1_300_000.0,
            med_dvol20_m=282.6,
            sma50=242.81,
            sma200=205.0,
            hi20=270.0,
            hi60=272.0,
            hi252=275.0,
            prior_10d_rng_pct=10.2,
            prior_5d_vol_ratio=0.92,
            prev_ext_sma50_atr=2.18,
            rs_score=86.0,
        )
        live = {
            "open": 274.0,
            "high": 305.65,
            "low": 271.0,
            "close": 305.06,
            "volume": 4_682_052.0,
            "prev_close": 259.67,
        }
        peer = {
            "peer_group": "Biotech",
            "peer_strong_count": 6,
            "peer_hvc_count": 2,
            "peer_breadth_pct": 5.3,
            "peer_examples": "ALNY +7.4%",
        }
        res = hs.evaluate_hvc_candidate(b, live, intraday=None, now_et=now_et, peer_ctx=peer)
        self.assertIsNotNone(res)
        self.assertEqual(res["status"], "QUALIFIED")
        self.assertGreater(res["ext50_atr"], 7.5)
        self.assertAlmostEqual(res["prev_ext50_atr"], 2.18, places=2)
        self.assertIn("LIVE_EXTENDED", res["flags"])
        self.assertIn("WIDE_CLIMAX", res["flags"])
        self.assertNotEqual(res["tier"], "A")
        self.assertEqual(res["tier"], "B")
        self.assertEqual(res["entry_style"], "Day+1 Delayed BO (> HOD)")

    def test_low_mean_rvol_not_inflated_by_median_or_stale_curve(self):
        t1130 = dt.datetime(2026, 12, 4, 11, 30)
        # 1) EZPW-style: proj_rvol=1.35x (<1.5) must NOT be promoted to QUALIFIED by med_rvol=1.63x
        ez_b = _make_baseline(
            symbol="EZPW",
            last_close=23.95,
            atr14=1.18,
            vol_avg50=877_680.0,
            vol_med50=725_550.0,
            vol_max20=2_096_000.0,
            vol_max63=2_500_000.0,
            max_down_vol10=1_300_000.0,
        )
        # At 11:30 ET universe_50d frac=0.351; 416,000 / 0.351 = 1,185,185 -> proj_rvol=1.35x, med_rvol=1.63x
        ez_bar = {"open": 23.95, "high": 24.82, "low": 23.95, "close": 24.56, "volume": 416_000.0, "prev_close": 23.95}
        ez_hit = hs.evaluate_hvc_candidate(ez_b, ez_bar, intraday=None, now_et=t1130, min_rvol=1.5)
        self.assertIsNotNone(ez_hit)
        self.assertLess(ez_hit["proj_rvol"], 1.5)
        self.assertGreater(ez_hit["med_rvol"], 1.5)
        self.assertNotEqual(ez_hit["status"], "QUALIFIED")

        # 2) SLS-style: front-loaded 50d stock profile (0.45 at 11:30) -> proj_rvol=0.72x -> rejected completely
        sls_b = _make_baseline(
            symbol="SLS",
            last_close=16.50,
            atr14=1.20,
            vol_avg50=10_000_000.0,
            vol_med50=5_000_000.0,
            vol_max20=15_000_000.0,
            vol_max63=25_000_000.0,
            max_down_vol10=6_000_000.0,
        )
        sls_b["vol_curve"] = [(0.0, 0.0), (120.0, 0.45), (180.0, 0.60), (390.0, 1.0)]
        sls_bar = {"open": 16.60, "high": 17.90, "low": 16.50, "close": 17.65, "volume": 3_250_000.0, "prev_close": 16.50}
        self.assertIsNone(hs.evaluate_hvc_candidate(sls_b, sls_bar, intraday=None, now_et=t1130, min_rvol=1.5))
        self.assertFalse(hs._passes_pass2a_filter(sls_b, sls_bar, t1130, None, min_rvol=1.5))

        # 3) Per-batch fetched_at_et overrides scan-start now_et so later batches aren't over-projected
        later_bar = dict(ez_bar, fetched_at_et=dt.datetime(2026, 12, 4, 12, 30))
        hit_later = hs.evaluate_hvc_candidate(ez_b, later_bar, intraday=None, now_et=t1130, min_rvol=1.5)
        self.assertIsNone(hit_later)  # 416k / 0.464 = 896k -> 1.02x < dev_rvol_floor (1.20x)

    def test_push_snapshot_posts_bearer_json(self):
        import io
        import json as _json
        from unittest.mock import patch

        captured = {}

        class FakeResp(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        def fake_urlopen(req, timeout=30.0):
            captured["url"] = req.full_url
            captured["auth"] = req.get_header("Authorization")
            captured["body"] = _json.loads(req.data.decode("utf-8"))
            return FakeResp(b'{"ok": true, "total_hits": 1}')

        sample = {"session_date": "2026-12-05", "hits": [{"symbol": "PANW"}]}
        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            res = hs.push_snapshot(sample, "https://hvc.onrender.com/", "my-secret-token")

        self.assertTrue(res["ok"])
        self.assertEqual(captured["url"], "https://hvc.onrender.com/api/snapshot/upload")
        self.assertEqual(captured["auth"], "Bearer my-secret-token")
        self.assertEqual(captured["body"]["session_date"], "2026-12-05")


if __name__ == "__main__":
    unittest.main()
