"""Unit & integration tests for Morales 360° OWL + Martin Luk Masterclass (btDs_3qvU_c) upgrades."""

from __future__ import annotations

import datetime as dt
import tempfile
import unittest
from pathlib import Path
from unittest import mock
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from bookmap.protocol import OrderState
from live_charts import alerts_engine, focus_plan_store, morales_context, pine_indicators, rvol_engine
from luk import martin_luk_engine as luk_eng
import serve_live_charts

ET = ZoneInfo("America/New_York")


def _make_daily_df(closes, opens=None, highs=None, lows=None, vols=None, start="2026-01-02") -> pd.DataFrame:
    n = len(closes)
    idx = pd.bdate_range(start=start, periods=n)
    c = np.array(closes, dtype=float)
    o = np.array(opens, dtype=float) if opens is not None else c * 0.995
    h = np.array(highs, dtype=float) if highs is not None else np.maximum(o, c) * 1.01
    l = np.array(lows, dtype=float) if lows is not None else np.minimum(o, c) * 0.99
    v = np.array(vols, dtype=float) if vols is not None else np.full(n, 1_000_000.0)
    return pd.DataFrame({"open": o, "high": h, "low": l, "close": c, "volume": v}, index=idx)


class TestRvolAndVduRules(unittest.TestCase):
    def test_bigcap_vdu_and_light_vol_and_pp_stall(self):
        # Mega-cap ($1B avg $vol): -32.7% vol qualifies as Big-Cap VDU
        bc = rvol_engine.classify_owl_bar(
            eff_vol=673_000.0, close=118.0, prev_close=120.0, high=119.0, low=116.0,
            vol_avg_50d=1_000_000.0, max_down_10=1_200_000.0, max_down_5=1_000_000.0,
            avg_dollar_vol=1_000_000_000.0,
        )
        self.assertTrue(bc["is_vdu"])
        self.assertTrue(bc["is_bigcap_vdu"])
        self.assertEqual(bc["signal"], "Big-Cap VDU")

        # Small-cap: -32.7% vol is NOT VDU (strict -35%), instead Light-Vol
        sc = rvol_engine.classify_owl_bar(
            eff_vol=673_000.0, close=18.0, prev_close=18.5, high=18.6, low=17.8,
            vol_avg_50d=1_000_000.0, max_down_10=1_200_000.0, max_down_5=1_000_000.0,
            avg_dollar_vol=18_000_000.0,
        )
        self.assertFalse(sc["is_vdu"])
        self.assertTrue(sc["is_light_vol"])
        self.assertEqual(sc["signal"], "Light-Vol")

        # NVDA/SPCX -22% pullback: Light-Vol, NOT VDU even for mega-cap
        lv = rvol_engine.classify_owl_bar(
            eff_vol=780_000.0, close=135.0, prev_close=141.0, high=136.5, low=134.0,
            vol_avg_50d=1_000_000.0, max_down_10=1_200_000.0, max_down_5=1_000_000.0,
            avg_dollar_vol=5_000_000_000.0,
        )
        self.assertFalse(lv["is_vdu"])
        self.assertTrue(lv["is_light_vol"])

        # QNT Dec 15 PP Stall: up close on >max_down_10 vol, but close_pos < 0.45
        st = rvol_engine.classify_owl_bar(
            eff_vol=1_500_000.0, close=54.4, prev_close=53.0, high=60.0, low=53.5,
            vol_avg_50d=1_000_000.0, max_down_10=1_100_000.0, max_down_5=1_000_000.0,
        )
        self.assertTrue(st["is_pp_stalled"])
        self.assertFalse(st["is_pp10"])
        self.assertEqual(st["signal"], "PP Stall")


class TestMorales360AndLukContext(unittest.TestCase):
    def test_ipo_short_history_supported(self):
        # 18 bars like ANT IPO -> enabled=True, is_ipo=True, D6_EMA present, IPO Low present
        closes = np.linspace(83.0, 145.0, 18)
        df = _make_daily_df(closes)
        qqq = _make_daily_df(np.linspace(500.0, 560.0, 60))
        ctx = morales_context.compute_morales_context_from_dfs(
            "ANT", df, qqq_df=qqq, now_et=dt.datetime(2026, 12, 23, 10, 0, tzinfo=ET), skip_h1=True
        )
        self.assertTrue(ctx["enabled"])
        self.assertTrue(ctx["is_ipo"])
        self.assertIn("D6_EMA", ctx["daily_levels"])
        self.assertEqual(ctx["price_ur"]["tag"], "IPO_LOW")

    def test_bgu_vs_gupp_vs_non_bgu_and_flip_short(self):
        # Build 70-bar uptrend with a gap-up at bar 68
        closes = np.full(70, 100.0)
        opens = np.full(70, 99.5)
        highs = np.full(70, 101.0)
        lows = np.full(70, 99.0)
        vols = np.full(70, 1_000_000.0)
        # Put a down day at bar 65 with vol 1.1M
        closes[65] = 99.0
        vols[65] = 1_100_000.0
        # Bar 68: GUPP (gap +2.5%, vol 1.3M > 1.1M md10, < 1.5x avg)
        opens[68] = 102.5
        lows[68] = 102.0
        highs[68] = 105.0
        closes[68] = 104.5
        vols[68] = 1_300_000.0
        # Bar 69: pulls back inside
        opens[69] = 104.2
        lows[69] = 102.6
        highs[69] = 104.8
        closes[69] = 103.5
        vols[69] = 800_000.0

        df_gupp = _make_daily_df(closes, opens, highs, lows, vols)
        qqq = _make_daily_df(np.linspace(500.0, 560.0, 70))
        ctx_g = morales_context.compute_morales_context_from_dfs(
            "OKTA", df_gupp, qqq_df=qqq, quote={"last": 103.0, "low": 102.5, "high": 104.0},
            now_et=dt.datetime(2026, 12, 23, 10, 0, tzinfo=ET), skip_h1=True,
        )
        self.assertIsNotNone(ctx_g["recent_gap_catalyst"])
        self.assertEqual(ctx_g["recent_gap_catalyst"]["type"], "GUPP")
        self.assertFalse(ctx_g["bgu_flip_short"])
        self.assertIn("BGU_LOW", ctx_g["daily_levels"])

        # Same chart but live breaks below GUPP low (102.0) -> 360° short flip!
        ctx_flip = morales_context.compute_morales_context_from_dfs(
            "OKTA", df_gupp, qqq_df=qqq, quote={"last": 101.2, "low": 101.0, "high": 103.0},
            now_et=dt.datetime(2026, 12, 23, 10, 0, tzinfo=ET), skip_h1=True,
        )
        self.assertTrue(ctx_flip["bgu_flip_short"])
        self.assertEqual(ctx_flip["plan_360"]["bias_360"], "SHORT")

        # Upgrade vol at bar 68 to 1.8M (>= 1.5x avg) -> BGU!
        vols[68] = 1_800_000.0
        df_bgu = _make_daily_df(closes, opens, highs, lows, vols)
        ctx_b = morales_context.compute_morales_context_from_dfs(
            "CRWD", df_bgu, qqq_df=qqq, now_et=dt.datetime(2026, 12, 23, 10, 0, tzinfo=ET), skip_h1=True
        )
        self.assertEqual(ctx_b["recent_gap_catalyst"]["type"], "BGU")

    def test_century_mark_and_inverse_proxy(self):
        closes = np.linspace(440.0, 487.45, 70)
        highs = closes * 1.01
        highs[-1] = 501.20  # rejected $500 Livermore Century Mark like PANW Dec 18
        df = _make_daily_df(closes, highs=highs)
        qqq = _make_daily_df(np.linspace(500.0, 560.0, 70))
        ctx = morales_context.compute_morales_context_from_dfs(
            "PANW", df, qqq_df=qqq, quote={"last": 487.45, "high": 500.5, "low": 485.0},
            now_et=dt.datetime(2026, 12, 23, 10, 0, tzinfo=ET), skip_h1=True,
        )
        self.assertEqual(ctx["century_mark"], 500.0)
        self.assertTrue(ctx["century_short"])
        self.assertEqual(morales_context.get_inverse_proxy("XLF"), "FAZ")
        self.assertEqual(morales_context.get_inverse_proxy("QQQ"), "SQQQ")

    def test_luk_chop_w9_airgap_and_quiet_pb(self):
        n = 120
        closes = np.linspace(50.0, 120.0, n)
        # Last 20 bars repeatedly undercut PDL & whip-close back above it (true UCT whipsaw >= 35%)
        highs = closes * 1.02
        lows = closes * 0.985
        for k in range(n - 20, n):
            lows[k] = lows[k - 1] - 0.50
            closes[k] = lows[k - 1] + 0.10
        df_chop = _make_daily_df(closes, highs=highs, lows=lows)
        mc = luk_eng.compute_luk_masterclass_metrics(df_chop)
        self.assertTrue(mc["is_choppy"])
        self.assertGreaterEqual(mc["chop_uc_rate_20d"], 35.0)

        # Quiet 42D strong + 3D light-vol pullback (CBRS pattern)
        c2 = np.linspace(60.0, 120.0, 100)
        v2 = np.full(100, 1_000_000.0)
        c2[-3:] = [118.0, 116.0, 114.5]
        v2[-3:] = [600_000.0, 550_000.0, 500_000.0]
        df_qpb = _make_daily_df(c2, vols=v2)
        mc2 = luk_eng.compute_luk_masterclass_metrics(df_qpb)
        self.assertTrue(mc2["is_quiet_leader_pb"])

        c3 = np.concatenate([
            np.linspace(50, 100, 100),
            np.array([108, 118, 130, 145, 160, 158, 150, 140, 132, 128, 125, 118], dtype=float),
        ])
        df_ag = _make_daily_df(c3)
        mc3 = luk_eng.compute_luk_masterclass_metrics(df_ag)
        self.assertTrue(mc3["weekly_air_gap"])

    def test_qqq_rally_cycle_exit_style(self):
        # Early bull: strong uptrend (sma10 > sma20), brief dip below sma10, reclaimed for 2 days (rally_days=2, dist_10d<2.5%)
        c_early = np.concatenate([
            np.linspace(480, 520, 45),
            np.array([520, 521, 522, 523, 524, 523, 521, 519, 517, 520, 522.0], dtype=float),
        ])
        r_early = morales_context.classify_qqq_regime_from_df(_make_daily_df(c_early))
        self.assertIn("Early", r_early["exit_style"])
        # Extended bull (10+ days above 10S)
        c_ext = np.linspace(500.0, 560.0, 60)
        r_ext = morales_context.classify_qqq_regime_from_df(_make_daily_df(c_ext))
        self.assertIn("Extended", r_ext["exit_style"])


class TestExecutionGuardsAndAlerts(unittest.TestCase):
    def test_max_pos_pct_cap_on_ultra_tight_stop(self):
        orig_cfg = serve_live_charts.runtime.risk_cfg
        try:
            serve_live_charts.runtime.risk_cfg.sizing_mode = "risk"
            serve_live_charts.runtime.risk_cfg.default_risk_dollars = 500.0
            serve_live_charts.runtime.risk_cfg.account_equity_usd = 100_000.0
            serve_live_charts.runtime.risk_cfg.max_pos_pct = 25.0
            serve_live_charts.runtime.risk_cfg.max_pos_cap_enabled = True
            # Entry $100, ultra-tight $0.25 stop -> risk qty=2000, but 25% of $100k = $25k -> cap=250 shares!
            qty, reason = serve_live_charts._resolve_das_qty_detail("NVDA", None, 100.0, 99.75)
            self.assertEqual(qty, 250)
            self.assertIn("25% eq cap", reason or "")
        finally:
            serve_live_charts.runtime.risk_cfg = orig_cfg

    def test_session_stopout_canary(self):
        rt = serve_live_charts.runtime
        orig_cnt = rt.session_stopouts
        orig_ids = set(rt._counted_stopout_ids)
        try:
            rt.session_stopouts = 0
            rt._counted_stopout_ids.clear()
            rt._last_pos_qty["NVDA"] = (100, 140.0)
            o = OrderState(
                order_id=999901, client_id=321, symbol="NVDA", action="SELL",
                order_type="STP", qty=100, stop_price=138.0, avg_fill_price=137.9, status="FILLED",
            )
            rt._on_order_event(o)
            rt._on_order_event(o)  # duplicate ignored
            self.assertEqual(rt.session_stopouts, 1)
        finally:
            rt.session_stopouts = orig_cnt
            rt._counted_stopout_ids = orig_ids

    def test_luk_intraminute_short_above_vwap_alert(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "alerts.json"
            eng = alerts_engine.AlertsEngine(path=p)
            eng.add_rule({"scope": "NVDA", "condition": "luk_intraminute_5m_lo", "tf": "5m", "cooldown_sec": 0})
            pine_sig = {"5m": {"luk_intra": {"prev_bar_high": 144.0, "prev_bar_low": 142.0, "dist_hod_adr": 0.18}}}
            # Baseline tick above 142.0
            eng.evaluate_quote(
                {"symbol": "NVDA", "last": 142.20, "volume": 500_000, "prev_close": 140.0},
                live_vwap=140.50,
                pine_signals_by_tf=pine_sig,
            )
            # Breaks 142.0 intraminute while STILL ABOVE VWAP (140.50)!
            evs = eng.evaluate_quote(
                {"symbol": "NVDA", "last": 141.90, "volume": 510_000, "prev_close": 140.0},
                live_vwap=140.50,
                pine_signals_by_tf=pine_sig,
            )
            self.assertEqual(len(evs), 1)
            self.assertIn("SHORT TRIGGER", evs[0]["message"])
            self.assertIn("above VWAP", evs[0]["message"])
            self.assertIn("0.18 ADR from high", evs[0]["message"])

    def test_auto_overnight_vs_smart_session_routing(self):
        from live_charts.ib_watchlist_client import is_overnight_session_et, resolve_equity_exchange

        # Pre-Market Wed 08:10 ET -> SMART (NOT OVERNIGHT)
        wed_pre = dt.datetime(2026, 12, 23, 8, 10, tzinfo=ET)
        self.assertFalse(is_overnight_session_et(wed_pre))
        self.assertEqual(resolve_equity_exchange(True, wed_pre), "SMART")
        # RTH Wed 10:30 ET -> SMART
        wed_rth = dt.datetime(2026, 12, 23, 10, 30, tzinfo=ET)
        self.assertEqual(resolve_equity_exchange(True, wed_rth), "SMART")
        # After-Hours Wed 17:00 ET -> SMART
        wed_ah = dt.datetime(2026, 12, 23, 17, 0, tzinfo=ET)
        self.assertEqual(resolve_equity_exchange(True, wed_ah), "SMART")
        # Blue Ocean Overnight Sun 21:00 ET & Wed 02:30 ET -> OVERNIGHT
        sun_ovn = dt.datetime(2026, 12, 20, 21, 0, tzinfo=ET)
        wed_ovn = dt.datetime(2026, 12, 23, 2, 30, tzinfo=ET)
        self.assertTrue(is_overnight_session_et(sun_ovn))
        self.assertEqual(resolve_equity_exchange(True, sun_ovn), "OVERNIGHT")
        self.assertTrue(is_overnight_session_et(wed_ovn))
        self.assertEqual(resolve_equity_exchange(True, wed_ovn), "OVERNIGHT")
        # Saturday -> SMART (Blue Ocean closed)
        sat = dt.datetime(2026, 12, 26, 14, 0, tzinfo=ET)
        self.assertFalse(is_overnight_session_et(sat))
        self.assertEqual(resolve_equity_exchange(True, sat), "SMART")

    def test_apply_focus_default_rules_idempotent_and_regime_aware(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "alerts.json"
            eng = alerts_engine.AlertsEngine(path=p)
            res_chop = eng.apply_focus_default_rules("Focus", focus_board={"qqq_regime": {"state": "CHOP"}})
            self.assertEqual(res_chop["count"], 7)
            # Re-applying is strictly idempotent (no duplicate rules)
            eng.apply_focus_default_rules("Focus", focus_board={"qqq_regime": {"state": "CHOP"}})
            focus_ids = [r.id for r in eng.rules if r.id.startswith("r_focus_")]
            self.assertEqual(len(focus_ids), 7)
            self.assertIn("r_focus_short_5m_lo", focus_ids)
            # Switching to BULL drops fast-short rule automatically
            res_bull = eng.apply_focus_default_rules("Focus", focus_board={"qqq_regime": {"state": "BULL"}})
            self.assertEqual(res_bull["count"], 6)
            focus_ids_bull = [r.id for r in eng.rules if r.id.startswith("r_focus_")]
            self.assertNotIn("r_focus_short_5m_lo", focus_ids_bull)

    def test_peer_redundancy_dedup(self):
        rng = np.random.default_rng(7)
        base = pd.Series(rng.normal(0.001, 0.02, 25))
        s_a = base
        s_b = base * 0.9 + pd.Series(rng.normal(0.0, 0.005, 25))
        warns = focus_plan_store.detect_peer_redundancy(
            [{"symbol": "CRWD"}, {"symbol": "PANW"}],
            {"CRWD": s_a, "PANW": s_b},
            corr_threshold=0.72,
        )
        self.assertEqual(len(warns), 1)
        self.assertEqual(warns[0]["pair"], ["CRWD", "PANW"])


if __name__ == "__main__":
    unittest.main()
