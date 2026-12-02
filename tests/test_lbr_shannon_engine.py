#!/usr/bin/env python3
"""tests/test_lbr_shannon_engine.py — Bit-exact Pine Parity, 4 Mathematical Invariants, & Port 8791 UI Tests."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lbr import lbr_shannon_engine as lbr_eng
import serve_lbr


TV_DIR = ROOT / "lbr" / "TRADINGVIEW_CHART_DATA"


class TestLBRShannonEngine(unittest.TestCase):
    def test_pine_math_helpers_sma_seeded_exact(self):
        """Verifies tv_rma, tv_ema, tv_atr, tv_rsi, 3/10 Osc, Pinball RSI, and TP Metric match Pine v5 math."""
        s = pd.Series([10.0, 12.0, 14.0, 16.0, 18.0, 20.0])

        # tv_ema(3): bar 2 seeded with mean(10,12,14)=12.0; bar 3 = 0.5*16 + 0.5*12 = 14.0
        ema3 = lbr_eng.tv_ema(s, 3)
        self.assertTrue(np.isnan(ema3.iloc[0]))
        self.assertTrue(np.isnan(ema3.iloc[1]))
        self.assertAlmostEqual(ema3.iloc[2], 12.0, places=9)
        self.assertAlmostEqual(ema3.iloc[3], 14.0, places=9)
        self.assertAlmostEqual(ema3.iloc[4], 16.0, places=9)
        self.assertAlmostEqual(ema3.iloc[5], 18.0, places=9)

        # tv_rma(3): bar 2 seeded with mean(10,12,14)=12.0; bar 3 = (1/3)*16 + (2/3)*12 = 13.333333333...
        rma3 = lbr_eng.tv_rma(s, 3)
        self.assertAlmostEqual(rma3.iloc[2], 12.0, places=9)
        self.assertAlmostEqual(rma3.iloc[3], (16.0 + 24.0) / 3.0, places=9)

        # 3/10 Oscillator & Pinball & TP Metric on synthetic monotonic + choppy series
        idx = pd.date_range("2026-01-01", periods=40, freq="B")
        c = pd.Series(100.0 + 0.5 * np.arange(40), index=idx)
        df = pd.DataFrame({
            "time": idx,
            "open": c - 0.5,
            "high": c + 1.0,
            "low": c - 1.0,
            "close": c,
            "volume": np.full(40, 1_000_000.0),
        })
        res = lbr_eng.run_lbr_engine(df)
        expected_osc_fast = (df["close"].rolling(3).mean() - df["close"].rolling(10).mean()).reset_index(drop=True)
        pd.testing.assert_series_equal(res["oscFast"], expected_osc_fast, check_names=False)
        pd.testing.assert_series_equal(res["oscSlow"], expected_osc_fast.rolling(16).mean(), check_names=False)
        # Constant exact roc1 = +0.5 -> ma_up == 0 and ma_dn == 0 -> tv_rsi fills NaN RS with 50.0
        self.assertTrue(np.allclose(res["pinballRSI"].iloc[10:], 50.0))
        self.assertTrue(res["tpMetric"].iloc[-1] > 0.0)

    def test_authentic_lbr_webinar_rules_and_conviction_selectivity(self):
        """Verifies authentic LBR webinar rules: Z-Day not ★★★ HIGH, selective ★★★ rate, Quiz Q8 coil rule, 5-SMA single cross, OHLC clamping."""
        # 1. ES=F on 2026-11-16 (Z-Day WRB, pbID=-10) must NOT be convTier=3
        es_pair = lbr_eng.evaluate_symbol_lbr("ES=F", tf="1D")
        self.assertIsNotNone(es_pair)
        es_df, es_dash = es_pair
        if int(es_dash["pbID"]) == -10:
            self.assertEqual(int(es_dash["convTier"]), 2)
            self.assertIn("Z-DAY", str(es_dash["convStr"]))

        # 2. Historical selectivity across last 450 1D bars: 5%..22% should be ★★★ HIGH
        for sym in ("ES=F", "NQ=F", "SPY", "QQQ", "NVDA"):
            pair = lbr_eng.evaluate_symbol_lbr(sym, tf="1D")
            self.assertIsNotNone(pair)
            sub = pair[0].tail(450)
            high_rate = float((sub["convTier"] == 3).mean())
            self.assertGreaterEqual(high_rate, 0.05, f"{sym} ★★★ rate too low: {high_rate:.1%}")
            self.assertLessEqual(high_rate, 0.22, f"{sym} ★★★ rate too high: {high_rate:.1%}")

            # Quiz Q8 invariant: when contraction (3BT/ID/NR7) is active, pbID is never +-2
            coil_bars = sub[sub["isContract"]]
            self.assertEqual(int(coil_bars["pbID"].isin([2, -2]).sum()), 0, f"{sym} violated Quiz Q8 coil rule")

            # 5-SMA first cross (±4, ±5) must never fire on consecutive bars
            s5 = sub["pbID"].isin([4, -4, 5, -5])
            consec_s5 = int((s5 & s5.shift(1, fill_value=False)).sum())
            self.assertEqual(consec_s5, 0, f"{sym} had consecutive 5-SMA cross signals")

        # 3. OHLC clamping integrity on futures (e.g. ZW=F): 0 <= closePosPct <= 100
        zw_pair = lbr_eng.evaluate_symbol_lbr("ZW=F", tf="1D")
        if zw_pair is not None:
            zw_df = zw_pair[0]
            self.assertTrue(((zw_df["closePosPct"] >= 0.0) & (zw_df["closePosPct"] <= 100.0)).all())

        # 4. Run 4 Mathematical Invariants on TradingView NQ1! 1D and 15m CSV datasets if present
        csv_1d = TV_DIR / "CME_MINI_NQ1!, 1D_d56d4.csv"
        csv_15m = TV_DIR / "CME_MINI_NQ1!, 15_cc8f4.csv"
        if csv_1d.exists() and csv_15m.exists():
            df_1d = pd.read_csv(csv_1d)
            res_1d = lbr_eng.run_lbr_engine(df_1d)
            rep_1d = lbr_eng.verify_invariants_and_parity(res_1d)
            self.assertTrue(rep_1d["all_invariants_passed"], f"1D invariants failed: {rep_1d}")

            df_15m = pd.read_csv(csv_15m)
            res_15m = lbr_eng.run_lbr_engine(df_15m, daily_df=df_1d, is_intraday=True, is_futures=True)
            rep_15m = lbr_eng.verify_invariants_and_parity(res_15m)
            self.assertTrue(rep_15m["all_invariants_passed"], f"15m invariants failed: {rep_15m}")

    def test_four_mandatory_invariants_across_core_symbols_and_timeframes(self):
        """Enforces all 4 Mathematical Invariants across stocks, ETFs, & futures on 1D, 240m, 30m, 15m."""
        for sym in ("SPY", "QQQ", "NVDA", "TSLA", "NQ=F", "GC=F", "ES=F"):
            for tf in ("1D", "240m", "30m", "15m"):
                pair = lbr_eng.evaluate_symbol_lbr(sym, tf=tf)
                self.assertIsNotNone(pair, f"Missing local datastore bars for {sym} {tf}")
                df_out, dash = pair
                rep = lbr_eng.verify_invariants_and_parity(df_out)
                self.assertEqual(rep["bad_long_geometry"], 0, f"{sym} {tf} bad_long_geometry: {rep}")
                self.assertEqual(rep["bad_short_geometry"], 0, f"{sym} {tf} bad_short_geometry: {rep}")
                self.assertEqual(rep["bad_exhausted_longs"], 0, f"{sym} {tf} bad_exhausted_longs: {rep}")
                self.assertEqual(rep["bad_exhausted_shorts"], 0, f"{sym} {tf} bad_exhausted_shorts: {rep}")
                self.assertEqual(rep["bad_div_separation"], 0, f"{sym} {tf} bad_div_separation: {rep}")
                self.assertEqual(rep["bad_false_coil"], 0, f"{sym} {tf} bad_false_coil: {rep}")
                self.assertTrue(rep["all_invariants_passed"])
                self.assertEqual(len(dash.get("rows", [])), 9)

    def test_trend_day_likelihood_and_30m_open_plan(self):
        """Verifies Trend-Day Score separation (Coils >= 70 vs Z-Day <= 20) and 30m Open Plan fields."""
        pair = lbr_eng.evaluate_symbol_lbr("NQ=F", tf="1D")
        self.assertIsNotNone(pair)
        df_out, dash = pair

        self.assertIn("trendDayScore", df_out.columns)
        self.assertIn("trendDayScore", dash)
        self.assertIn("trendDayTier", dash)
        self.assertIn("trendDayBias", dash)
        self.assertIn("open30mPlan", dash)

        plan = dash["open30mPlan"]
        for key in ("prevHigh", "prevLow", "prevPOC", "prevVAH", "prevVAL", "bullChecklist", "bearChecklist", "avoidRule", "summaryShort"):
            self.assertIn(key, plan)
        self.assertGreaterEqual(len(plan["bullChecklist"]), 3)
        self.assertGreaterEqual(len(plan["bearChecklist"]), 3)

        sub = df_out.iloc[55:]
        z_bars = sub[sub["pbID"] == -10]
        if len(z_bars) > 0:
            self.assertTrue((z_bars["trendDayScore"] <= 20).all(), "Z-Day climax bars must be penalized <= 20 Trend-Day Score")

        dbl_coils = sub[sub["isNR7"] & sub["isID"] & (~sub["exhaustedBull"]) & (~sub["exhaustedBear"]) & (sub["pbID"] != -10)]
        if len(dbl_coils) > 0:
            self.assertGreater(float(dbl_coils["trendDayScore"].mean()), 65.0)

        # Pinned M&A / Buyout range filter (< 0.65% 5D avg range) excludes VRNS & BMBL from scans
        vrns_pair = lbr_eng.evaluate_symbol_lbr("VRNS", tf="1D", as_of_date="2026-11-17")
        if vrns_pair is not None:
            vrns_df, vrns_dash = vrns_pair
            self.assertTrue(bool(vrns_df["isPinnedBuyout"].iloc[-1]))
            self.assertLessEqual(int(vrns_dash["trendDayScore"]), 15)
            self.assertIn("PINNED", vrns_dash["convStr"])
        pinned_scan = lbr_eng.scan_universe_lbr(["VRNS", "BMBL", "SPY"], tf="1D", as_of_date="2026-11-17", preset="all")
        pinned_syms = [r["symbol"] for r in pinned_scan]
        self.assertNotIn("VRNS", pinned_syms)
        self.assertNotIn("BMBL", pinned_syms)

        # Verify LBR_925_Trend_Day_Radar.pine exists, fixes coil exhaustion & plain-English table
        pine_path = ROOT / "lbr" / "LBR_925_Trend_Day_Radar.pine"
        self.assertTrue(pine_path.exists())
        pine_txt = pine_path.read_text(encoding="utf-8")
        self.assertIn("//@version=5", pine_txt)
        self.assertIn("f_dailyTrendDayDual", pine_txt)
        self.assertIn("not isContractD", pine_txt)
        self.assertIn("evalMode", pine_txt)
        self.assertIn("plotshape(", pine_txt)
        self.assertIn("Trend-Day Odds", pine_txt)
        self.assertIn("Step-by-Step Rules", pine_txt)
        self.assertIn("checkMin        = input.int(25", pine_txt)
        self.assertIn("alertcondition(", pine_txt)
        self.assertIn("alert(", pine_txt)
        self.assertIn("d0IsClosed", pine_txt)
        self.assertIn("Auto (Latest Completed Daily Bar)", pine_txt)
        self.assertIn("Setup Bar:", pine_txt)
        self.assertIn("hist30Vols", pine_txt)
        self.assertIn("sw5High", pine_txt)
        self.assertIn("345600000", pine_txt)
        self.assertIn("rthCumTPV", pine_txt)
        self.assertIn("vwapPersistBull", pine_txt)
        self.assertIn("confCloseP", pine_txt)
        self.assertIn("nrTolD", pine_txt)
        self.assertIn("10:00 ET GATE:", pine_txt)
        self.assertIn("dailyTicker", pine_txt)
        self.assertIn("session.regular", pine_txt)
        self.assertIn("isMaruBreakD", pine_txt)
        self.assertIn("isMacroBullD", pine_txt)
        self.assertNotIn("not syminfo.type ==", pine_txt)
        self.assertNotIn("extTicker", pine_txt)

    def test_directional_marubozu_expansion_filter_prevents_false_consecutive_trend_day(self):
        """Verifies that a directional expansion bar with >=65% body closing on its extreme is disqualified from being a coil."""
        # On COKE 2026-11-11: Genuine equilibrium coil (NR7 + ID + 3BT, Body 31%) -> Score >= 85
        pair11 = lbr_eng.evaluate_symbol_lbr("COKE", tf="1D", use_prior_bar=False, as_of_date="2026-11-11")
        self.assertIsNotNone(pair11)
        df11, dash11 = pair11
        self.assertGreaterEqual(dash11.get("trendDayScore", 0), 85)

        # On COKE 2026-11-12: 98% solid red Marubozu dump closing at dead low (0%) -> must be disqualified (score <= 25)
        pair12 = lbr_eng.evaluate_symbol_lbr("COKE", tf="1D", use_prior_bar=False, as_of_date="2026-11-12")
        self.assertIsNotNone(pair12)
        df12, dash12 = pair12
        self.assertLessEqual(dash12.get("trendDayScore", 100), 25)
        self.assertFalse(df12.iloc[-1].get("isNR7"))
        self.assertFalse(df12.iloc[-1].get("is3BT"))

    def test_historical_as_of_date_screening_and_next_day_outcome(self):
        """Verifies point-in-time `as_of_date` slicing (zero lookahead), 20D 30m RVOL, and T+1 30m confirmation."""
        # Synthetic 30m frame with a missing immediate prior date & a 10:00 AM bar that must NOT be mixed into 9:30-10:00
        dates = [f"2026-10-{d:02d}" for d in range(1, 21)] + ["2026-10-23"]
        rows_30m = []
        for idx_d, dt in enumerate(dates):
            vol_930 = 2000.0 if dt == "2026-10-23" else 1000.0
            rows_30m.append({"datetime": pd.Timestamp(f"{dt} 09:30:00"), "open": 100.0, "high": 102.0, "low": 99.8, "close": 101.8, "volume": vol_930})
            rows_30m.append({"datetime": pd.Timestamp(f"{dt} 10:00:00"), "open": 101.8, "high": 105.0, "low": 101.5, "close": 104.0, "volume": 9999.0})
        syn_30m = pd.DataFrame(rows_30m).set_index("datetime")
        m30 = lbr_eng._extract_first_30m_session_metrics(syn_30m, "2026-10-23", prev_trade_date="2026-10-22")
        self.assertIsNotNone(m30)
        self.assertAlmostEqual(m30["high"], 102.0)  # Must exclude 10:00 bar's high=105.0
        self.assertAlmostEqual(m30["rvol30m"], 2.0)  # Must compare against 20-day avg (1000.0), not fall back to 1.0

        rbrk_pair = lbr_eng.evaluate_symbol_lbr("RBRK", tf="1D", as_of_date="2026-10-22", include_next_day_30m=True)
        if rbrk_pair is not None:
            _, rbrk_dash = rbrk_pair
            self.assertGreaterEqual(rbrk_dash["trendDayScore"], 80)
            self.assertEqual(rbrk_dash["nextDay30mStatus"], "✅ 30m BULL DRIVE")

        pair = lbr_eng.evaluate_symbol_lbr("SPY", tf="1D", as_of_date="2026-10-15", include_next_day_30m=True)
        self.assertIsNotNone(pair)
        df_out, dash = pair
        self.assertEqual(str(df_out["tradeDate"].iloc[-1]), "2026-10-15")
        self.assertEqual(dash["tradeDate"], "2026-10-15")

        nd = dash.get("nextDayOutcome")
        self.assertIsNotNone(nd)
        self.assertGreater(nd["nextDateStr"], "2026-10-15")
        self.assertIn("nextDayType", nd)
        self.assertIn("next30mStatus", nd)
        self.assertTrue(nd["hasActual30mBar"])

        futs = lbr_eng.get_universe_symbols("futures")
        td_rows = lbr_eng.scan_universe_lbr(futs, tf="1D", preset="trend_day_likely", as_of_date="2026-10-15")
        for r in td_rows:
            self.assertEqual(r["tradeDate"], "2026-10-15")
            self.assertGreaterEqual(r["trendDayScore"], 60)
            self.assertNotEqual(r["pbID"], -10)
            self.assertIsNotNone(r.get("nextDayOutcome"))


class TestServeLBRStudio(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        serve_lbr.app.config["TESTING"] = True
        cls.client = serve_lbr.app.test_client()

    def test_index_html_renders_three_panes_and_controls(self):
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        html = resp.get_data(as_text=True)
        self.assertIn("LBR &amp; Shannon Quantitative Screener &amp; Playbook Studio", html)
        self.assertIn("price_chart_div", html)
        self.assertIn("osc_chart_div", html)
        self.assertIn("screener_tbody", html)
        self.assertIn("dash_tbody", html)
        self.assertIn("mtf_grid", html)
        self.assertIn("btn_parity_audit", html)
        self.assertIn("fitYAxisToCurrentPrice", html)
        self.assertIn("priceScale('right').applyOptions", html)
        self.assertIn("autoScale: true", html)
        self.assertIn("inp_asof_date", html)
        self.assertIn("trend_day_card", html)
        self.assertIn("trend_day_likely", html)

    def test_api_scan_and_presets(self):
        r_all = self.client.get("/api/scan?universe=futures&tf=1D&preset=all")
        self.assertEqual(r_all.status_code, 200)
        d_all = r_all.get_json()
        self.assertEqual(d_all["status"], "ok")
        self.assertGreaterEqual(d_all["count"], 10)
        row0 = d_all["rows"][0]
        for col in ("convTier", "stageCode", "pbID", "contractScore", "dist50ATR", "preCloseAction", "ema20", "volRatio", "high", "low", "trendDayScore", "open30mSummary"):
            self.assertIn(col, row0)

        r_bar1 = self.client.get("/api/scan?universe=futures&tf=15m&dash_source=bar1&preset=high_conv")
        self.assertEqual(r_bar1.status_code, 200)
        d_bar1 = r_bar1.get_json()
        self.assertEqual(d_bar1["status"], "ok")
        for r in d_bar1["rows"]:
            self.assertEqual(r["convTier"], 3)
            self.assertNotEqual(r["pbID"], 0)

        r_dates = self.client.get("/api/available_dates?universe=futures")
        self.assertEqual(r_dates.status_code, 200)
        d_dates = r_dates.get_json()
        self.assertEqual(d_dates["status"], "ok")
        self.assertGreater(len(d_dates["dates"]), 100)

        r_td = self.client.get("/api/scan?universe=futures&tf=1D&preset=trend_day_likely&as_of_date=2026-10-15")
        self.assertEqual(r_td.status_code, 200)
        d_td = r_td.get_json()
        self.assertEqual(d_td["status"], "ok")
        self.assertEqual(d_td["active_date"], "2026-10-15")
        scores_td = [r["trendDayScore"] for r in d_td["rows"]]
        self.assertEqual(scores_td, sorted(scores_td, reverse=True))
        for r in d_td["rows"]:
            self.assertGreaterEqual(r["trendDayScore"], 60)
            self.assertNotEqual(r["pbID"], -10)
            self.assertIsNotNone(r.get("nextDayType"))

    def test_api_symbol_and_inspect_bar(self):
        r_sym = self.client.get("/api/symbol?symbol=NQ=F&tf=15m&limit=200")
        self.assertEqual(r_sym.status_code, 200)
        d_sym = r_sym.get_json()
        self.assertEqual(d_sym["status"], "ok")
        self.assertEqual(len(d_sym["bars"]), 200)
        self.assertEqual(len(d_sym["dashboard"]["rows"]), 9)
        self.assertIn("open30mPlan", d_sym["dashboard"])

        r_hist_dt = self.client.get("/api/symbol?symbol=SPY&tf=1D&as_of_date=2026-10-15")
        self.assertEqual(r_hist_dt.status_code, 200)
        d_hist_dt = r_hist_dt.get_json()
        self.assertEqual(d_hist_dt["dashboard"]["tradeDate"], "2026-10-15")
        self.assertIsNotNone(d_hist_dt["dashboard"].get("nextDayOutcome"))
        self.assertEqual(d_hist_dt["as_of_bar_time"], "2026-10-15")
        self.assertGreater(d_hist_dt["bars"][-1]["time"], "2026-10-15")
        self.assertLess(d_hist_dt["as_of_bar_logical_idx"], len(d_hist_dt["bars"]) - 1)

        # Inspect historical bar index returned in bars[100]
        hist_idx = d_sym["bars"][100]["origIdx"]
        r_hist = self.client.get(f"/api/symbol?symbol=NQ=F&tf=15m&inspect_idx={hist_idx}")
        self.assertEqual(r_hist.status_code, 200)
        d_hist = r_hist.get_json()
        self.assertEqual(d_hist["dashboard"]["bar_index"], hist_idx)

    def test_api_mtf_matrix_parity_audit_and_reload(self):
        r_mtf = self.client.get("/api/mtf_matrix?symbol=NQ=F")
        self.assertEqual(r_mtf.status_code, 200)
        d_mtf = r_mtf.get_json()
        self.assertEqual(d_mtf["status"], "ok")
        for tf in ("1D", "240m", "30m", "15m"):
            self.assertIn(tf, d_mtf["timeframes"])
        self.assertIn("scenario", d_mtf["shannon_guidance"])

        r_audit = self.client.get("/api/parity_audit")
        self.assertEqual(r_audit.status_code, 200)
        d_audit = r_audit.get_json()
        self.assertTrue(d_audit["all_verified"], f"Parity audit failed: {d_audit}")

        r_reload = self.client.post("/api/reload_dataset")
        self.assertEqual(r_reload.status_code, 200)
        self.assertEqual(r_reload.get_json()["status"], "reloaded")


if __name__ == "__main__":
    unittest.main()
