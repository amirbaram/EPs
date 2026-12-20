"""Offline unit tests for cot_engine.py and serve_cot.py."""
from __future__ import annotations

import unittest
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

import cot_engine as ce
import serve_cot


def _make_synthetic_df(
    code: str = "13874A",
    symbol: str = "ES",
    name: str = "S&P 500 E-Mini",
    group: str = "INDICES",
    n_weeks: int = 180,
    end_large: float = 0.0,
    end_comm: float = 0.0,
    end_small: float = 0.0,
) -> pd.DataFrame:
    start = datetime(2023, 1, 3)
    rows = []
    for i in range(n_weeks):
        dt = (start + timedelta(days=7 * i)).strftime("%Y-%m-%d")
        # Smooth oscillation between -100k and +100k
        wave = 100000.0 * np.sin(2.0 * np.pi * i / 52.0)
        large_net = end_large if i == n_weeks - 1 else wave
        comm_net = end_comm if i == n_weeks - 1 else -wave * 0.9
        small_net = end_small if i == n_weeks - 1 else -wave * 0.1

        large_long = max(50000.0, 250000.0 + large_net / 2.0)
        large_short = large_long - large_net
        comm_long = max(50000.0, 250000.0 + comm_net / 2.0)
        comm_short = comm_long - comm_net
        small_long = max(10000.0, 50000.0 + small_net / 2.0)
        small_short = small_long - small_net

        rows.append({
            "code": code,
            "symbol": symbol,
            "name": name,
            "group": group,
            "report_date": dt,
            "open_interest": 2000000.0 + i * 1000.0,
            "open_interest_all": 2000000.0 + i * 1000.0,
            "noncomm_positions_long_all": large_long,
            "noncomm_positions_short_all": large_short,
            "noncomm_postions_spread_all": 50000.0,
            "comm_positions_long_all": comm_long,
            "comm_positions_short_all": comm_short,
            "nonrept_positions_long_all": small_long,
            "nonrept_positions_short_all": small_short,
            "large_net": large_net,
            "comm_net": comm_net,
            "small_net": small_net,
        })
    return pd.DataFrame(rows)


class TestCotEngine(unittest.TestCase):
    def test_bullish_contrarian_extreme(self):
        df = _make_synthetic_df(
            code="088691",
            symbol="GC",
            name="Gold",
            group="METALS",
            end_large=-110000.0,
            end_comm=105000.0,
            end_small=-5000.0,
        )
        enriched = ce.compute_contract_metrics(df)
        res = ce.interpret_cot_situation(enriched, ce.CONTRACTS_BY_SYMBOL["GC"])
        self.assertEqual(res["bias"], "bullish")
        self.assertGreaterEqual(res["conviction"], 70)
        self.assertIn("BULLISH", res["verdict"])
        self.assertGreaterEqual(res["metrics"]["comm_cot_3y"], 80.0)
        self.assertLessEqual(res["metrics"]["large_cot_3y"], 25.0)

    def test_bearish_crowded_long_extreme(self):
        df = _make_synthetic_df(
            code="088691",
            symbol="GC",
            name="Gold",
            group="METALS",
            end_large=115000.0,
            end_comm=-105000.0,
            end_small=15000.0,
        )
        enriched = ce.compute_contract_metrics(df)
        res = ce.interpret_cot_situation(enriched, ce.CONTRACTS_BY_SYMBOL["GC"])
        self.assertEqual(res["bias"], "bearish")
        self.assertIn("CROWDED LONG", res["verdict"])
        self.assertGreaterEqual(res["metrics"]["large_cot_3y"], 80.0)

    def test_vix_inverse_volatility_handling(self):
        # Heavily net short VIX -> complacency warning (caution)
        df_comp = _make_synthetic_df(
            code="1170E1",
            symbol="VX",
            name="S&P 500 VIX Futures",
            group="INDICES",
            end_large=-110000.0,
            end_comm=100000.0,
            end_small=10000.0,
        )
        res_comp = ce.interpret_cot_situation(
            ce.compute_contract_metrics(df_comp), ce.CONTRACTS_BY_SYMBOL["VX"]
        )
        self.assertEqual(res_comp["bias"], "caution")
        self.assertIn("COMPLACENCY", res_comp["verdict"])

        # Heavily net long VIX -> fear extreme (contrarian bullish for equities)
        df_fear = _make_synthetic_df(
            code="1170E1",
            symbol="VX",
            name="S&P 500 VIX Futures",
            group="INDICES",
            end_large=110000.0,
            end_comm=-100000.0,
            end_small=-10000.0,
        )
        res_fear = ce.interpret_cot_situation(
            ce.compute_contract_metrics(df_fear), ce.CONTRACTS_BY_SYMBOL["VX"]
        )
        self.assertEqual(res_fear["bias"], "bullish")
        self.assertIn("FEAR", res_fear["verdict"])

    def test_flow_mechanic_classification(self):
        lbl, _ = ce._classify_flow_mechanic(long_chg=1000, short_chg=-12000, net_chg=13000)
        self.assertIn("Broad Bullish", lbl)

        lbl_sc, _ = ce._classify_flow_mechanic(long_chg=-500, short_chg=-10000, net_chg=9500)
        self.assertIn("Short Covering", lbl_sc)

        lbl_liq, _ = ce._classify_flow_mechanic(long_chg=-15000, short_chg=-2000, net_chg=-13000)
        self.assertIn("Long Liquidation", lbl_liq)

    def test_flat_4w_flow_stays_neutral(self):
        # Mid-range 3Y COT (~50%) with a tiny -188 contract 4W drift should stay NEUTRAL
        df = _make_synthetic_df(code="124603", symbol="YM", name="Dow Futures E-Mini", end_large=0.0, end_comm=0.0)
        # Set last 5 rows to almost flat values around 0 (delta = -188 over 4W)
        df.loc[df.index[-5], "large_net"] = 188.0
        df.loc[df.index[-4:], "large_net"] = 0.0
        df.loc[df.index[-5:], "comm_net"] = 0.0
        enriched = ce.compute_contract_metrics(df)
        res = ce.interpret_cot_situation(enriched, ce.CONTRACTS_BY_SYMBOL["YM"])
        self.assertEqual(res["bias"], "neutral")
        self.assertIn("NEUTRAL", res["verdict"])

    def test_payload_and_radar(self):
        df = pd.concat([
            _make_synthetic_df(code="13874A", symbol="ES", name="S&P 500 E-Mini", end_large=110000.0, end_comm=-100000.0),
            _make_synthetic_df(code="088691", symbol="GC", name="Gold", group="METALS", end_large=-110000.0, end_comm=105000.0),
        ], ignore_index=True)

        payload = ce.get_contract_payload("ES", years=1, df_all=df)
        self.assertEqual(payload["weeks"], 52)
        self.assertEqual(payload["contract"]["symbol"], "ES")
        self.assertIn("analysis", payload)

        radar = ce.get_market_radar(df_all=df)
        self.assertEqual(len(radar), 2)
        self.assertGreaterEqual(radar[0]["conviction"], radar[1]["conviction"])

    def test_tff_institutional_alignment_and_basis_trade(self):
        # Synthetic TFF dataset for ZN (Rates) showing classic Basis-Trade split
        start = datetime(2023, 1, 3)
        rows = []
        for i in range(160):
            dt = (start + timedelta(days=7 * i)).strftime("%Y-%m-%d")
            wave = 500000.0 * np.sin(2.0 * np.pi * i / 52.0)
            am = 3000000.0 if i == 159 else 1500000.0 + wave
            lm = -2500000.0 if i == 159 else -1200000.0 - wave
            rows.append({
                "code": "043602",
                "symbol": "ZN",
                "name": "10-Year US Treasury Note",
                "group": "RATES",
                "report_date": dt,
                "open_interest": 6500000.0,
                "open_interest_all": 6500000.0,
                "asset_mgr_positions_long": am + 500000.0,
                "asset_mgr_positions_short": 500000.0,
                "lev_money_positions_long": 500000.0,
                "lev_money_positions_short": 500000.0 - lm,
                "dealer_positions_long_all": 500000.0,
                "dealer_positions_short_all": 1000000.0,
                "asset_mgr_net": am,
                "lev_money_net": lm,
                "dealer_net": -500000.0,
            })
        tff_df = pd.DataFrame(rows)
        enriched = ce.compute_tff_metrics(tff_df)
        inst = ce.interpret_tff_alignment(enriched, ce.CONTRACTS_BY_SYMBOL["ZN"])
        self.assertIsNotNone(inst)
        self.assertIn("Basis-Trade", inst["headline"])
        self.assertGreaterEqual(inst["metrics"]["asset_mgr_cot_3y"], 95.0)
        self.assertLessEqual(inst["metrics"]["lev_money_cot_3y"], 5.0)

    def test_synthesize_combined_verdict(self):
        # Mixed NQ case: Legacy bearish + TFF bullish + retail 99.5% + 1W turning positive
        comb = ce.synthesize_combined_verdict(
            {"bias": "bearish", "metrics": {"small_cot_3y": 99.5, "large_chg_1w": 10124}},
            {"tone": "bullish", "headline": "Asset Managers Adding", "plain_english": "AM adding."},
        )
        self.assertIsNotNone(comb)
        self.assertEqual(comb["bias"], "caution")
        self.assertIn("REAL MONEY BULLISH", comb["label"])
        self.assertIn("crowded retail", comb["summary"])

        # Basis-trade case
        comb_zn = ce.synthesize_combined_verdict(
            {"bias": "bullish", "metrics": {}},
            {"tone": "neutral", "headline": "Classic Treasury Basis-Trade Split", "plain_english": "Basis."},
        )
        self.assertEqual(comb_zn["bias"], "neutral")
        self.assertIn("BASIS-TRADE", comb_zn["label"])

    def test_flask_routes(self):
        client = serve_cot.app.test_client()
        resp = client.get("/health")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.get_json()["status"], "ok")

        resp_c = client.get("/api/contracts")
        self.assertEqual(resp_c.status_code, 200)
        self.assertGreaterEqual(len(resp_c.get_json()["contracts"]), 30)

        resp_html = client.get("/")
        self.assertEqual(resp_html.status_code, 200)
        self.assertIn(b"Combined Verdict (Legacy + TFF)", resp_html.data)
        self.assertIn(b"Market Breadth", resp_html.data)
        self.assertIn(b"Stocks up or down 20% or more in 5 trading days", resp_html.data)
        self.assertIn(b"movers20Canvas", resp_html.data)
        self.assertIn(b"m20SessionSelect", resp_html.data)
        self.assertIn(b"m20ChartModal", resp_html.data)

        resp_tc = client.get("/api/ticker_chart?symbol=SPY&bars=60")
        self.assertEqual(resp_tc.status_code, 200)
        tc_json = resp_tc.get_json()
        self.assertEqual(tc_json["symbol"], "SPY")
        self.assertGreater(len(tc_json["bars"]), 10)

    def test_breadth_evolving_state_interpreter(self):
        import breadth_engine as be

        # Breadth thrust / early recovery (5D surged, >50dma healing from <35% to 46%)
        rows = [
            {"date": "2026-12-01", "ratio_5d": 2.76, "ratio_10d": 1.20, "pct_above_50dma": 46.4,
             "up_25_q": 235, "down_25_q": 500, "up_25_m": 165, "down_25_m": 149,
             "up_13_34d": 702, "down_13_34d": 735, "ext_10x_atr": 6},
        ] * 5 + [
            {"date": "2026-11-23", "ratio_5d": 0.71, "ratio_10d": 0.56, "pct_above_50dma": 36.3,
             "up_25_q": 145, "down_25_q": 703, "up_25_m": 115, "down_25_m": 283,
             "up_13_34d": 546, "down_13_34d": 1015, "ext_10x_atr": 2},
        ] * 6
        interp = be.interpret_breadth_state(rows)
        self.assertEqual(interp["bias"], "bullish")
        self.assertIn("RECOVERY", interp["regime"])
        self.assertEqual(len(interp["evolution"]), 4)

    def test_in_memory_cache_expires_after_ttl(self):
        import time
        from unittest.mock import patch

        old_df = _make_synthetic_df(n_weeks=5)
        new_df = _make_synthetic_df(n_weeks=6)
        orig_mem, orig_ts = ce._DF_MEM, ce._LAST_FETCH_TS
        try:
            ce._DF_MEM = old_df
            ce._LAST_FETCH_TS = time.time() - 10 * 3600.0  # 10 hours old (> 6h TTL)
            with patch.object(ce, "fetch_cftc_history", return_value=new_df) as m_fetch, \
                 patch.object(ce.CACHE_PATH.__class__, "exists", return_value=False), \
                 patch.object(pd.DataFrame, "to_parquet", return_value=None):
                res = ce.load_cot_data(force_refresh=False, max_age_hours=6.0)
            self.assertEqual(m_fetch.call_count, 1)
            self.assertEqual(len(res), 6)
        finally:
            ce._DF_MEM, ce._LAST_FETCH_TS = orig_mem, orig_ts

    def test_breadth_20pct_5d_movers_filters_and_math(self):
        """Verifies Price >= $5, prior 3 sessions >= 100k vol (excluding selected day), and +/-20% 5D math."""
        import tempfile
        from pathlib import Path
        import breadth_engine as be

        dates = pd.bdate_range("2026-12-01", periods=10)
        def _mk_bars(closes, vols):
            return pd.DataFrame(
                {
                    "open": closes,
                    "high": [c * 1.02 for c in closes],
                    "low": [c * 0.98 for c in closes],
                    "close": closes,
                    "volume": vols,
                },
                index=dates,
            )

        with tempfile.TemporaryDirectory() as tmp:
            bdir = Path(tmp) / "bars"
            bdir.mkdir()
            cpath = Path(tmp) / "market_breadth.json"

            _mk_bars([500.0 + i for i in range(10)], [50_000_000] * 10).to_parquet(bdir / "SPY.parquet")
            # UPBIG: day 4 close 10.00 -> day 9 close 13.00 (+30%), prior 3 vols [120k, 150k, 110k], day 9 vol 50k (excluded!)
            up_vols = [200_000] * 6 + [120_000, 150_000, 110_000, 50_000]
            up_cls = [10.0] * 5 + [10.2, 10.5, 11.0, 11.8, 13.0]
            _mk_bars(up_cls, up_vols).to_parquet(bdir / "UPBIG.parquet")

            # DNBIG: day 4 close 20.00 -> day 9 close 15.00 (-25%), prior 3 vols >= 180k
            dn_cls = [20.0] * 5 + [19.5, 18.5, 17.5, 16.0, 15.0]
            _mk_bars(dn_cls, [220_000] * 6 + [200_000, 250_000, 180_000, 300_000]).to_parquet(bdir / "DNBIG.parquet")

            # LOWPX: price < $5 -> excluded
            _mk_bars([3.0] * 9 + [4.5], [300_000] * 10).to_parquet(bdir / "LOWPX.parquet")

            # THINV: one of prior 3 sessions < 100k -> excluded even though avg > 100k
            _mk_bars([10.0] * 9 + [14.0], [500_000] * 6 + [500_000, 90_000, 500_000, 500_000]).to_parquet(bdir / "THINV.parquet")

            # FLAT: valid >=$5 & >=100k prior 3D vol, +5% move -> counted in tracked_count, not in movers
            _mk_bars([10.0] * 9 + [10.5], [300_000] * 10).to_parquet(bdir / "FLAT.parquet")

            res = be.compute_breadth_from_local_bars(
                lookback_days=10,
                movers_20pct_days=5,
                bars_dir=bdir,
                cache_path=cpath,
            )

        sessions = res["movers_20pct"]["sessions"]
        self.assertGreaterEqual(len(sessions), 1)
        last = sessions[-1]
        self.assertEqual(last["date"], str(dates[-1].date()))
        self.assertEqual(last["compare_date"], str(dates[-6].date()))
        self.assertEqual(last["tracked_count"], 3)  # UPBIG, DNBIG, FLAT
        self.assertEqual(last["up_count"], 1)
        self.assertEqual(last["down_count"], 1)
        self.assertEqual(last["up_movers"][0]["symbol"], "UPBIG")
        self.assertEqual(last["up_movers"][0]["gain_5d_pct"], 30.0)
        self.assertEqual(last["up_movers"][0]["prior_3d_min_vol"], 110_000)
        self.assertEqual(last["down_movers"][0]["symbol"], "DNBIG")
        self.assertEqual(last["down_movers"][0]["gain_5d_pct"], -25.0)


if __name__ == "__main__":
    unittest.main()
