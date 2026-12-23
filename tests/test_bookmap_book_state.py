"""Offline tests for OrderBookState, quantization, aggressor classification, pull/stack & profile."""

import unittest

from bookmap.book_state import OrderBookState, classify_trade_side
from bookmap.config import quantize_price, resolve_instrument
from bookmap.protocol import BookLevel


class TestBookmapBookState(unittest.TestCase):
    def test_quantize_price_and_instrument_routing(self):
        self.assertEqual(quantize_price(21450.13, 0.25), 21450.25)
        self.assertEqual(quantize_price(2680.14, 0.10), 2680.10)
        self.assertEqual(quantize_price(138.504, 0.01), 138.50)

        mnq = resolve_instrument("MNQ")
        self.assertTrue(mnq.is_future)
        self.assertFalse(mnq.is_smart_depth)
        self.assertEqual(mnq.exchange, "CME")
        self.assertEqual(mnq.num_rows, 10)

        nvda = resolve_instrument("NVDA")
        self.assertFalse(nvda.is_future)
        self.assertTrue(nvda.is_smart_depth)
        self.assertEqual(nvda.exchange, "SMART")
        self.assertEqual(nvda.num_rows, 20)

        nvda_isl = resolve_instrument("NVDA", venue_override="ISLAND")
        self.assertFalse(nvda_isl.is_smart_depth)
        self.assertEqual(nvda_isl.exchange, "ISLAND")

        mbt = resolve_instrument("MBT")
        self.assertTrue(mbt.is_future)
        self.assertFalse(mbt.is_smart_depth)
        self.assertEqual(mbt.exchange, "CME")
        self.assertEqual(mbt.min_tick, 5.0)
        self.assertEqual(mbt.price_decimals, 0)
        self.assertEqual(quantize_price(46513, 5.0), 46515.0)

    def test_classify_trade_side_quote_and_lee_ready(self):
        self.assertEqual(classify_trade_side(100.05, 100.00, 100.00, 100.05), "buy")
        self.assertEqual(classify_trade_side(100.00, 100.05, 100.00, 100.05), "sell")
        self.assertEqual(classify_trade_side(100.04, 100.02, 100.00, 100.05), "buy")
        self.assertEqual(classify_trade_side(100.01, 100.04, 100.00, 100.05), "sell")
        # Fallback Lee-Ready when no BBO
        self.assertEqual(classify_trade_side(100.10, 100.00, 0.0, 0.0), "buy")
        self.assertEqual(classify_trade_side(99.90, 100.00, 0.0, 0.0), "sell")

    def test_pull_stack_delta_and_unreported_filtering(self):
        book = OrderBookState(resolve_instrument("MNQ"))
        t0 = 1_000_000_000_000
        book.apply_l2_snapshot(
            bids=[BookLevel(21450.00, 20), BookLevel(21449.75, 15)],
            asks=[BookLevel(21450.25, 18), BookLevel(21450.50, 25)],
            ts_ns=t0,
        )
        snap2 = book.apply_l2_snapshot(
            bids=[BookLevel(21450.00, 50), BookLevel(21449.75, 5)],
            asks=[BookLevel(21450.25, 10), BookLevel(21450.50, 40)],
            ts_ns=t0 + 1_000_000_000,
        )
        self.assertEqual(snap2.pull_stack_bids.get("21450.00"), 30.0)
        self.assertEqual(snap2.pull_stack_bids.get("21449.75"), -10.0)
        self.assertEqual(snap2.pull_stack_asks.get("21450.25"), -8.0)
        self.assertEqual(snap2.pull_stack_asks.get("21450.50"), 15.0)

        # Unreported print must NOT touch CVD, profile, or total volume
        unrep = book.apply_trade(21450.25, 500, ts_ns=t0 + 1_100_000_000, unreported=True)
        self.assertTrue(unrep.unreported)
        self.assertEqual(book.total_volume, 0.0)
        self.assertEqual(book.cvd, 0.0)

        # Normal trades update VWAP, POC, VAH/VAL, CVD, and unfinished business
        book.apply_trade(21450.25, 10, ts_ns=t0 + 1_200_000_000, side="buy")
        book.apply_trade(21450.00, 25, ts_ns=t0 + 1_300_000_000, side="sell")
        book.apply_trade(21450.00, 15, ts_ns=t0 + 1_400_000_000, side="buy")
        prof = book.get_profile_payload()
        self.assertEqual(prof["total_volume"], 50.0)
        self.assertEqual(prof["cvd"], 0.0)
        self.assertEqual(prof["poc"], 21450.00)
        self.assertTrue(prof["unfinished_low"])

    def test_tick_grouping(self):
        book = OrderBookState(resolve_instrument("MNQ"))
        book.apply_l2_snapshot(
            bids=[BookLevel(21450.00, 10), BookLevel(21450.25, 15)],
            asks=[BookLevel(21450.75, 20), BookLevel(21451.00, 25)],
            ts_ns=1_000_000_000,
        )
        grp = book.get_grouped_snapshot(group_ticks=2)
        self.assertEqual(grp["step"], 0.5)
        self.assertEqual(grp["bids"][0][1], 25.0)
        self.assertEqual(grp["asks"][0][1], 45.0)

    def test_rolling_delta_60s_and_equity_whole_half_levels(self):
        book = OrderBookState(resolve_instrument("NVDA"))
        t0 = 10_000_000_000
        book.apply_trade(138.30, 120, ts_ns=t0, side="buy")
        book.apply_trade(138.30, 40, ts_ns=t0 + 1_000_000_000, side="sell")
        book.apply_trade(138.31, 90, ts_ns=t0 + 2_000_000_000, side="sell")
        grp = book.get_grouped_snapshot(group_ticks=1)
        self.assertIn("delta_60s", grp)
        self.assertEqual(grp["delta_60s"].get("138.30"), 80.0)
        self.assertEqual(grp["delta_60s"].get("138.31"), -90.0)
        levels = book.get_all_levels()
        self.assertEqual(levels.get("WHOLE"), 138.0)
        self.assertEqual(levels.get("HALF"), 138.5)

    def test_seed_session_vwap_matches_live_charts_globex_and_avoids_double_count(self):
        import datetime as dt
        from zoneinfo import ZoneInfo
        from live_charts.bar_cache import compute_overlays

        et = ZoneInfo("America/New_York")

        # Futures (NQ): session resets at 18:00 ET
        # Bar 0 at 17:50 ET (prior session, far-away price 29000 must be ignored!)
        # Bars 1..3 at 18:00, 18:05, 18:10 ET (current Globex session)
        t_prev = int(dt.datetime(2026, 12, 21, 17, 50, tzinfo=et).timestamp())
        t_s0 = int(dt.datetime(2026, 12, 21, 18, 0, tzinfo=et).timestamp())
        nq_bars = [
            {"time": t_prev, "open": 29000.0, "high": 29010.0, "low": 28990.0, "close": 29000.0, "volume": 5000.0},
            {"time": t_s0, "open": 28000.0, "high": 28020.0, "low": 27990.0, "close": 28010.0, "volume": 100.0},
            {"time": t_s0 + 300, "open": 28010.0, "high": 28040.0, "low": 28000.0, "close": 28030.0, "volume": 200.0},
            {"time": t_s0 + 600, "open": 28030.0, "high": 28050.0, "low": 28020.0, "close": 28040.0, "volume": 300.0},
        ]
        book_nq = OrderBookState(resolve_instrument("NQ"))
        seeded_nq = book_nq.seed_session_vwap_from_bars(nq_bars)
        self.assertEqual(seeded_nq, 3)
        expected_nq = compute_overlays(nq_bars, is_future=True, tf="5m")["vwap"][-1]["value"]
        self.assertAlmostEqual(book_nq.compute_vwap()["vwap"], expected_nq, delta=0.05)
        self.assertEqual(book_nq.hod, 28050.0)
        self.assertEqual(book_nq.lod, 27990.0)

        # Cutoff excludes the overlapping 18:10 bar (18:10..18:15) so ticks do not double-count
        seeded_cut = book_nq.seed_session_vwap_from_bars(nq_bars, cutoff_ts_s=t_s0 + 700)
        self.assertEqual(seeded_cut, 2)
        expected_cut = compute_overlays(nq_bars[:-1], is_future=True, tf="5m")["vwap"][-1]["value"]
        self.assertAlmostEqual(book_nq.compute_vwap()["vwap"], expected_cut, delta=0.05)

        # Equities (ANT): session resets at 04:00 ET
        t_eq_prev = int(dt.datetime(2026, 12, 22, 3, 55, tzinfo=et).timestamp())
        t_eq0 = int(dt.datetime(2026, 12, 22, 4, 0, tzinfo=et).timestamp())
        eq_bars = [
            {"time": t_eq_prev, "open": 200.0, "high": 201.0, "low": 199.0, "close": 200.0, "volume": 9000.0},
            {"time": t_eq0, "open": 144.0, "high": 145.0, "low": 143.5, "close": 144.5, "volume": 500.0},
            {"time": t_eq0 + 300, "open": 144.5, "high": 146.0, "low": 144.2, "close": 145.5, "volume": 1000.0},
        ]
        book_ant = OrderBookState(resolve_instrument("ANT"))
        seeded_ant = book_ant.seed_session_vwap_from_bars(eq_bars)
        self.assertEqual(seeded_ant, 2)
        expected_ant = compute_overlays(eq_bars, is_future=False, tf="5m")["vwap"][-1]["value"]
        self.assertAlmostEqual(book_ant.compute_vwap()["vwap"], expected_ant, delta=0.05)

    def test_sil_and_si_ibkr_symbol_trading_class_and_exec_mapping(self):
        from types import SimpleNamespace
        from bookmap.config import IBKRConfig, RiskConfig, canonical_symbol_from_ib_contract
        from bookmap.ib_exec_client import IBExecClient

        sil_spec = resolve_instrument("SIL")
        si_spec = resolve_instrument("SI")
        self.assertEqual(sil_spec.ib_query_symbol, "SI")
        self.assertEqual(sil_spec.trading_class, "SIL")
        self.assertEqual(sil_spec.multiplier, 1000.0)
        self.assertEqual(si_spec.ib_query_symbol, "SI")
        self.assertEqual(si_spec.trading_class, "SI")
        self.assertEqual(si_spec.multiplier, 5000.0)

        c_sil = SimpleNamespace(symbol="SI", tradingClass="SIL", secType="FUT", multiplier="1000")
        c_sil_no_tc = SimpleNamespace(symbol="SI", tradingClass="", secType="FUT", multiplier="1000")
        c_si = SimpleNamespace(symbol="SI", tradingClass="SI", secType="FUT", multiplier="5000")
        c_sic = SimpleNamespace(symbol="SIC", tradingClass="SIC", secType="FUT", multiplier="100")

        self.assertEqual(canonical_symbol_from_ib_contract(c_sil), "SIL")
        self.assertEqual(canonical_symbol_from_ib_contract(c_sil_no_tc), "SIL")
        self.assertEqual(canonical_symbol_from_ib_contract(c_si), "SI")
        self.assertEqual(canonical_symbol_from_ib_contract(c_sic), "SIC")

        # IBExecClient position P&L and order symbol must resolve to SIL with 1000 multiplier (NOT 5000)
        exec_cli = IBExecClient(IBKRConfig(), RiskConfig())
        exec_cli.update_market_ref("SIL", 42.00)
        pos = exec_cli._build_position_state(c_sil, 2, 41000.0)  # avgCost = 41.00 * 1000
        self.assertEqual(pos.symbol, "SIL")
        self.assertAlmostEqual(pos.avg_cost, 41.00, places=4)
        self.assertAlmostEqual(pos.unrealized_pnl, 2000.0, places=2)  # (42 - 41) * 2 * 1000

        fake_trade = SimpleNamespace(
            contract=c_sil,
            order=SimpleNamespace(orderId=7, permId=77, parentId=0, action="SELL", orderType="LMT", totalQuantity=2, lmtPrice=43.0, auxPrice=None, tif="GTC", ocaGroup="", algoStrategy="Off", transmit=True, clientId=301),
            orderStatus=SimpleNamespace(status="Submitted", filled=0, avgFillPrice=0.0),
        )
        ost = exec_cli._trade_to_state(fake_trade)
        self.assertEqual(ost.symbol, "SIL")


if __name__ == "__main__":
    unittest.main()
