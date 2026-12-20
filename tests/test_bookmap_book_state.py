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


if __name__ == "__main__":
    unittest.main()
