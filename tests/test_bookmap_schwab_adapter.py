"""Offline tests for Schwab/TOS Streamer parsers, FeedRouter hybrid routing & 3-slot LRU manager."""

import unittest

from bookmap.config import resolve_instrument
from bookmap.ib_data_client import SubscriptionSlotManager
from bookmap.schwab_data_client import (
    FeedRouter,
    parse_book_message,
    parse_levelone_message,
    parse_timesale_message,
)


class TestBookmapSchwabAndLRU(unittest.TestCase):
    def test_schwab_book_timesale_levelone_parsers(self):
        book_msg = {
            "service": "NASDAQ_BOOK",
            "timestamp": 1730000000000,
            "content": [
                {
                    "key": "NVDA",
                    "1": 1730000000100,
                    "2": [{"0": 138.49, "1": 400, "2": 4}, {"0": 138.48, "1": 900, "2": 7}],
                    "3": [{"0": 138.51, "1": 600, "2": 5}, {"0": 138.50, "1": 300, "2": 2}],
                }
            ],
        }
        parsed = parse_book_message(book_msg)
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0]["symbol"], "NVDA")
        self.assertEqual(parsed[0]["bids"][0].price, 138.49)
        self.assertEqual(parsed[0]["asks"][0].price, 138.50)

        ts_msg = {
            "service": "TIMESALE_EQUITY",
            "content": [{"key": "NVDA", "1": 1730000000200, "2": 138.50, "3": 150}],
        }
        ticks = parse_timesale_message(ts_msg)
        self.assertEqual(len(ticks), 1)
        self.assertEqual(ticks[0].price, 138.50)
        self.assertEqual(ticks[0].size, 150.0)
        self.assertEqual(ticks[0].source, "schwab")

        l1_msg = {
            "service": "LEVELONE_EQUITIES",
            "content": [{"key": "AAPL", "1": 246.10, "2": 246.12, "3": 246.11, "8": 123456}],
        }
        quotes = parse_levelone_message(l1_msg)
        self.assertEqual(quotes[0]["bid"], 246.10)
        self.assertEqual(quotes[0]["last"], 246.11)

    def test_hybrid_feed_router_exec_always_ibkr(self):
        eq = resolve_instrument("NVDA")
        fut = resolve_instrument("MNQ")
        self.assertEqual(FeedRouter.select_data_source(eq, "auto_hybrid", True, True), "schwab")
        self.assertEqual(FeedRouter.select_data_source(fut, "auto_hybrid", True, True), "ibkr")
        self.assertEqual(FeedRouter.select_data_source(eq, "ibkr_only", True, True), "ibkr")
        self.assertEqual(FeedRouter.select_data_source(eq, "auto_hybrid", True, False), "ibkr")
        self.assertEqual(FeedRouter.select_data_source(eq, "auto_hybrid", False, False), "replay")
        # Exec ALWAYS routes to IBKR when connected, else Sim (NEVER Schwab)
        self.assertEqual(FeedRouter.select_exec_target(True), "ibkr")
        self.assertEqual(FeedRouter.select_exec_target(False), "sim")

    def test_slot_manager_lru_and_cooldown(self):
        mgr = SubscriptionSlotManager(max_depth_slots=3, max_tbt_slots=5, cooldown_sec=15.0)
        self.assertEqual(mgr.acquire("MNQ", 1, now=0.0)[:2], (True, []))
        self.assertEqual(mgr.acquire("ES", 1, now=1.0)[:2], (True, []))
        self.assertEqual(mgr.acquire("GC", 1, now=2.0)[:2], (True, []))
        # Warm hit refreshes MNQ so ES becomes oldest LRU
        self.assertEqual(mgr.acquire("MNQ", 1, now=3.0), (False, [], "warm_hit"))
        # 4th symbol evicts ES
        is_new, evicted, _ = mgr.acquire("NVDA", 1, now=4.0)
        self.assertTrue(is_new)
        self.assertEqual(evicted, ["ES"])
        # Re-subscribing ES within 15s flags cooldown wait
        _, _, msg = mgr.acquire("ES", 1, now=10.0)
        self.assertTrue(msg.startswith("cooldown_wait:"))


if __name__ == "__main__":
    unittest.main()
