"""Offline tests for all 9 microstructure detectors in bookmap/detectors.py."""

import unittest

from bookmap.book_state import OrderBookState
from bookmap.config import resolve_instrument
from bookmap.detectors import MicrostructureEngine, compute_ofi
from bookmap.protocol import BookLevel


class TestBookmapDetectors(unittest.TestCase):
    def test_ofi_formula_direction(self):
        prev_b = [(100.0, 10.0), (99.75, 10.0)]
        prev_a = [(100.25, 10.0), (100.50, 10.0)]
        # Bid thickens and ask thins -> strictly positive OFI
        curr_b = [(100.0, 25.0), (99.75, 15.0)]
        curr_a = [(100.25, 5.0), (100.50, 10.0)]
        self.assertGreater(compute_ofi(prev_b, prev_a, curr_b, curr_a), 0.0)
        # Opposite -> strictly negative OFI
        self.assertLess(compute_ofi(curr_b, curr_a, prev_b, prev_a), 0.0)

    def test_sweep_and_unfinished_business(self):
        book = OrderBookState(resolve_instrument("MNQ"))
        eng = MicrostructureEngine(cooldown_sec=0.5)
        t0 = 10_000_000_000
        book.apply_l2_snapshot(
            bids=[BookLevel(21450.00, 15)],
            asks=[BookLevel(21450.25, 15)],
            ts_ns=t0,
        )
        events = []
        for i in range(4):
            tr = book.apply_trade(21450.25 + i * 0.25, 20, ts_ns=t0 + i * 40_000_000, side="buy")
            events.extend(eng.on_trade(book, tr))
        # Also print sell at HOD to trigger unfinished business
        tr_sell = book.apply_trade(21451.00, 10, ts_ns=t0 + 200_000_000, side="sell")
        events.extend(eng.on_trade(book, tr_sell))
        types = {e.event_type for e in events}
        self.assertIn("SWEEP", types)
        self.assertIn("UNFINISHED_BUSINESS", types)

    def test_absorption_and_stacked_imbalance(self):
        book = OrderBookState(resolve_instrument("MNQ"))
        eng = MicrostructureEngine(cooldown_sec=0.5)
        t0 = 20_000_000_000
        book.apply_l2_snapshot(
            bids=[BookLevel(21450.00, 100), BookLevel(21449.75, 20)],
            asks=[BookLevel(21450.25, 20)],
            ts_ns=t0,
        )
        # Seed baseline levels
        events = []
        for p in (21450.25, 21450.50, 21450.75):
            events.extend(eng.on_trade(book, book.apply_trade(p, 5, ts_ns=t0 + 1_000_000, side="buy")))
        # Heavy sell hitting 21450.00 while bid holds
        events.extend(eng.on_trade(book, book.apply_trade(21450.00, 60, ts_ns=t0 + 2_000_000, side="sell")))
        # Stacked diagonal buy imbalance >= 3:1 across 3 ticks
        for idx, p in enumerate((21451.00, 21451.25, 21451.50)):
            events.extend(eng.on_trade(book, book.apply_trade(p, 40, ts_ns=t0 + 3_000_000 + idx * 1000, side="buy")))
        types = {e.event_type for e in events}
        self.assertIn("ABSORPTION", types)
        self.assertIn("IMBALANCE", types)

    def test_wall_pull_spoofing(self):
        book = OrderBookState(resolve_instrument("MNQ"))
        eng = MicrostructureEngine(cooldown_sec=0.5)
        t0 = 30_000_000_000
        # Huge ask wall at 21451.00 (3 ticks away from ask)
        s1 = book.apply_l2_snapshot(
            bids=[BookLevel(21450.00, 10), BookLevel(21449.75, 10)],
            asks=[
                BookLevel(21450.25, 10),
                BookLevel(21450.50, 10),
                BookLevel(21450.75, 10),
                BookLevel(21451.00, 180),
            ],
            ts_ns=t0,
        )
        eng.on_l2_snapshot(book, s1)
        # 3 seconds later price moves closer and wall is pulled with 0 fills
        s2 = book.apply_l2_snapshot(
            bids=[BookLevel(21450.50, 10), BookLevel(21450.25, 10)],
            asks=[BookLevel(21450.75, 10), BookLevel(21451.00, 5), BookLevel(21451.25, 10)],
            ts_ns=t0 + 3_000_000_000,
        )
        events = eng.on_l2_snapshot(book, s2)
        self.assertTrue(any(e.event_type == "WALL_PULL" and e.bias == "bull" for e in events))

    def test_probabilistic_iceberg_reload(self):
        book = OrderBookState(resolve_instrument("MNQ"))
        eng = MicrostructureEngine(cooldown_sec=0.5)
        t0 = 40_000_000_000
        # Initial displayed bid 20 @ 21450.00
        eng.on_l2_snapshot(
            book,
            book.apply_l2_snapshot([BookLevel(21450.00, 20)], [BookLevel(21450.25, 20)], ts_ns=t0),
        )
        events = []
        for i in range(3):
            events.extend(eng.on_trade(book, book.apply_trade(21450.00, 20, ts_ns=t0 + i * 500_000_000, side="sell")))
            eng.on_l2_snapshot(
                book,
                book.apply_l2_snapshot([BookLevel(21450.00, 8)], [BookLevel(21450.25, 20)], ts_ns=t0 + i * 500_000_000 + 100_000),
            )
            eng.on_l2_snapshot(
                book,
                book.apply_l2_snapshot([BookLevel(21450.00, 20)], [BookLevel(21450.25, 20)], ts_ns=t0 + i * 500_000_000 + 200_000),
            )
        events.extend(eng.on_trade(book, book.apply_trade(21450.00, 10, ts_ns=t0 + 2_000_000_000, side="sell")))
        ice = [e for e in events if e.event_type == "ICEBERG"]
        self.assertTrue(len(ice) >= 1)
        self.assertTrue(ice[0].metrics.get("probabilistic"))

    def test_exhaustion_divergence(self):
        book = OrderBookState(resolve_instrument("MNQ"))
        eng = MicrostructureEngine(cooldown_sec=0.5)
        t0 = 50_000_000_000
        events = []
        # Early push: heavy buy vol (150) reaching 21450.50 (t0..t0+11.2s)
        for i in range(15):
            events.extend(eng.on_trade(book, book.apply_trade(21450.00 + (i % 3) * 0.25, 10, ts_ns=t0 + i * 800_000_000, side="buy")))
        # Late push: new high (21451.50) on much lower buy vol (30) (t0+26s..t0+28.5s)
        for i in range(6):
            events.extend(eng.on_trade(book, book.apply_trade(21451.25 + (i % 2) * 0.25, 5, ts_ns=t0 + 26_000_000_000 + i * 500_000_000, side="buy")))
        types = {e.event_type for e in events}
        self.assertIn("EXHAUSTION", types)

    def test_initiative_breakout_and_trapped_traders(self):
        book = OrderBookState(resolve_instrument("MNQ"))
        eng = MicrostructureEngine(cooldown_sec=0.5)
        book.structural_levels = {"PDH": 21451.00}
        t0 = 60_000_000_000
        events = []
        # Quiet baseline below PDH (10 trades x 4 vol)
        for i in range(10):
            events.extend(eng.on_trade(book, book.apply_trade(21450.00 + (i % 3) * 0.25, 4, ts_ns=t0 + i * 1_500_000_000, side="buy")))
        # High-volume initiative breakout crossing PDH = 21451.00
        events.extend(eng.on_trade(book, book.apply_trade(21451.25, 35, ts_ns=t0 + 21_000_000_000, side="buy")))
        # Snap back inside PDH -> trapped longs
        events.extend(eng.on_trade(book, book.apply_trade(21450.50, 20, ts_ns=t0 + 23_000_000_000, side="sell")))
        types = {e.event_type for e in events}
        self.assertIn("INITIATIVE_BREAKOUT", types)
        self.assertIn("TRAPPED_TRADERS", types)

    def test_reset_symbol_purges_events_and_preserves_others(self):
        eng = MicrostructureEngine(cooldown_sec=1.0)
        mnq_book = OrderBookState(resolve_instrument("MNQ"))
        nvda_book = OrderBookState(resolve_instrument("NVDA"))
        mnq_ev = eng._emit(mnq_book, "ABSORPTION", 21450.0, 85, "bull", "mnq test", 1_000_000_000)
        nvda_ev = eng._emit(nvda_book, "ABSORPTION", 140.0, 85, "bear", "nvda test", 1_000_000_000)
        self.assertIsNotNone(mnq_ev)
        self.assertIsNotNone(nvda_ev)
        self.assertEqual(len(eng.get_recent_events("MNQ")), 1)
        self.assertEqual(len(eng.get_recent_events("NVDA")), 1)

        eng.reset_symbol("MNQ")
        self.assertEqual(len(eng.get_recent_events("MNQ")), 0)
        self.assertEqual(len(eng.get_recent_events("NVDA")), 1)
        self.assertTrue(all(e.symbol != "MNQ" for e in eng.events))
        self.assertTrue(all(k[0] != "MNQ" for k in eng._cooldowns))

    def test_block_print_tape_surge_and_metrics(self):
        book = OrderBookState(resolve_instrument("NQ"))
        eng = MicrostructureEngine(cooldown_sec=0.2)
        t0 = 100_000_000_000
        events = []
        # Build quiet 10-second baseline (~1 print/sec)
        for sec in range(10):
            events.extend(
                eng.on_trade(book, book.apply_trade(21450.00, 1.0, ts_ns=t0 + sec * 1_000_000_000, side="buy"))
            )
        # Institutional block print on NQ (threshold=10)
        events.extend(
            eng.on_trade(book, book.apply_trade(21450.25, 18.0, ts_ns=t0 + 10_100_000_000, side="buy"))
        )
        # Sudden burst of 12 buy prints within 1s -> TAPE_SURGE
        for i in range(12):
            events.extend(
                eng.on_trade(
                    book,
                    book.apply_trade(21450.50, 2.0, ts_ns=t0 + 11_000_000_000 + i * 50_000_000, side="buy"),
                )
            )
        types = {e.event_type for e in events}
        self.assertIn("BLOCK_PRINT", types)
        self.assertIn("TAPE_SURGE", types)
        metrics = eng.get_tape_metrics("NQ", book.spec)
        self.assertGreaterEqual(metrics["prints_per_sec"], 12.0)
        self.assertGreaterEqual(metrics["speed_z"], 3.0)
        self.assertEqual(metrics["block_threshold"], 10.0)


if __name__ == "__main__":
    unittest.main()
