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

    def test_noise_suppression_blocks_tiny_nq_signals_and_rate_limits(self):
        book = OrderBookState(resolve_instrument("NQ"))
        eng = MicrostructureEngine(cooldown_sec=8.0, symbol_cooldown_sec=20.0)
        t0 = 200_000_000_000
        events = []

        # 1. Tiny 3-tick / 3-contract sweep -> MUST NOT fire
        book.apply_l2_snapshot(
            bids=[BookLevel(21450.00, 2), BookLevel(21449.75, 2)],
            asks=[BookLevel(21450.25, 2), BookLevel(21450.50, 2)],
            ts_ns=t0,
        )
        for i in range(3):
            events.extend(
                eng.on_trade(
                    book,
                    book.apply_trade(21450.25 + i * 0.25, 1.0, ts_ns=t0 + i * 30_000_000, side="buy"),
                )
            )
        self.assertFalse(any(e.event_type == "SWEEP" for e in events))

        # 2. Tiny 1-contract iceberg reload (cum_fills = 3) -> MUST NOT fire
        eng.on_l2_snapshot(
            book,
            book.apply_l2_snapshot([BookLevel(21450.00, 1)], [BookLevel(21450.25, 2)], ts_ns=t0 + 1_000_000_000),
        )
        for i in range(3):
            events.extend(
                eng.on_trade(book, book.apply_trade(21450.00, 1.0, ts_ns=t0 + 1_100_000_000 + i * 200_000_000, side="sell"))
            )
            eng.on_l2_snapshot(
                book,
                book.apply_l2_snapshot([BookLevel(21450.00, 0.5)], [BookLevel(21450.25, 2)], ts_ns=t0 + 1_150_000_000 + i * 200_000_000),
            )
            eng.on_l2_snapshot(
                book,
                book.apply_l2_snapshot([BookLevel(21450.00, 1.0)], [BookLevel(21450.25, 2)], ts_ns=t0 + 1_180_000_000 + i * 200_000_000),
            )
        self.assertFalse(any(e.event_type == "ICEBERG" for e in events))

        # 3. Tiny 7-contract wall pull (avg_sz = 2) -> MUST NOT fire
        s1 = book.apply_l2_snapshot(
            bids=[BookLevel(21450.00, 2), BookLevel(21449.75, 2)],
            asks=[BookLevel(21450.25, 2), BookLevel(21450.50, 2), BookLevel(21450.75, 2), BookLevel(21451.00, 7)],
            ts_ns=t0 + 5_000_000_000,
        )
        eng.on_l2_snapshot(book, s1)
        s2 = book.apply_l2_snapshot(
            bids=[BookLevel(21450.50, 2), BookLevel(21450.25, 2)],
            asks=[BookLevel(21450.75, 2), BookLevel(21451.00, 0), BookLevel(21451.25, 2)],
            ts_ns=t0 + 8_000_000_000,
        )
        events.extend(eng.on_l2_snapshot(book, s2))
        self.assertFalse(any(e.event_type == "WALL_PULL" for e in events))

        # 4. Real NQ 4-tick sweep with 20 contracts -> MUST fire, then rate-limited 2s later on nearby tick
        sw1 = []
        for i in range(4):
            sw1.extend(
                eng.on_trade(
                    book,
                    book.apply_trade(21451.00 + i * 0.25, 5.0, ts_ns=t0 + 15_000_000_000 + i * 30_000_000, side="buy"),
                )
            )
        self.assertEqual([e.event_type for e in sw1 if e.event_type == "SWEEP"], ["SWEEP"])

        sw2 = []
        for i in range(4):
            sw2.extend(
                eng.on_trade(
                    book,
                    book.apply_trade(21452.50 + i * 0.25, 5.0, ts_ns=t0 + 17_000_000_000 + i * 30_000_000, side="buy"),
                )
            )
        self.assertFalse(any(e.event_type == "SWEEP" for e in sw2))

    def test_delta_extreme_causal_p98_counter_trend_and_cooldown(self):
        book = OrderBookState(resolve_instrument("NQ"))
        eng = MicrostructureEngine(cooldown_sec=0.5, delta_warmup_sec=25, delta_cooldown_sec=300.0)
        t0 = 1_000_000_000_000

        # 26 seconds of small alternating buys/sells (size=2) -> zero DELTA_EXTREME during warmup
        warm_events = []
        for sec in range(26):
            side = "buy" if sec % 2 == 0 else "sell"
            warm_events.extend(
                eng.on_trade(book, book.apply_trade(21450.0, 2.0, ts_ns=t0 + sec * 1_000_000_000, side=side))
            )
        self.assertFalse(any(e.event_type == "DELTA_EXTREME" for e in warm_events))

        # Large aggressive buying burst (+80 contracts) -> bearish counter-trend climax watch
        buy_ev = eng.on_trade(book, book.apply_trade(21451.0, 80.0, ts_ns=t0 + 26_000_000_000, side="buy"))
        de_buy = [e for e in buy_ev if e.event_type == "DELTA_EXTREME"]
        self.assertEqual(len(de_buy), 1)
        self.assertEqual(de_buy[0].bias, "bear")
        self.assertGreaterEqual(de_buy[0].score, 82)
        self.assertTrue(de_buy[0].metrics.get("mean_rev_watch"))
        self.assertGreaterEqual(de_buy[0].metrics["d60"], de_buy[0].metrics["p98"])

        # Another buying burst 10s later -> suppressed by 300s per-direction cooldown
        buy_ev2 = eng.on_trade(book, book.apply_trade(21452.0, 40.0, ts_ns=t0 + 36_000_000_000, side="buy"))
        self.assertFalse(any(e.event_type == "DELTA_EXTREME" for e in buy_ev2))

        # Large aggressive selling burst (-160 contracts) -> bullish counter-trend climax watch (independent cooldown)
        sell_ev = eng.on_trade(book, book.apply_trade(21449.0, 160.0, ts_ns=t0 + 37_000_000_000, side="sell"))
        de_sell = [e for e in sell_ev if e.event_type == "DELTA_EXTREME"]
        self.assertEqual(len(de_sell), 1)
        self.assertEqual(de_sell[0].bias, "bull")
        self.assertTrue(de_sell[0].metrics.get("mean_rev_watch"))

    def test_breakout_same_level_blocks_simultaneous_bull_and_bear(self):
        book = OrderBookState(resolve_instrument("NQ"))
        eng = MicrostructureEngine(cooldown_sec=8.0)
        book.structural_levels = {"PDL": 27972.00}
        t0 = 60_000_000_000
        events = []
        # Quiet baseline below PDL
        for i in range(10):
            events.extend(eng.on_trade(book, book.apply_trade(27971.00, 3.0, ts_ns=t0 + i * 1_500_000_000, side="buy")))
        # Cross upward across PDL
        events.extend(eng.on_trade(book, book.apply_trade(27972.50, 30.0, ts_ns=t0 + 21_000_000_000, side="buy")))
        # Immediately chop back downward across PDL 100ms later
        events.extend(eng.on_trade(book, book.apply_trade(27971.50, 30.0, ts_ns=t0 + 21_100_000_000, side="sell")))
        # Cross upward again 5s later (still inside level break cooldown)
        events.extend(eng.on_trade(book, book.apply_trade(27972.75, 30.0, ts_ns=t0 + 26_000_000_000, side="buy")))
        brks = [e for e in events if e.event_type == "INITIATIVE_BREAKOUT"]
        self.assertEqual(len(brks), 1)
        self.assertEqual(brks[0].bias, "bull")

    def test_tape_regime_strong_and_weak_guard_with_hold_and_expiry(self):
        book = OrderBookState(resolve_instrument("NQ"))
        eng = MicrostructureEngine(cooldown_sec=0.5)
        t0 = 100_000_000_000

        # Quiet balanced baseline -> NEUTRAL
        eng.on_l2_snapshot(
            book,
            book.apply_l2_snapshot(
                [BookLevel(28000.00, 10), BookLevel(27999.75, 10)],
                [BookLevel(28000.25, 10), BookLevel(28000.50, 10)],
                ts_ns=t0,
            ),
        )
        for sec in range(6):
            side = "buy" if sec % 2 == 0 else "sell"
            eng.on_trade(book, book.apply_trade(28000.00, 1.0, ts_ns=t0 + sec * 1_000_000_000, side=side))
        m0 = eng.get_tape_metrics("NQ", book.spec, now_ns=t0 + 5_000_000_000)
        self.assertEqual(m0["tape_regime"], "NEUTRAL")

        # Stacked bids + 20 fast buy prints advancing +1.5 pts -> STRONG TAPE
        eng.on_l2_snapshot(
            book,
            book.apply_l2_snapshot(
                [BookLevel(28000.00, 40), BookLevel(27999.75, 40), BookLevel(27999.50, 40)],
                [BookLevel(28000.25, 5), BookLevel(28000.50, 5), BookLevel(28000.75, 5)],
                ts_ns=t0 + 6_000_000_000,
            ),
        )
        t_burst = t0 + 7_000_000_000
        for i in range(20):
            px = 28000.25 + (i / 19.0) * 1.50
            eng.on_trade(book, book.apply_trade(px, 2.0, ts_ns=t_burst + i * 25_000_000, side="buy"))
        t_end = t_burst + 19 * 25_000_000
        m_strong = eng.get_tape_metrics("NQ", book.spec, now_ns=t_end)
        self.assertEqual(m_strong["tape_regime"], "STRONG")
        self.assertIn("DON'T SHORT", m_strong["tape_regime_label"])

        # Held active 4s later, then decays cleanly to NEUTRAL past 8s hold
        self.assertEqual(eng.get_tape_metrics("NQ", book.spec, now_ns=t_end + 4_000_000_000)["tape_regime"], "STRONG")
        self.assertEqual(eng.get_tape_metrics("NQ", book.spec, now_ns=t_end + 9_000_000_000)["tape_regime"], "NEUTRAL")

        # Reset symbol to verify cleanup and test WEAK TAPE against a fresh quiet baseline
        eng.reset_symbol("NQ")
        t_weak = t0 + 30_000_000_000
        eng.on_l2_snapshot(
            book,
            book.apply_l2_snapshot(
                [BookLevel(28000.00, 10), BookLevel(27999.75, 10)],
                [BookLevel(28000.25, 10), BookLevel(28000.50, 10)],
                ts_ns=t_weak,
            ),
        )
        for sec in range(6):
            side = "buy" if sec % 2 == 0 else "sell"
            eng.on_trade(book, book.apply_trade(28000.00, 1.0, ts_ns=t_weak + sec * 1_000_000_000, side=side))
        t_wb = t_weak + 7_000_000_000
        for _ in range(4):
            eng.on_l2_snapshot(
                book,
                book.apply_l2_snapshot(
                    [BookLevel(28000.00, 4), BookLevel(27999.75, 4), BookLevel(27999.50, 4)],
                    [BookLevel(28000.25, 50), BookLevel(28000.50, 50), BookLevel(28000.75, 50)],
                    ts_ns=t_wb,
                ),
            )
        for i in range(20):
            px = 27999.75 - (i / 19.0) * 1.75
            eng.on_trade(book, book.apply_trade(px, 2.0, ts_ns=t_wb + i * 25_000_000, side="sell"))
        m_weak = eng.get_tape_metrics("NQ", book.spec, now_ns=t_wb + 19 * 25_000_000)
        self.assertEqual(m_weak["tape_regime"], "WEAK")
        self.assertIn("DON'T LONG", m_weak["tape_regime_label"])

    def test_climax_reversal_futures_only_and_10s_flip_window(self):
        # 1. Futures (NQ): buying climax arms watch -> ignores <3s -> fires CLIMAX_REVERSAL on 10s sell flip -> no dupe
        book = OrderBookState(resolve_instrument("NQ"))
        eng = MicrostructureEngine(cooldown_sec=0.5, delta_warmup_sec=25, delta_cooldown_sec=300.0)
        t0 = 1_000_000_000_000
        for sec in range(26):
            side = "buy" if sec % 2 == 0 else "sell"
            eng.on_trade(book, book.apply_trade(21450.0, 2.0, ts_ns=t0 + sec * 1_000_000_000, side=side))

        clx_ev = eng.on_trade(book, book.apply_trade(21455.0, 35.0, ts_ns=t0 + 26_000_000_000, side="buy"))
        self.assertTrue(any(e.event_type == "DELTA_EXTREME" and e.bias == "bear" for e in clx_ev))
        self.assertFalse(any(e.event_type == "CLIMAX_REVERSAL" for e in clx_ev))

        # At +2s (<3s): selling pressure (d60=+10, no opposite climax) does NOT trigger yet
        early_ev = eng.on_trade(book, book.apply_trade(21454.5, 25.0, ts_ns=t0 + 28_000_000_000, side="sell"))
        self.assertFalse(any(e.event_type == "CLIMAX_REVERSAL" for e in early_ev))

        # At +5s (in 3..45s window): d60=-20 (no opposite climax), 10s flow is 39 buy vs 61 sell (39% buy <= 40%)
        rev_ev = eng.on_trade(book, book.apply_trade(21453.5, 30.0, ts_ns=t0 + 31_000_000_000, side="sell"))
        revs = [e for e in rev_ev if e.event_type == "CLIMAX_REVERSAL"]
        self.assertEqual(len(revs), 1)
        self.assertEqual(revs[0].bias, "bear")
        self.assertEqual(revs[0].score, 92.0)
        self.assertTrue(revs[0].metrics.get("futures_only"))

        # Subsequent sell print must NOT duplicate because the watch was consumed
        dup_ev = eng.on_trade(book, book.apply_trade(21453.0, 10.0, ts_ns=t0 + 33_000_000_000, side="sell"))
        self.assertFalse(any(e.event_type == "CLIMAX_REVERSAL" for e in dup_ev))

        # 2. Watch expires silently after 45s with no flip
        eng.reset_symbol("NQ")
        for sec in range(26):
            side = "buy" if sec % 2 == 0 else "sell"
            eng.on_trade(book, book.apply_trade(21450.0, 2.0, ts_ns=t0 + sec * 1_000_000_000, side=side))
        eng.on_trade(book, book.apply_trade(21455.0, 35.0, ts_ns=t0 + 26_000_000_000, side="buy"))
        late_ev = eng.on_trade(book, book.apply_trade(21452.0, 200.0, ts_ns=t0 + 72_000_000_000, side="sell"))
        self.assertFalse(any(e.event_type == "CLIMAX_REVERSAL" for e in late_ev))

        # 3. Equity (NVDA): NEVER arms or emits CLIMAX_REVERSAL even after a huge climax + flip
        eq_book = OrderBookState(resolve_instrument("NVDA"))
        eq_eng = MicrostructureEngine(cooldown_sec=0.5, delta_warmup_sec=25, delta_cooldown_sec=300.0)
        for sec in range(26):
            side = "buy" if sec % 2 == 0 else "sell"
            eq_eng.on_trade(eq_book, eq_book.apply_trade(145.0, 100.0, ts_ns=t0 + sec * 1_000_000_000, side=side))
        eq_clx = eq_eng.on_trade(eq_book, eq_book.apply_trade(146.0, 10000.0, ts_ns=t0 + 26_000_000_000, side="buy"))
        self.assertTrue(any(e.event_type == "DELTA_EXTREME" for e in eq_clx))
        eq_flip = eq_eng.on_trade(eq_book, eq_book.apply_trade(145.5, 25000.0, ts_ns=t0 + 32_000_000_000, side="sell"))
        self.assertFalse(any(e.event_type == "CLIMAX_REVERSAL" for e in eq_flip))


if __name__ == "__main__":
    unittest.main()
