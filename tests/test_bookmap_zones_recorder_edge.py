"""Regression tests for Zone Entry alerts, streaming Parquet recorder, and edge analyzer."""

import json
from pathlib import Path
import tempfile
import time
import unittest

import pyarrow.parquet as pq

import analyze_bookmap_edge as abe
from bookmap.book_state import OrderBookState
from bookmap.config import default_stop_points, resolve_instrument
from bookmap.protocol import BookLevel, DetectorEvent
from bookmap.recorder import SessionRecorder
from bookmap.zones import ZoneReactionTracker


class TestZoneEntryAndAlertHistory(unittest.TestCase):
    def _make_book(self, px: float, bid_sz: float = 10.0, ask_sz: float = 10.0) -> OrderBookState:
        spec = resolve_instrument("MNQ")
        book = OrderBookState(spec)
        book.apply_l2_snapshot(
            bids=[BookLevel(px - 0.25, bid_sz), BookLevel(px - 0.50, bid_sz)],
            asks=[BookLevel(px + 0.25, ask_sz), BookLevel(px + 0.50, ask_sz)],
            ts_ns=1_000_000_000,
            source="test",
            record_history=False,
        )
        book.apply_trade(px, 1.0, ts_ns=1_000_000_000, side="buy", source="test")
        return book

    def test_zone_entry_hysteresis_reaction_and_clear(self):
        tracker = ZoneReactionTracker(window_sec=45.0, cooldown_sec=20.0, entry_cooldown_sec=30.0)
        zone = {
            "id": "z_test",
            "label": "Test Demand",
            "kind": "custom",
            "low": 20000.0,
            "high": 20002.0,
            "tol_ticks": 4,  # 1.0 pt -> effective [19999, 20003]
            "enabled": True,
            "alert": True,
        }
        t0 = 100_000_000_000

        # 1. Start far outside -> no alert
        book = self._make_book(20010.0)
        _, evs = tracker.evaluate(book, [zone], {}, [], t0)
        self.assertEqual(evs, [])
        self.assertEqual(tracker.get_alert_history("MNQ"), [])

        # 2. Enter zone -> emits exactly 1 ZONE_ENTRY
        book = self._make_book(20001.0)
        _, evs = tracker.evaluate(book, [zone], {}, [], t0 + 1_000_000_000)
        self.assertEqual([e.event_type for e in evs], ["ZONE_ENTRY"])
        self.assertEqual(evs[0].metrics["zone_kind"], "custom")
        self.assertEqual(len(tracker.get_alert_history("MNQ")), 1)

        # 3. Staying inside -> does NOT spam ZONE_ENTRY
        _, evs2 = tracker.evaluate(book, [zone], {}, [], t0 + 2_000_000_000)
        self.assertEqual([e for e in evs2 if e.event_type == "ZONE_ENTRY"], [])

        # 4. Trigger bullish defense inside zone -> emits ZONE_REACTION and records in history
        bull_sig = DetectorEvent(
            id="sig1",
            ts_ns=t0 + 2_500_000_000,
            symbol="MNQ",
            event_type="ABSORPTION",
            price=20001.0,
            score=90,
            bias="bull",
            level_context="Test Demand",
            summary="Absorb test",
        )
        _, evs3 = tracker.evaluate(book, [zone], {"ofi_z": 1.2}, [bull_sig], t0 + 3_000_000_000)
        self.assertEqual([e.event_type for e in evs3], ["ZONE_REACTION"])
        self.assertEqual(evs3[0].bias, "bull")
        self.assertEqual(evs3[0].metrics["zone_kind"], "custom")
        self.assertEqual(len(tracker.get_alert_history("MNQ")), 2)

        # 5. Exit far outside (resets hysteresis even past NEAR band)
        far_book = self._make_book(20020.0)
        _, evs_far = tracker.evaluate(far_book, [zone], {}, [], t0 + 5_000_000_000)
        self.assertEqual(evs_far, [])

        # 6. Re-enter after only 10s -> blocked by entry cooldown
        _, evs_cd = tracker.evaluate(book, [zone], {}, [], t0 + 11_000_000_000)
        self.assertEqual([e for e in evs_cd if e.event_type == "ZONE_ENTRY"], [])

        # 7. Exit again & re-enter past 30s cooldown -> emits new ZONE_ENTRY
        tracker.evaluate(far_book, [zone], {}, [], t0 + 35_000_000_000)
        _, evs_re = tracker.evaluate(book, [zone], {}, [], t0 + 36_000_000_000)
        self.assertEqual([e.event_type for e in evs_re], ["ZONE_ENTRY"])
        self.assertEqual(len(tracker.get_alert_history("MNQ")), 3)

        # 8. Clear history
        tracker.clear_alert_history("MNQ")
        self.assertEqual(tracker.get_alert_history("MNQ"), [])


class TestStreamingParquetRecorderAndEdgeAnalyzer(unittest.TestCase):
    def test_streaming_parquet_multiple_flushes_and_meta(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir)
            rec = SessionRecorder(out_dir=out, flush_every=10)
            spec = resolve_instrument("MNQ")
            book = OrderBookState(spec)
            tag = "20261221_120000"
            meta = {
                "mode": "test",
                "active_symbol": "MNQ",
                "zones_by_symbol": {"MNQ": [{"id": "z1", "label": "VWAP", "kind": "custom", "low": 20000.0, "high": 20002.0, "tol_ticks": 4, "enabled": True, "alert": True}]},
                "levels_by_symbol": {"MNQ": {"PDH": 20050.0}},
            }
            rec.start(session_tag=tag, metadata=meta)

            t0 = 1_700_000_000_000_000_000
            for i in range(35):
                ts = t0 + i * 1_000_000_000
                px = 20001.0 + (i * 0.25 if i > 10 else 0.0)
                snap = book.apply_l2_snapshot(
                    bids=[BookLevel(px - 0.25, 12.0), BookLevel(px - 0.50, 15.0)],
                    asks=[BookLevel(px + 0.25, 10.0), BookLevel(px + 0.50, 14.0)],
                    ts_ns=ts,
                    source="ibkr",
                    record_history=False,
                )
                rec.record_l2(snap)
                tr = book.apply_trade(px, 2.0, ts_ns=ts + 100_000_000, side="buy", source="ibkr")
                rec.record_trade(tr)
                if i % 7 == 0:
                    rec.record_event(DetectorEvent(
                        id=f"e{i}",
                        ts_ns=ts + 200_000_000,
                        symbol="MNQ",
                        event_type="SWEEP",
                        price=px,
                        score=85,
                        bias="bull",
                        level_context="VWAP",
                        summary="Test sweep",
                        metrics={"levels": 3},
                    ))
            rec.stop()

            l2_p = out / f"MNQ_{tag}_l2.parquet"
            tr_p = out / f"MNQ_{tag}_trades.parquet"
            ev_p = out / f"MNQ_{tag}_events.parquet"
            meta_p = out / f"{tag}_meta.json"
            self.assertTrue(l2_p.exists())
            self.assertTrue(tr_p.exists())
            self.assertTrue(ev_p.exists())
            self.assertTrue(meta_p.exists())

            self.assertEqual(pq.read_table(l2_p).num_rows, 35)
            self.assertEqual(pq.read_table(tr_p).num_rows, 35)
            self.assertEqual(pq.read_table(ev_p).num_rows, 5)
            self.assertEqual(rec.status()["l2_written"], 35)
            self.assertEqual(rec.status()["trades_written"], 35)
            self.assertEqual(rec.status()["events_written"], 5)
            self.assertEqual(json.loads(meta_p.read_text(encoding="utf-8"))["levels_by_symbol"]["MNQ"]["PDH"], 20050.0)

            # End-to-end zero-lookahead replay + edge evaluation
            sessions = abe.discover_sessions(out, symbol_filter="MNQ")
            self.assertEqual(len(sessions), 1)
            self.assertTrue(sessions[0]["is_real"])
            self.assertFalse(sessions[0]["is_synthetic"])

            rep = abe.replay_session(
                l2_path=l2_p,
                trades_path=tr_p,
                meta_path=meta_p,
                symbol="MNQ",
                horizons_sec=(5, 10, 100),  # 100s extends past session end -> must be skipped
            )
            self.assertEqual(rep["l2_rows"], 35)
            self.assertEqual(rep["trade_rows"], 35)
            self.assertGreaterEqual(rep["duration_sec"], 34.0)
            self.assertTrue(any(e["event_type"] == "ZONE_ENTRY" for e in rep["events"]))

            res = abe.evaluate_outcomes([rep], horizons_sec=(5, 10, 100))
            self.assertGreaterEqual(res["total_zone_entries"], 1)
            # Zero lookahead: no horizon=100 rows may exist
            self.assertFalse(any(r["horizon_sec"] == 100 for r in res["zone_entry_baseline"]))
            self.assertTrue(any(r["horizon_sec"] == 10 for r in res["zone_entry_baseline"]))

            md = abe.format_markdown_report(res)
            self.assertIn("Bookmap Order-Flow & Zone Reaction Edge Report", md)
            self.assertIn("Unconditional Zone-Entry Baseline", md)


class TestCausalTrendLabPivotZones(unittest.TestCase):
    def _build_5m_df(self) -> "pd.DataFrame":
        import pandas as pd

        # Construct clear zig-zag 5m bars so TrendLab confirms unmistakable pivots:
        #   bars 0..24  : warmup climb & drop -> Swing High around bar 18 (~20040), confirmed before session_start
        #   bars 25..34 : move to Swing Low around bar 30 (~19960), confirmed BEFORE session_start (bar 34 closes at 12:55)
        #   bars 35..44 : climb to Swing High around bar 39 (~20050), confirmed MID-session
        #   bars 45..54 : drop to Swing Low around bar 50 (~19950), confirmed AFTER session_end
        closes = (
            [20000.0 + i * 2.0 for i in range(18)]          # 0..17 rising to 20034
            + [20040.0, 20030.0, 20010.0, 19995.0, 19985.0, 19975.0, 19970.0]  # 18..24 down (confirms H@18)
            + [19968.0, 19965.0, 19962.0, 19960.0, 19958.0, 19955.0]           # 25..30 down to 19955
            + [19970.0, 19985.0, 20000.0, 20010.0]                              # 31..34 up (confirms L@30)
            + [20020.0, 20030.0, 20038.0, 20045.0, 20052.0]                     # 35..39 up to 20052
            + [20035.0, 20018.0, 20002.0, 19990.0, 19980.0]                     # 40..44 down (confirms H@39)
            + [19970.0, 19962.0, 19955.0, 19950.0, 19945.0, 19940.0]            # 45..50 down to 19940
            + [19955.0, 19972.0, 19990.0, 20010.0, 20025.0]                     # 51..55 up (confirms L@50 after session!)
        )
        idx = pd.date_range("2026-12-21 10:00:00", periods=len(closes), freq="5min", tz="UTC")
        rows = []
        for c in closes:
            rows.append({"open": c - 1.0, "high": c + 3.0, "low": c - 3.0, "close": c, "volume": 1000.0})
        return pd.DataFrame(rows, index=idx)

    def test_causality_freshness_and_edge_replay_with_pivots(self):
        import pandas as pd
        from bookmap.pivot_zones import build_causal_trendlab_pivot_zones

        df5 = self._build_5m_df()
        spec = resolve_instrument("MNQ")

        # session spans bar 35 open (12:55 UTC) to bar 46 close (13:55 UTC)
        sess_start_ns = int(df5.index[35].as_unit("ns").value)
        sess_end_ns = int((df5.index[46] + pd.Timedelta(minutes=5)).as_unit("ns").value)

        pre_active, pending, counts = build_causal_trendlab_pivot_zones(
            symbol="MNQ",
            spec=spec,
            session_start_ns=sess_start_ns,
            session_end_ns=sess_end_ns,
            pivot_tfs=("5m",),
            theta=1.0,
            dfs_by_tf={"5m": df5},
        )
        self.assertGreater(counts["5m"], 0)
        # Strict causality: EVERY returned zone has available_ts_ns <= session_end_ns
        for z in pre_active:
            self.assertLessEqual(z["available_ts_ns"], sess_start_ns)
        for z in pending:
            self.assertGreater(z["available_ts_ns"], sess_start_ns)
            self.assertLessEqual(z["available_ts_ns"], sess_end_ns)
        # No pivot near 19940 (bar 50, post-session) may leak into pre_active or pending!
        all_mids = [z["mid"] for z in pre_active + pending]
        self.assertFalse(any(m < 19945.0 for m in all_mids), f"Post-session pivot leaked: {all_mids}")
        # Mid-session H@39 (~20055) should appear in pending
        self.assertTrue(any(z["pivot_side"] == "HIGH" and z["mid"] > 20045.0 for z in pending), f"Expected pending H@39 in {pending}")

        # Freshness check: H@18 (~20043) was untouched until bar 39 -> pre_active H@18 is FRESH
        h18 = [z for z in pre_active if z["pivot_side"] == "HIGH" and z["mid"] >= 20035.0]
        self.assertTrue(h18 and h18[0]["pivot_freshness"] == "FRESH")

        # Mark H@18 as TESTED by pushing an earlier bar (bar 28) right through it
        df_tested = df5.copy()
        df_tested.iloc[28, df_tested.columns.get_loc("high")] = h18[0]["mid"] + 1.0
        pre_t, _, _ = build_causal_trendlab_pivot_zones(
            symbol="MNQ",
            spec=spec,
            session_start_ns=sess_start_ns,
            session_end_ns=sess_end_ns,
            pivot_tfs=("5m",),
            theta=1.0,
            dfs_by_tf={"5m": df_tested},
        )
        h18_t = [z for z in pre_t if z["pivot_side"] == "HIGH" and abs(z["mid"] - h18[0]["mid"]) <= 1.0]
        self.assertTrue(h18_t and h18_t[0]["pivot_freshness"] == "TESTED")
        self.assertGreaterEqual(h18_t[0]["prior_touches"], 1)

        # End-to-end replay hitting pre-active pivot H@18 inside a recorded Parquet session
        target_px = h18[0]["mid"]
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir)
            rec = SessionRecorder(out_dir=out, flush_every=10)
            tag = "20261221_125500"
            rec.start(session_tag=tag, metadata={"mode": "ibkr", "active_symbol": "MNQ", "zones_by_symbol": {"MNQ": []}})
            book = OrderBookState(spec)
            for i in range(40):
                ts = sess_start_ns + i * 2_000_000_000
                px = target_px - 10.0 + i * 0.5  # walks cleanly across target_px
                snap = book.apply_l2_snapshot(
                    bids=[BookLevel(px - 0.25, 10.0)],
                    asks=[BookLevel(px + 0.25, 10.0)],
                    ts_ns=ts,
                    source="ibkr",
                    record_history=False,
                )
                rec.record_l2(snap)
                tr = book.apply_trade(px, 2.0, ts_ns=ts + 100_000_000, side="buy", source="ibkr")
                rec.record_trade(tr)
            rec.stop()

            rep = abe.replay_session(
                l2_path=out / f"MNQ_{tag}_l2.parquet",
                trades_path=out / f"MNQ_{tag}_trades.parquet",
                meta_path=out / f"{tag}_meta.json",
                symbol="MNQ",
                horizons_sec=(5, 10),
                pivot_tfs=("5m",),
                dfs_by_tf={"5m": df5},
            )
            self.assertGreater(rep["pivot_zones_by_tf"]["5m"], 0)
            self.assertTrue(any(e["event_type"] == "ZONE_ENTRY" and e["pivot_tf"] == "5m" for e in rep["events"]))
            res = abe.evaluate_outcomes([rep], horizons_sec=(5, 10))
            self.assertGreaterEqual(res["total_pivot_entries"], 1)
            self.assertTrue(any(r["pivot_bucket"] == "TF:5m" for r in res["pivot_zone_baseline"]))
            md = abe.format_markdown_report(res)
            self.assertIn("TrendLab Swing Pivot Coverage", md)
            self.assertIn("TrendLab Pivot Zone-Entry Baseline", md)

    def test_build_auto_zones_higher_tf_trendlab_pivots_and_toggle(self):
        import pandas as pd
        from bookmap.zones import ZoneStore, build_auto_zones

        def _make_bars(freq: str, end_ts: str, n: int = 60, base: float = 21000.0):
            idx = pd.date_range(end=end_ts, periods=n, freq=freq, tz="UTC")
            out = []
            for i, ts in enumerate(idx):
                # Clear zig-zag waves so TrendLab confirms multiple highs and lows
                wave = (i % 10)
                c = base + (wave * 20.0 if wave <= 5 else (10 - wave) * 20.0) + (i * 0.5)
                out.append({
                    "time": int(ts.timestamp()),
                    "open": c - 4.0,
                    "high": c + 12.0,
                    "low": c - 12.0,
                    "close": c,
                    "volume": 5000.0,
                })
            return out

        bars_1h = _make_bars("1h", "2026-12-20 12:00:00", n=60, base=21000.0)
        bars_1d = _make_bars("1D", "2026-12-20 00:00:00", n=60, base=21000.0)
        spec = resolve_instrument("NQ")

        zones_on = build_auto_zones(
            "NQ",
            spec,
            {
                "show_daily_mas": False,
                "show_hourly_mas": False,
                "show_drendel_gaps": False,
                "show_trendlab_pivots": True,
                "zone_tol_ticks": 4,
            },
            bars_1h=bars_1h,
            bars_1d=bars_1d,
            ref_price=21060.0,
        )
        p1h = [z for z in zones_on if z.get("kind") == "pivot_1h"]
        p1d = [z for z in zones_on if z.get("kind") == "pivot_1D"]
        p5m = [z for z in zones_on if z.get("kind") == "pivot_5m"]
        self.assertGreater(len(p1h), 0)
        self.assertGreater(len(p1d), 0)
        self.assertEqual(len(p5m), 0)
        self.assertLessEqual(len(p1h), 6)
        self.assertLessEqual(len(p1d), 6)
        import re
        for z in p1h + p1d:
            self.assertLessEqual(int(z.get("prior_touches", 0)), 2)
            self.assertTrue(z.get("pivot_date"))
            self.assertRegex(z["label"], r"\b\d{2}/\d{2}\b")

        zones_off = build_auto_zones(
            "NQ",
            spec,
            {
                "show_daily_mas": False,
                "show_hourly_mas": False,
                "show_drendel_gaps": False,
                "show_trendlab_pivots": False,
                "zone_tol_ticks": 4,
            },
            bars_1h=bars_1h,
            bars_1d=bars_1d,
            ref_price=21060.0,
        )
        self.assertEqual([z for z in zones_off if str(z.get("kind", "")).startswith("pivot_")], [])

        with tempfile.TemporaryDirectory() as tmpdir:
            zp = Path(tmpdir) / "zones.json"
            store = ZoneStore(path=zp)
            self.assertTrue(store.get_settings("NQ")["show_trendlab_pivots"])
            self.assertTrue(store.get_settings("NQ")["show_4h_mas"])
            self.assertTrue(store.get_settings("NQ")["show_intraday_mas"])
            store.update_settings("NQ", show_trendlab_pivots=False, show_4h_mas=False, show_intraday_mas=False)
            store2 = ZoneStore(path=zp)
            self.assertFalse(store2.get_settings("NQ")["show_trendlab_pivots"])
            self.assertFalse(store2.get_settings("NQ")["show_4h_mas"])
            self.assertFalse(store2.get_settings("NQ")["show_intraday_mas"])

        # 1H, 4H & Intraday (5m/15m) MA auto-zones (EMA10/EMA20/SMA50) & toggles
        h1_h4_on = build_auto_zones(
            "NQ",
            spec,
            {
                "show_daily_mas": False,
                "show_hourly_mas": True,
                "show_4h_mas": True,
                "show_intraday_mas": False,
                "show_drendel_gaps": False,
                "show_trendlab_pivots": False,
                "zone_tol_ticks": 4,
            },
            bars_1h=_make_bars("1h", "2026-12-20 12:00:00", n=120, base=21000.0),
            ref_price=21060.0,
        )
        h1_labels = {z["label"] for z in h1_h4_on if z.get("kind") == "hourly_ma"}
        self.assertIn("1H EMA10", h1_labels)
        self.assertIn("1H EMA20", h1_labels)
        self.assertNotIn("1H EMA8", h1_labels)
        self.assertNotIn("1H EMA21", h1_labels)
        h4_labels = {z["label"] for z in h1_h4_on if z.get("kind") == "h4_ma"}
        self.assertIn("4H EMA10", h4_labels)
        self.assertIn("4H EMA20", h4_labels)
        self.assertNotIn("4H EMA21", h4_labels)

        bars_5m = _make_bars("5min", "2026-12-20 12:00:00", n=80, base=21000.0)
        intra_on = build_auto_zones(
            "NQ",
            spec,
            {
                "show_daily_mas": False,
                "show_hourly_mas": False,
                "show_4h_mas": False,
                "show_intraday_mas": True,
                "show_drendel_gaps": False,
                "show_trendlab_pivots": False,
                "zone_tol_ticks": 4,
            },
            bars_5m=bars_5m,
            ref_price=21060.0,
        )
        intra_labels = {z["label"] for z in intra_on if z.get("kind") == "intraday_ma"}
        self.assertIn("5m EMA20", intra_labels)
        self.assertIn("15m EMA20", intra_labels)

        # Verify parquet fallback with integer `time` column loads cleanly (pandas Series vs DatetimeIndex)
        from bookmap import zones as bm_zones
        with tempfile.TemporaryDirectory() as cdir:
            cp = Path(cdir)
            pd.DataFrame(bars_5m).to_parquet(cp / "TESTPARQ_5m.parquet", index=False)
            pd.DataFrame(_make_bars("1D", "2026-12-20 00:00:00", n=40, base=100.0)).to_parquet(cp / "TESTPARQ_1D.parquet", index=False)
            orig_cache = bm_zones.CACHE_DIR
            bm_zones.CACHE_DIR = cp
            try:
                self.assertEqual(len(bm_zones._load_5m_df_safe("TESTPARQ")), 80)
                self.assertEqual(len(bm_zones._load_daily_df_safe("TESTPARQ")), 40)
            finally:
                bm_zones.CACHE_DIR = orig_cache

        h4_off = build_auto_zones(
            "NQ",
            spec,
            {
                "show_daily_mas": False,
                "show_hourly_mas": False,
                "show_4h_mas": False,
                "show_intraday_mas": False,
                "show_drendel_gaps": False,
                "show_trendlab_pivots": False,
                "zone_tol_ticks": 4,
            },
            bars_1h=_make_bars("1h", "2026-12-20 12:00:00", n=120, base=21000.0),
            bars_5m=bars_5m,
            ref_price=21060.0,
        )
        self.assertEqual([z for z in h4_off if z.get("kind") in ("h4_ma", "intraday_ma")], [])

    def test_ibkr_2152_is_info_and_record_start_pins_open_tabs(self):
        from bookmap.ib_data_client import IBDataClient
        from bookmap.config import IBKRConfig
        import serve_bookmap

        client = IBDataClient(IBKRConfig())
        client._on_ib_error(1, 2152, "Exchanges - Depth: NASDAQ; ARCA; IEX; ...", None)
        diags = client.diagnostics
        self.assertTrue(len(diags) >= 1)
        last = diags[-1]
        self.assertEqual(last["code"], 2152)
        self.assertEqual(last["level"], "info")

        # Test multi-tab record_start pinning up to max_depth_slots
        import asyncio
        rt = serve_bookmap.runtime
        orig_clients = dict(rt.ws_clients)
        orig_rec = list(rt.recorded_symbols)
        orig_pin = rt.ib_data.slots.pinned_symbols()
        orig_en = rt.recorder.enabled
        try:
            rt.ws_clients = {
                "c1": {"symbol": "NQ"},
                "c2": {"symbol": "ANT"},
                "c3": {"symbol": "NVDA"},
                "c4": {"symbol": "ES"},
            }
            req = serve_bookmap.ReplayControlRequest(action="record_start", symbol="NQ")
            with tempfile.TemporaryDirectory() as tmpdir:
                orig_out = rt.recorder.out_dir
                rt.recorder.out_dir = Path(tmpdir)
                try:
                    asyncio.run(serve_bookmap.api_replay_control(req))
                    self.assertEqual(len(rt.recorded_symbols), rt.ib_data.slots.max_depth_slots)
                    self.assertEqual(rt.recorded_symbols[0], "NQ")
                    self.assertEqual(set(rt.ib_data.slots.pinned_symbols()), set(rt.recorded_symbols))
                finally:
                    rt.recorder.stop()
                    rt.recorder.out_dir = orig_out
        finally:
            rt.ws_clients = orig_clients
            rt.recorded_symbols = orig_rec
            rt.ib_data.slots.set_pinned(orig_pin)
            if not orig_en and rt.recorder.enabled:
                rt.recorder.stop()

    def test_weak_passive_book_skew_does_not_fire_zone_reaction_but_trapped_and_delta_do(self):
        tracker = ZoneReactionTracker(window_sec=45.0, cooldown_sec=20.0, entry_cooldown_sec=30.0)
        zone = {
            "id": "z_nq",
            "label": "TL 1h LL (F)",
            "kind": "pivot_1h",
            "low": 27972.0,
            "high": 27973.0,
            "tol_ticks": 4,
            "enabled": True,
            "alert": True,
        }
        spec = resolve_instrument("NQ")
        book = OrderBookState(spec)
        book.apply_l2_snapshot(
            bids=[BookLevel(27972.25, 2.0)],
            asks=[BookLevel(27972.75, 11.0)],
            ts_ns=1_000_000_000,
            source="test",
            record_history=False,
        )
        # Simulate thin passive book skew (-9) with minimal traded volume (1 contract)
        book._ps_ask_sum[int(round(27972.75 / 0.25))] = 9.0
        book.apply_trade(27972.5, 1.0, ts_ns=1_000_000_000, side="buy", source="test")
        tracker.record_trade("NQ", 27972.5, "buy", 1.0, 100_000_000_000)

        rx, evs = tracker.evaluate(book, [zone], {}, [], 100_000_000_000)
        self.assertEqual(rx[0]["verdict"], "TESTING")
        self.assertEqual([e for e in evs if e.event_type == "ZONE_REACTION"], [])

        # TRAPPED_TRADERS inside zone -> fires strong ZONE_REACTION (score 88)
        trapped = DetectorEvent(
            id="t1",
            ts_ns=101_000_000_000,
            symbol="NQ",
            event_type="TRAPPED_TRADERS",
            price=27972.5,
            score=84,
            bias="bull",
            level_context="TL 1h LL (F)",
            summary="Trapped shorts",
        )
        rx2, evs2 = tracker.evaluate(book, [zone], {}, [trapped], 102_000_000_000)
        zr2 = [e for e in evs2 if e.event_type == "ZONE_REACTION"]
        self.assertEqual(len(zr2), 1)
        self.assertEqual(zr2[0].score, 88)
        self.assertEqual(zr2[0].bias, "bull")

        # DELTA_EXTREME inside zone (past cooldown) -> fires strong ZONE_REACTION (score 88)
        dex = DetectorEvent(
            id="d1",
            ts_ns=125_000_000_000,
            symbol="NQ",
            event_type="DELTA_EXTREME",
            price=27972.5,
            score=90,
            bias="bear",
            level_context="TL 1h LL (F)",
            summary="Buy climax",
        )
        _, evs3 = tracker.evaluate(book, [zone], {}, [dex], 126_000_000_000)
        zr3 = [e for e in evs3 if e.event_type == "ZONE_REACTION"]
        self.assertEqual(len(zr3), 1)
        self.assertEqual(zr3[0].score, 88)
        self.assertEqual(zr3[0].bias, "bear")

    def test_zone_book_thin_warning_blocks_false_defense(self):
        tracker = ZoneReactionTracker(window_sec=45.0, cooldown_sec=20.0, entry_cooldown_sec=30.0)
        zone = {
            "id": "z_sup",
            "label": "Support 28000",
            "kind": "custom",
            "low": 27999.0,
            "high": 28001.0,
            "tol_ticks": 4,
            "enabled": True,
            "alert": True,
        }
        # First see price ABOVE the zone so approach_dir = +1 (support test, buyers must defend)
        above_book = OrderBookState(resolve_instrument("MNQ"))
        above_book.apply_l2_snapshot(
            bids=[BookLevel(28004.75, 10.0), BookLevel(28004.50, 10.0)],
            asks=[BookLevel(28005.25, 10.0), BookLevel(28005.50, 10.0)],
            ts_ns=10_000_000_000,
            source="test",
            record_history=False,
        )
        above_book.apply_trade(28005.0, 1.0, ts_ns=10_000_000_000, side="buy", source="test")
        tracker.evaluate(above_book, [zone], {}, [], 10_000_000_000)

        # Enter zone with THIN defending bids vs heavy asks: bid=5+5=10, ask=25+25=50 -> imb3 = -40/60 = -0.667
        thin_book = OrderBookState(resolve_instrument("MNQ"))
        thin_book.apply_l2_snapshot(
            bids=[BookLevel(27999.75, 5.0), BookLevel(27999.50, 5.0)],
            asks=[BookLevel(28000.25, 25.0), BookLevel(28000.50, 25.0)],
            ts_ns=15_000_000_000,
            source="test",
            record_history=False,
        )
        thin_book.apply_trade(28000.0, 1.0, ts_ns=15_000_000_000, side="sell", source="test")
        abs_bull = DetectorEvent(
            id="a1",
            ts_ns=15_000_000_000,
            symbol="MNQ",
            event_type="ABSORPTION",
            price=28000.0,
            score=88,
            bias="bull",
            level_context="Support 28000",
            summary="Buy absorption",
        )
        rx, evs = tracker.evaluate(thin_book, [zone], {}, [abs_bull], 16_000_000_000)
        self.assertEqual(len(rx), 1)
        self.assertTrue(rx[0]["book_thin"])
        self.assertLessEqual(rx[0]["defending_imb3"], -0.15)
        self.assertEqual(rx[0]["approach_dir"], 1)
        self.assertEqual(rx[0]["verdict"], "BOOK THIN · DON'T FADE")
        self.assertEqual(rx[0]["bias"], "neutral")
        # Must NOT emit a false DEFENDED (BULL) ZONE_REACTION when defending book is thin
        self.assertEqual([e for e in evs if e.event_type == "ZONE_REACTION"], [])

        # Confirm NQ/MNQ/NNQ default stop preset bumped to 25.0 pts
        for sym in ("NQ", "MNQ", "NNQ"):
            self.assertEqual(default_stop_points(resolve_instrument(sym)), 25.0)


if __name__ == "__main__":
    unittest.main()
