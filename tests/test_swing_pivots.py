#!/usr/bin/env python3
"""tests/test_swing_pivots.py — Regression & parity tests for SwingPivots (DCLadderKernelV7 + SwingLab)."""
from __future__ import annotations

import math
import unittest

import numpy as np
import pandas as pd

import swing_pivots as sp
import trendlab


def _make_ohlcv(
    opens: list[float],
    highs: list[float],
    lows: list[float],
    closes: list[float],
    start: str = "2026-01-02",
    freq: str = "B",
) -> pd.DataFrame:
    n = len(closes)
    idx = pd.date_range(start, periods=n, freq=freq)
    return pd.DataFrame(
        {
            "open": np.asarray(opens, dtype=float),
            "high": np.asarray(highs, dtype=float),
            "low": np.asarray(lows, dtype=float),
            "close": np.asarray(closes, dtype=float),
            "volume": np.full(n, 1_000_000.0, dtype=float),
        },
        index=idx,
    )


def _make_synthetic_wave_df(n: int = 260, seed: int = 123) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2025-01-02", periods=n, freq="B")
    o = np.empty(n, dtype=float)
    h = np.empty(n, dtype=float)
    l = np.empty(n, dtype=float)
    c = np.empty(n, dtype=float)

    px = 100.0
    for i in range(n):
        wave = 0.012 * math.sin(i / 7.5) + rng.normal(0.0, 0.016)
        o_i = px
        c_i = max(5.0, px * math.exp(wave))
        wick_up = abs(rng.normal(0.0, 0.008)) * max(o_i, c_i)
        wick_dn = abs(rng.normal(0.0, 0.008)) * min(o_i, c_i)
        h_i = max(o_i, c_i) + wick_up
        l_i = max(1.0, min(o_i, c_i) - wick_dn)
        o[i], h[i], l[i], c[i] = o_i, h_i, l_i, c_i
        px = c_i

    return pd.DataFrame(
        {"open": o, "high": h, "low": l, "close": c, "volume": np.full(n, 1_000_000.0)},
        index=idx,
    )


class TestSwingPivots(unittest.TestCase):
    def test_atr_wilder_pine_parity(self):
        """ta.atr(14): NaN on 0..12, SMA seed at bar 13, Wilder RMA thereafter."""
        df = _make_synthetic_wave_df(n=40, seed=7)
        h = df["high"].to_numpy()
        l = df["low"].to_numpy()
        c = df["close"].to_numpy()
        atr = sp.atr_wilder(h, l, c, length=14)

        self.assertTrue(np.isnan(atr[:13]).all())
        tr0 = h[0] - l[0]
        trs = [tr0] + [
            max(h[i] - l[i], abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1])) for i in range(1, 40)
        ]
        self.assertAlmostEqual(atr[13], sum(trs[:14]) / 14.0, places=10)
        expected_14 = atr[13] + (1.0 / 14.0) * (trs[14] - atr[13])
        self.assertAlmostEqual(atr[14], expected_14, places=10)

        # Length 1 edge case and short frame
        atr1 = sp.atr_wilder(h[:5], l[:5], c[:5], length=1)
        np.testing.assert_allclose(atr1, np.array(trs[:5]))
        short = sp.atr_wilder(h[:10], l[:10], c[:10], length=14)
        self.assertTrue(np.isnan(short).all())

    def test_bootstrap_and_structural_confirm_eqtol_guard(self):
        """No pivots during NaN ATR; struct_confirm enforces low < low[1] - eq_tol."""
        # Bars 0..2: ATR(3)=1.0, theta=1.1 -> th=1.1, range=1.0 -> stays idle in both modes.
        # Bar 3: breaks up to 12.0 -> confirms LOW at bar 2 in both modes, DIR_UP (ext_p=12.0).
        # Bar 4: extends to 14.5 (low=12.7, 14.5-12.7=1.8 < th=1.93) -> stays DIR_UP in both.
        # Bar 5: low=12.5 clears 14.5-12.5=2.0 >= th=1.984, but fails ll1 (12.5 >= 12.7-0.25=12.45).
        o = [10.0, 10.0, 10.0, 10.6, 12.1, 14.3]
        h = [10.5, 10.5, 10.5, 12.0, 14.5, 14.3]
        l = [9.5, 9.5, 9.5, 10.6, 12.7, 12.5]
        c = [10.0, 10.0, 10.0, 11.9, 14.4, 12.6]
        df = _make_ohlcv(o, h, l, c)

        res_gated = sp.detect_swing_pivots(
            df, theta=1.1, atr_length=3, eq_tol=0.25, struct_confirm=True
        )
        self.assertEqual(res_gated.dev_swing_dir[0], sp.DIR_IDLE)
        self.assertEqual(res_gated.dev_swing_dir[1], sp.DIR_IDLE)
        self.assertEqual(len(res_gated.confirmed_pivots), 1)
        self.assertFalse(res_gated.confirmed_pivots[0].is_high)
        self.assertEqual(res_gated.dev_swing_dir[5], sp.DIR_UP)

        # With struct_confirm=False: bar 5 confirms HIGH at bar 4 (14.5) and flips down
        res_ungated = sp.detect_swing_pivots(
            df, theta=1.1, atr_length=3, eq_tol=0.25, struct_confirm=False
        )
        self.assertEqual(len(res_ungated.confirmed_pivots), 2)
        p1 = res_ungated.confirmed_pivots[1]
        self.assertTrue(p1.is_high)
        self.assertEqual(p1.bar, 4)
        self.assertEqual(p1.conf_bar, 5)
        self.assertAlmostEqual(p1.price, 14.5)

        # Adding bar 6 with low=12.0 < 12.5 - 0.25 confirms bar-4 HIGH under struct_confirm=True
        df2 = _make_ohlcv(
            o + [12.6], h + [12.7], l + [12.0], c + [12.1]
        )
        res_gated2 = sp.detect_swing_pivots(
            df2, theta=1.1, atr_length=3, eq_tol=0.25, struct_confirm=True
        )
        self.assertEqual(len(res_gated2.confirmed_pivots), 2)
        self.assertTrue(res_gated2.confirmed_pivots[1].is_high)
        self.assertEqual(res_gated2.confirmed_pivots[1].bar, 4)
        self.assertEqual(res_gated2.confirmed_pivots[1].conf_bar, 6)
        self.assertEqual(res_gated2.dev_swing_dir[6], sp.DIR_DOWN)

    def test_developing_swing_and_strict_extreme_tracking(self):
        """Developing extreme uses strict > / < (ties keep earlier bar) and flips on confirm."""
        o = [10.0, 10.0, 10.0, 9.5, 11.0, 12.0, 11.8, 10.5]
        h = [10.5, 10.5, 10.5, 10.0, 12.5, 14.0, 14.0, 12.0]  # tie at bar 5 & 6 (14.0)
        l = [9.5, 9.5, 9.5, 9.0, 10.8, 11.8, 11.9, 10.0]
        c = [10.0, 10.0, 10.0, 9.8, 12.0, 13.5, 12.5, 10.2]
        df = _make_ohlcv(o, h, l, c)
        res = sp.detect_swing_pivots(df, theta=1.0, atr_length=3, eq_tol_atr=0.05)

        # Bar 4 breaks up from dnE=9.0 (bar 3), confirms LOW at bar 3, sets DIR_UP at bar 4 (high=12.5)
        self.assertEqual(res.dev_swing_dir[4], sp.DIR_UP)
        self.assertAlmostEqual(res.dev_pivot_price[4], 12.5)
        self.assertEqual(res.dev_pivot_bar[4], 4)

        # Bar 5 extends high to 14.0 -> dev_extended=True, dev_pivot_bar=5
        self.assertTrue(res.dev_extended[5])
        self.assertEqual(res.dev_pivot_bar[5], 5)
        self.assertAlmostEqual(res.dev_pivot_price[5], 14.0)

        # Bar 6 ties high=14.0 -> strict > fails -> dev_extended=False, bar stays 5
        self.assertFalse(res.dev_extended[6])
        self.assertEqual(res.dev_pivot_bar[6], 5)

        # Bar 7 drops to low=10.0 -> confirms HIGH at bar 5 (not bar 6!), flips DIR_DOWN
        self.assertEqual(res.pivot_confirmed[7], 1)
        self.assertEqual(res.confirmed_pivots[-1].bar, 5)
        self.assertEqual(res.confirmed_pivots[-1].conf_bar, 7)
        self.assertEqual(res.dev_swing_dir[7], sp.DIR_DOWN)
        self.assertAlmostEqual(res.dev_pivot_price[7], 10.0)
        self.assertEqual(res.dev_pivot_bar[7], 7)

        dev_at_6 = res.developing_pivot_at(6)
        self.assertEqual(dev_at_6.direction, sp.DIR_UP)
        self.assertEqual(dev_at_6.bar, 5)
        self.assertTrue(dev_at_6.is_high)
        self.assertEqual(dev_at_6.swing_direction, "up")
        self.assertEqual(dev_at_6.bars_since_extreme, 1)

    def test_outside_bar_intrabar_order_and_child_override(self):
        """order_from_child, body fallback (including doji), and child_df override."""
        self.assertEqual(sp.order_from_child([10, 12, 11], [9, 8, 7]), 1)   # high at 1, low at 2
        self.assertEqual(sp.order_from_child([10, 11, 12], [9, 7, 8]), -1)  # low at 1, high at 2
        self.assertEqual(sp.order_from_child([12, 10], [7, 9]), 0)          # same child bar
        self.assertEqual(sp.order_from_child([], []), 0)
        self.assertEqual(sp.order_from_child([10, 11], [9]), 0)
        self.assertEqual(sp.order_from_child([10, math.nan], [9, 8]), 0)

        # Body heuristic check including exact doji
        self.assertTrue(sp.resolve_hi_first(sp.DIR_UP, 10.0, 9.0, 0))    # red -> high first
        self.assertFalse(sp.resolve_hi_first(sp.DIR_UP, 9.0, 10.0, 0))   # green -> low first
        self.assertFalse(sp.resolve_hi_first(sp.DIR_UP, 10.0, 10.0, 0))  # doji in DIR_UP -> False
        self.assertTrue(sp.resolve_hi_first(sp.DIR_DOWN, 10.0, 10.0, 0)) # doji in DIR_DOWN -> True

        # Setup: in DIR_UP after confirming low at bar 3, bar 4 is a GREEN outside bar
        # making a new high (14.0) AND dropping below bar 3 low to 9.0.
        # Body guess (green -> low first) refuses to confirm high on bar 4;
        # measured child_df showing high first DOES confirm high at 14.0 on bar 4.
        idx = pd.date_range("2026-02-02", periods=5, freq="D")
        df = pd.DataFrame(
            {
                "open": [10.0, 10.0, 10.0, 10.0, 9.5],
                "high": [10.5, 10.5, 10.5, 12.0, 14.5],
                "low": [9.5, 9.5, 9.5, 9.6, 8.0],
                "close": [10.0, 10.0, 10.0, 11.8, 13.5],  # bar 4 closes UP (green)
                "volume": [1e6] * 5,
            },
            index=idx,
        )
        # First verify bar 3 puts engine in DIR_UP
        res_guess = sp.detect_swing_pivots(df, theta=1.0, atr_length=3, eq_tol_atr=0.05)
        self.assertEqual(res_guess.dev_swing_dir[3], sp.DIR_UP)
        # Green outside bar 4 with body guess -> stays DIR_UP at 14.5
        self.assertEqual(res_guess.dev_swing_dir[4], sp.DIR_UP)
        self.assertAlmostEqual(res_guess.dev_pivot_price[4], 14.5)

        # Child bars on day 4: first child bar makes high=14.5, second child bar makes low=8.0
        child_idx = pd.to_datetime(["2026-02-06 09:30", "2026-02-06 10:30"])
        child_df = pd.DataFrame(
            {
                "open": [12.0, 13.0],
                "high": [14.5, 13.5],
                "low": [11.5, 8.0],
                "close": [13.0, 13.5],
            },
            index=child_idx,
        )
        res_measured = sp.detect_swing_pivots(
            df, theta=1.0, atr_length=3, eq_tol_atr=0.05, child_df=child_df
        )
        self.assertEqual(res_measured.hi_first_used[4], 1)
        self.assertEqual(res_measured.pivot_confirmed[4], 1)
        self.assertEqual(res_measured.confirmed_pivots[-1].bar, 4)
        self.assertAlmostEqual(res_measured.confirmed_pivots[-1].price, 14.5)
        self.assertEqual(res_measured.dev_swing_dir[4], sp.DIR_DOWN)
        self.assertAlmostEqual(res_measured.dev_pivot_price[4], 8.0)

    def test_pivot_tags_including_eqh_eql(self):
        """Tagging produces H, L, HH, HL, LH, LL, EQH, EQL with eq_tol boundary."""
        pb = sp.PivotBook(n_tiers=1)
        eq_tol = 0.25
        pb._push(0, 100.0, 1, 2, True, 99.5, eq_tol)    # H
        pb._push(0, 90.0, 3, 4, False, 90.5, eq_tol)    # L
        pb._push(0, 105.0, 5, 6, True, 104.0, eq_tol)   # HH
        pb._push(0, 95.0, 7, 8, False, 95.5, eq_tol)    # HL
        pb._push(0, 105.2, 9, 10, True, 104.5, eq_tol)  # EQH (|105.2 - 105.0| <= 0.25)
        pb._push(0, 94.8, 11, 12, False, 95.2, eq_tol)  # EQL (|94.8 - 95.0| <= 0.25)
        pb._push(0, 102.0, 13, 14, True, 101.0, eq_tol) # LH
        pb._push(0, 88.0, 15, 16, False, 89.0, eq_tol)  # LL

        tags = [sp.tag_name(pb.pivot_at(0, pb.cnt[0] - 1 - k)[4]) for k in range(pb.cnt[0])]
        self.assertEqual(tags, ["H", "L", "HH", "HL", "EQH", "EQL", "LH", "LL"])

    def test_zero_lookahead_prefix_causality(self):
        """Truncating at any bar t matches full run's confirmed pivots <= t and developing state at t."""
        df = _make_synthetic_wave_df(n=220, seed=31)
        det = sp.SwingPivots(tf="1D", sw_min_bars=1)
        full = det.detect(df)
        self.assertGreater(len(full.confirmed_pivots), 8)

        # Include confirmation bars, active upswing/downswing bars, and bootstrap bars
        cuts = sorted(
            set(
                [5, 13, 14, 25, 50, 100, 150, 219]
                + [p.conf_bar for p in full.confirmed_pivots[:6]]
                + [max(0, p.conf_bar - 1) for p in full.confirmed_pivots[:4]]
            )
        )
        for t in cuts:
            trunc = det.detect(df.iloc[: t + 1].copy())
            exp_pivs = [p for p in full.confirmed_pivots if p.conf_bar <= t]
            self.assertEqual(trunc.confirmed_pivots, exp_pivs, f"Confirmed mismatch at t={t}")

            dev_trunc = trunc.developing_pivot
            dev_full = full.developing_pivot_at(t)
            self.assertEqual(dev_trunc.direction, dev_full.direction, f"Dev dir mismatch at t={t}")
            self.assertEqual(dev_trunc.bar, dev_full.bar, f"Dev bar mismatch at t={t}")
            if math.isnan(dev_full.price):
                self.assertTrue(math.isnan(dev_trunc.price))
            else:
                self.assertAlmostEqual(dev_trunc.price, dev_full.price)

    def test_multitier_pivotbook_and_ring_buffer(self):
        """Multi-tier chain/chain_span/bit_get and ring wraparound."""
        muls = sp.chain([2.0, 2.4])
        self.assertEqual(muls, [1.0, 2.0, 4.8])
        spans = sp.chain_span([3.0, 4.0, 4.0])
        self.assertEqual(spans, [1, 3, 12, 48])
        self.assertTrue(sp.bit_get(0b101, 0))
        self.assertFalse(sp.bit_get(0b101, 1))
        self.assertTrue(sp.bit_get(0b101, 2))

        df = _make_synthetic_wave_df(n=240, seed=99)
        atr = sp.atr_wilder(df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy(), 14)
        pb = sp.PivotBook(n_tiers=3, cap_per_tier=8)
        for i in range(len(df)):
            pb.pivot_tick(
                bar_index=i,
                open_=float(df["open"].iloc[i]),
                high=float(df["high"].iloc[i]),
                low=float(df["low"].iloc[i]),
                close=float(df["close"].iloc[i]),
                prev_high=float(df["high"].iloc[i - 1]) if i > 0 else None,
                prev_low=float(df["low"].iloc[i - 1]) if i > 0 else None,
                theta0_atr=0.8,
                atr=float(atr[i]),
                eq_tol=0.05,
                tier_mul=muls,
            )
        self.assertGreaterEqual(pb.cnt[0], pb.cnt[1])
        self.assertGreaterEqual(pb.cnt[1], pb.cnt[2])
        self.assertGreater(pb.cnt[0], 8)  # forces ring wraparound
        rec = pb.copy_recent(tier=0, n=8, include_dev=True)
        self.assertEqual(len(rec), 9 if pb.dir[0] != sp.DIR_IDLE else 8)
        self.assertEqual(rec[-1][4], sp.TAG_DEV)

    def test_sideways_book_pivot_cut_and_shapes(self):
        """SidewaysBook tracks inside bars within eq_tol, cuts at pivot confirmation, and fits shapes."""
        swb = sp.SidewaysBook(n_tiers=1, cap_per_tier=16)
        # Bar 0: mother bar [90, 100]
        # Bar 1, 2: inside bars -> run of 2
        # Bar 3: inside bar AND pivot confirms (conf_mask=1) -> closes [1,2], opens fresh run at bar 3
        # Bar 4: outside bar -> closes bar-3 run (length 1)
        bars = [
            (100.0, 90.0, 0),
            (99.0, 91.0, 0),
            (98.0, 92.0, 0),
            (97.5, 92.5, 1),
            (102.0, 88.0, 0),
        ]
        for i, (hi, lo, cm) in enumerate(bars):
            ph = bars[i - 1][0] if i > 0 else None
            pl = bars[i - 1][1] if i > 0 else None
            swb.sideways_tick(i, hi, lo, ph, pl, min_bars=1, eq_tol=0.05, conf_mask=cm)

        self.assertEqual(swb.cnt[0], 2)
        newest = swb.sideways_at(0, 0)
        older = swb.sideways_at(0, 1)
        self.assertEqual(older[:2], (1, 2))
        self.assertEqual(older[4], 2)
        self.assertEqual(newest[:2], (3, 3))
        self.assertEqual(newest[4], 1)

        # Edge fitting & shape classification
        h_sym = np.array([100.0, 99.0, 98.0])
        l_sym = np.array([90.0, 91.0, 92.0])
        ty0, ty1 = sp.fit_edge(h_sym, l_sym, 2, 3, True, 1.0)
        by0, by1 = sp.fit_edge(h_sym, l_sym, 2, 3, False, 1.0)
        self.assertAlmostEqual(ty0, 100.0)
        self.assertAlmostEqual(ty1, 98.0)
        self.assertAlmostEqual(by0, 90.0)
        self.assertAlmostEqual(by1, 92.0)
        self.assertEqual(sp.classify_sideways_shape(ty0, ty1, by0, by1), "SYM TRI")
        self.assertEqual(sp.classify_sideways_shape(100.0, 100.0, 90.0, 92.0), "ASC TRI")
        self.assertEqual(sp.classify_sideways_shape(100.0, 98.0, 90.0, 90.0), "DESC TRI")
        self.assertEqual(sp.classify_sideways_shape(100.0, 100.0, 90.0, 90.0), "RECT")

    def test_swinglab_leg_metrics_bounds(self):
        """SwingLab leg metrics satisfy straight <= 1, smooth/overlap in [0,1], angle in (0,90)."""
        df = _make_synthetic_wave_df(n=200, seed=55)
        res = sp.detect_swing_pivots(df, tf="1D")
        self.assertGreater(len(res.confirmed_swings), 2)
        for leg in res.confirmed_swings:
            self.assertGreater(leg.bars, 1)
            if not math.isnan(leg.straight):
                self.assertGreaterEqual(leg.straight, 0.0)
                self.assertLessEqual(leg.straight, 1.0 + 1e-12)
            if not math.isnan(leg.smooth):
                self.assertGreaterEqual(leg.smooth, 0.0)
                self.assertLessEqual(leg.smooth, 1.0 + 1e-12)
            if not math.isnan(leg.overlap):
                self.assertGreaterEqual(leg.overlap, 0.0)
                self.assertLessEqual(leg.overlap, 1.0 + 1e-12)
            if not math.isnan(leg.angle):
                self.assertGreaterEqual(leg.angle, 0.0)
                self.assertLess(leg.angle, 90.0)
            self.assertIn(leg.shape, ("BUILDING", "EVEN", "CLIMAX", "—"))

        sdf = res.swings_df(include_developing=True)
        self.assertFalse(sdf.empty)
        self.assertFalse(res.pivots_df(include_developing=True).empty)
        self.assertEqual(len(res.state_df()), len(df))

    def test_auto_theta_ladder_and_mtf_alignment(self):
        """Auto-theta, deduplicated MTF ladder, detect_mtf, and parent->child alignment."""
        self.assertEqual(sp.auto_theta("15m"), 1.05)
        self.assertEqual(sp.auto_theta("4h"), 1.05)
        self.assertEqual(sp.auto_theta("1D"), 1.2)
        self.assertEqual(sp.auto_theta("1W"), 1.3)
        self.assertEqual(sp.auto_theta("1M"), 1.4)

        self.assertEqual(sp.auto_tf_ladder("15m", 4), ["15m", "1h", "4h", "1D"])
        self.assertEqual(sp.auto_tf_ladder("1D", 4), ["1D", "1W", "1M", "3M"])
        self.assertEqual(sp.auto_tf_ladder("3M", 4), ["3M", "6M", "12M"])

        df_daily = _make_synthetic_wave_df(n=150, seed=19)
        df_weekly = df_daily.resample("W-FRI").agg(
            {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
        ).dropna()
        mtf = sp.SwingPivots.detect_mtf({"1D": df_daily, "1W": df_weekly})
        self.assertAlmostEqual(mtf["1D"].theta, 1.2)
        self.assertAlmostEqual(mtf["1W"].theta, 1.3)

        # Parent-to-child alignment on daily->intraday
        day_idx = pd.date_range("2026-03-02", periods=30, freq="B")
        df_1d = _make_synthetic_wave_df(n=30, seed=11)
        df_1d.index = day_idx
        intra_rows = []
        for dt, row in df_1d.iterrows():
            intra_rows.append(
                {
                    "time": dt + pd.Timedelta(hours=9, minutes=30),
                    "open": row["open"],
                    "high": row["high"],
                    "low": (row["open"] + row["low"]) / 2.0,
                    "close": row["close"],
                }
            )
            intra_rows.append(
                {
                    "time": dt + pd.Timedelta(hours=14, minutes=0),
                    "open": row["close"],
                    "high": (row["open"] + row["high"]) / 2.0,
                    "low": row["low"],
                    "close": row["close"],
                }
            )
        df_child = pd.DataFrame(intra_rows).set_index("time")
        res_1d = sp.detect_swing_pivots(df_1d, theta=0.8, atr_length=5, child_df=df_child)
        aligned = sp.align_parent_pivots_to_child(res_1d, df_1d, df_child)
        self.assertGreater(len(aligned), 0)
        for item in aligned:
            self.assertIsNotNone(item["child_bar"])
            if item["is_high"]:
                self.assertEqual(pd.Timestamp(item["exact_time"]).hour, 9)
            else:
                self.assertEqual(pd.Timestamp(item["exact_time"]).hour, 14)

    def test_distinct_from_trendlab(self):
        """SwingPivots (DCLadderKernelV7) is distinct from trendlab.py (SwingsTimes 0.20*ATR)."""
        df = _make_synthetic_wave_df(n=180, seed=77)
        sp_res = sp.detect_swing_pivots(df, tf="1D")
        tl_idx, _tl_p, _tl_t, _tl_tag, _tl_conf = trendlab.pivots_conf(df)
        self.assertGreater(len(sp_res.confirmed_pivots), 0)
        self.assertGreater(len(tl_idx), 0)
        self.assertNotEqual(len(sp_res.confirmed_pivots), len(tl_idx))


if __name__ == "__main__":
    unittest.main()
