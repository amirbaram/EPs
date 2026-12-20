#!/usr/bin/env python3
"""tests/test_undercut_detectors.py — Unit & regression tests for undercut_detectors.py."""
from __future__ import annotations

import math
import unittest

import numpy as np
import pandas as pd

import swing_pivots as sp
import undercut_detectors as uc


def _make_ohlcv(
    opens: list[float],
    highs: list[float],
    lows: list[float],
    closes: list[float],
    start: str = "2026-01-02",
) -> pd.DataFrame:
    n = len(closes)
    idx = pd.date_range(start, periods=n, freq="B")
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


def _make_synthetic_wave_df(n: int = 250, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2025-01-02", periods=n, freq="B")
    o = np.empty(n, dtype=float)
    h = np.empty(n, dtype=float)
    l = np.empty(n, dtype=float)
    c = np.empty(n, dtype=float)

    px = 100.0
    for i in range(n):
        wave = 0.015 * math.sin(i / 6.5) + rng.normal(0.0, 0.018)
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


class TestUndercutDetectors(unittest.TestCase):
    def setUp(self):
        # Bars 0..2: ATR(3)=1.0
        # Bar 3: confirms P1=9.5 (bar 2, conf_bar=3), DIR_UP
        # Bar 4: high=12.5, low=11.2
        # Bar 5: low=9.75 (approaching P1=9.5 from above: depth ~ -0.15 ATR), confirms high 12.5
        # Bar 6: low=9.50 (exact touch: depth = 0.0 ATR)
        # Bar 7: low=8.80 (breach below P1: depth ~ +0.57 ATR)
        # Bar 8: low=8.20 (second breach of P1 without new confirmed low -> MUST NOT trigger)
        # Bar 9: bounce h=11.0 -> confirms P2=8.20 (bar 8, conf_bar=9), resets state
        # Bar 10: low=7.50 (first undercut of P2=8.20)
        self.df = _make_ohlcv(
            opens=[10.0, 10.0, 10.0, 10.6, 11.9, 11.5, 10.0, 9.7, 8.9, 8.4, 10.5],
            highs=[10.5, 10.5, 10.5, 12.0, 12.5, 11.6, 10.1, 9.8, 9.0, 11.0, 10.6],
            lows=[9.5, 9.5, 9.5, 10.6, 11.2, 9.75, 9.50, 8.80, 8.20, 8.4, 7.50],
            closes=[10.0, 10.0, 10.0, 11.9, 12.2, 10.0, 9.8, 8.9, 8.4, 10.8, 7.60],
        )

    def test_thresholds_positive_zero_negative_and_reset_on_new_confirmed_low(self):
        """Positive, zero, and negative ATR thresholds each emit only first undercut per confirmed low."""
        # 1. Negative threshold (-0.25 ATR): bar 5 approaches from above -> triggers on 5 and 10
        res_neg = uc.detect_pivot_low_undercuts(
            self.df, threshold_atr=-0.25, theta=1.2, atr_length=3
        )
        self.assertEqual([e.bar for e in res_neg.events], [5, 10])
        self.assertAlmostEqual(res_neg.events[0].pivot_low_price, 9.50)
        self.assertAlmostEqual(res_neg.events[1].pivot_low_price, 8.20)
        self.assertTrue(res_neg.is_current_undercut)

        # 2. Zero threshold (0.0 ATR): bar 6 hits exact P1=9.50 -> triggers on 6 and 10
        res_zero = uc.detect_pivot_low_undercuts(
            self.df, threshold_atr=0.0, theta=1.2, atr_length=3
        )
        self.assertEqual([e.bar for e in res_zero.events], [6, 10])
        self.assertAlmostEqual(res_zero.events[0].depth_atr, 0.0, places=10)
        self.assertTrue(res_zero.is_current_undercut)

        # 3. Positive threshold (+0.25 ATR): bar 7 breaches below P1=9.50 -> triggers on 7 and 10
        #    Bar 8 (deeper low=8.20) does NOT re-trigger because no new confirmed low formed yet.
        res_pos = uc.detect_pivot_low_undercuts(
            self.df, threshold_atr=0.25, theta=1.2, atr_length=3
        )
        self.assertEqual([e.bar for e in res_pos.events], [7, 10])
        self.assertFalse(res_pos.is_undercut_bar[8])
        self.assertTrue(res_pos.is_current_undercut)

        # Truncating at bar 8 shows is_current_undercut=False for all 3 thresholds
        df_bar8 = self.df.iloc[:9]
        for thr in (-0.25, 0.0, 0.25):
            r8 = uc.detect_pivot_low_undercuts(df_bar8, threshold_atr=thr, theta=1.2, atr_length=3)
            self.assertFalse(r8.is_current_undercut, f"Bar 8 should not re-trigger at thr={thr}")

    def test_ur_outside_bar_undercuts_prior_low_and_confirms_new_low(self):
        """Green outside bar dipping below prior confirmed low and confirming a new low still fires."""
        # Bars 0..5 from self.df (P1=9.50 confirmed at bar 3, DIR_DOWN from bar 5 with ext_p=9.75)
        # Bar 6: green outside bar (o=9.2, h=12.5, l=8.5, c=12.2) -> dips below P1=9.50 AND confirms low=8.5
        df_ur = _make_ohlcv(
            opens=[10.0, 10.0, 10.0, 10.6, 11.9, 11.5, 9.2],
            highs=[10.5, 10.5, 10.5, 12.0, 12.5, 11.6, 12.5],
            lows=[9.5, 9.5, 9.5, 10.6, 11.2, 9.75, 8.5],
            closes=[10.0, 10.0, 10.0, 11.9, 12.2, 10.0, 12.2],
        )
        res = uc.detect_pivot_low_undercuts(df_ur, threshold_atr=0.25, theta=1.2, atr_length=3)
        self.assertTrue(res.is_current_undercut)
        self.assertEqual([e.bar for e in res.events], [6])
        self.assertAlmostEqual(res.events[0].pivot_low_price, 9.50)
        # And the new low=8.5 WAS confirmed on bar 6
        self.assertEqual(res.swing_pivots_result.pivot_confirmed[6], -1)
        # Next bar (bar 7) now tracks P2=8.50, not P1=9.50
        df_next = _make_ohlcv(
            opens=df_ur["open"].tolist() + [11.5],
            highs=df_ur["high"].tolist() + [11.6],
            lows=df_ur["low"].tolist() + [9.0],  # below P1=9.50, above P2=8.50
            closes=df_ur["close"].tolist() + [9.2],
        )
        res_next = uc.detect_pivot_low_undercuts(df_next, threshold_atr=0.0, theta=1.2, atr_length=3)
        self.assertFalse(res_next.is_current_undercut)
        self.assertAlmostEqual(res_next.latest_state["uc_pivot_low_price"], 8.50)

    def test_snapshot_state_equivalence_and_causality(self):
        """Threshold-independent latest_state matches full detection across thresholds and truncations."""
        df = _make_synthetic_wave_df(n=250, seed=77)
        thresholds = [-0.5, -0.2, 0.0, 0.1, 0.3, 0.7]

        # Test causality on full run vs prefixes
        full_by_thr = {
            thr: uc.detect_pivot_low_undercuts(df, threshold_atr=thr, tf="1D")
            for thr in thresholds
        }
        cuts = [20, 45, 80, 120, 165, 210, 249]
        for t in cuts:
            prefix = df.iloc[: t + 1].copy()
            st = uc.compute_latest_pivot_low_undercut_state(prefix, tf="1D", lookback_bars=None)
            for thr in thresholds:
                trunc_res = uc.detect_pivot_low_undercuts(prefix, threshold_atr=thr, tf="1D")
                # Causality: prefix events == full events up to t
                expected_events = [e for e in full_by_thr[thr].events if e.bar <= t]
                self.assertEqual(trunc_res.events, expected_events, f"Causality mismatch at t={t}, thr={thr}")

                # Exact equivalence: state formula == state machine
                from_state = uc.is_first_undercut_at_threshold(
                    st["uc_cur_depth_atr"],
                    st["uc_prev_max_depth_atr"],
                    threshold_atr=thr,
                    has_pivot_low=st["uc_has_pivot_low"],
                )
                self.assertEqual(from_state, trunc_res.is_current_undercut, f"State mismatch at t={t}, thr={thr}")

    def test_vectorized_filter_mask(self):
        """Vectorized filter_first_undercut_mask handles NaN prev_max_depth and missing columns."""
        df = pd.DataFrame([
            {"symbol": "FIRST_BAR_HIT", "uc_has_pivot_low": True, "uc_cur_depth_atr": 0.10, "uc_prev_max_depth_atr": np.nan},
            {"symbol": "ALREADY_HIT_ZERO", "uc_has_pivot_low": True, "uc_cur_depth_atr": 0.40, "uc_prev_max_depth_atr": 0.05},
            {"symbol": "ALREADY_HIT_POS", "uc_has_pivot_low": True, "uc_cur_depth_atr": 0.40, "uc_prev_max_depth_atr": 0.30},
            {"symbol": "APPROACHING", "uc_has_pivot_low": True, "uc_cur_depth_atr": -0.15, "uc_prev_max_depth_atr": -0.30},
            {"symbol": "NO_PIVOT", "uc_has_pivot_low": False, "uc_cur_depth_atr": 0.50, "uc_prev_max_depth_atr": np.nan},
        ])
        m_zero = uc.filter_first_undercut_mask(df, threshold_atr=0.0)
        self.assertEqual(df.loc[m_zero, "symbol"].tolist(), ["FIRST_BAR_HIT"])

        m_neg = uc.filter_first_undercut_mask(df, threshold_atr=-0.20)
        self.assertEqual(df.loc[m_neg, "symbol"].tolist(), ["FIRST_BAR_HIT", "APPROACHING"])

        m_pos = uc.filter_first_undercut_mask(df, threshold_atr=0.25)
        self.assertEqual(df.loc[m_pos, "symbol"].tolist(), ["ALREADY_HIT_ZERO"])

        # Missing columns -> all False without raising
        m_empty = uc.filter_first_undercut_mask(pd.DataFrame({"symbol": ["A"]}), threshold_atr=0.0)
        self.assertFalse(bool(m_empty.any()))

    def test_trendlab_undercut_state_on_gmab_dec4(self):
        """TrendLab detects GMAB Nov 30 HL ($56.33) and Dec 4 first undercut (>1.5 ATR)."""
        import datastore

        gmab = datastore.load_bars("GMAB")
        if gmab is None or "2026-12-04" not in set(gmab.index.strftime("%Y-%m-%d")):
            self.skipTest("GMAB 2026-12-04 bar unavailable in datastore")
        gmab_dec4 = gmab.loc[: "2026-12-04"].copy()
        st = uc.compute_latest_state_from_trendlab(gmab_dec4)
        self.assertTrue(st["uc_has_pivot_low"])
        self.assertEqual(st["uc_pivot_low_date"], "2026-11-30")
        self.assertAlmostEqual(float(st["uc_pivot_low_price"]), 56.33, places=2)
        self.assertGreater(float(st["uc_cur_depth_atr"]), 1.5)
        self.assertTrue(
            uc.is_first_undercut_at_threshold(
                st["uc_cur_depth_atr"], st["uc_prev_max_depth_atr"], threshold_atr=0.0, has_pivot_low=True
            )
        )
        self.assertTrue(
            uc.is_first_undercut_at_threshold(
                st["uc_cur_depth_atr"], st["uc_prev_max_depth_atr"], threshold_atr=0.5, has_pivot_low=True
            )
        )

    def test_ma_undercut_5bar_qualification_reclaim_reset_and_thresholds(self):
        """undercut_ma requires 5 prior closes > MA, supports +/-/0 ATR, and resets only after close > MA."""
        # 10 bars warmup at 10.0 so ema10=10.0 and ATR=1.0 cleanly, then 4 closes above (10..13),
        # bar 14 dips well below ema10 (only 4 prior closes > ema10 -> must NOT trigger).
        o = [10.0] * 10 + [11.0, 11.2, 11.4, 11.6, 11.2]
        h = [10.5] * 10 + [11.5, 11.7, 11.9, 12.1, 11.8]
        l = [9.5] * 10 + [10.9, 11.1, 11.3, 11.5, 9.0]
        c = [10.0] * 10 + [11.2, 11.4, 11.6, 11.8, 9.2]
        df_4 = _make_ohlcv(o, h, l, c)
        r4 = uc.detect_ma_undercuts(df_4, threshold_atr=0.0, min_bars_above=5, atr_length=3, mas=("ema10",))
        self.assertEqual(r4.events_by_ma["ema10"], [], "Only 4 prior closes > EMA10 must not trigger")
        self.assertFalse(r4.is_current_undercut)

        # Now 5 prior closes > ema10 (bars 10..14), then:
        # bar 15: intraday undercut BELOW ema10 by >0.3 ATR, closes ABOVE ema10 (waiting_reclaim becomes True!)
        # bar 16: dips below ema10 again -> must NOT trigger (still waiting_reclaim!)
        # bar 17: closes ABOVE ema10 without undercutting -> clears waiting_reclaim!
        # bar 18: dips strictly below ema10 by >= 0.0 -> triggers again!
        # bar 19: closes below ema10 -> consec_above becomes 0
        # bar 20: dips again -> must NOT trigger (consec_above == 0 < 5)
        o2 = [10.0] * 10 + [11.0, 11.2, 11.4, 11.6, 11.8, 12.0, 11.9, 12.1, 12.1, 12.0, 10.2]
        h2 = [10.5] * 10 + [11.5, 11.7, 11.9, 12.1, 12.3, 12.4, 12.3, 12.6, 12.3, 12.2, 10.4]
        l2 = [9.5] * 10 + [10.9, 11.1, 11.3, 11.5, 11.7, 9.5, 9.4, 12.0, 10.5, 10.0, 9.0]
        c2 = [10.0] * 10 + [11.2, 11.4, 11.6, 11.8, 12.0, 12.2, 12.1, 12.5, 12.2, 10.1, 9.5]
        df_seq = _make_ohlcv(o2, h2, l2, c2)
        r_zero = uc.detect_ma_undercuts(df_seq, threshold_atr=0.0, min_bars_above=5, atr_length=3, mas=("ema10",))
        self.assertEqual([e.bar for e in r_zero.events_by_ma["ema10"]], [15, 18])

        # Positive threshold (+0.5 ATR): bar 15 depth > 0.5, bar 18 check depends on actual depth;
        # Negative threshold (-0.5 ATR): verify approaching triggers even earlier if applicable
        r_pos = uc.detect_ma_undercuts(df_seq, threshold_atr=0.5, min_bars_above=5, atr_length=3, mas=("ema10",))
        self.assertTrue(len(r_pos.events_by_ma["ema10"]) >= 1)
        self.assertEqual(r_pos.events_by_ma["ema10"][0].bar, 15)

        # Full causal equivalence & zero-lookahead check across ema10, ema20, sma50 on wave df
        df_wave = _make_synthetic_wave_df(n=250, seed=77)
        thresholds = [-0.3, 0.0, 0.25]
        full_by_thr = {
            thr: uc.detect_ma_undercuts(df_wave, threshold_atr=thr, min_bars_above=5, lookback_bars=None)
            for thr in thresholds
        }
        for t in (70, 110, 155, 200, 249):
            prefix = df_wave.iloc[: t + 1].copy()
            st_t = uc.compute_latest_ma_undercut_state(prefix, min_bars_above=5, lookback_bars=None)
            for thr in thresholds:
                trunc_r = uc.detect_ma_undercuts(prefix, threshold_atr=thr, min_bars_above=5, lookback_bars=None)
                for m_name in uc.MA_UNDERCUT_NAMES:
                    expected_ev = [e for e in full_by_thr[thr].events_by_ma[m_name] if e.bar <= t]
                    self.assertEqual(trunc_r.events_by_ma[m_name], expected_ev, f"Causality mismatch {m_name} t={t}")
                    from_st = uc.is_ma_undercut_at_threshold(st_t["uc_ma_details"][m_name], threshold_atr=thr)
                    self.assertEqual(
                        from_st,
                        trunc_r.is_current_undercut_by_ma[m_name],
                        f"State equivalence mismatch {m_name} t={t} thr={thr}",
                    )


if __name__ == "__main__":
    unittest.main()
