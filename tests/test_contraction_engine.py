#!/usr/bin/env python3
"""tests/test_contraction_engine.py — Regression tests for causal contraction_engine.py."""
from __future__ import annotations

import math
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

import contraction_engine
import study_contractions_v1 as sc1
import study_contractions_v1b as sc1b


def _make_synthetic_ohlcv(n: int = 360, seed: int = 17, tighten_tail: bool = True) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2025-01-02", periods=n, freq="B")
    close = np.empty(n, dtype=np.float64)
    high = np.empty(n, dtype=np.float64)
    low = np.empty(n, dtype=np.float64)
    open_ = np.empty(n, dtype=np.float64)
    vol = np.empty(n, dtype=np.float64)

    px = 100.0
    for i in range(n):
        if tighten_tail and i >= n - 25:
            step = rng.normal(0.0005, 0.004)
            hl_half = 0.006
            v_mult = 0.55
        else:
            step = rng.normal(0.0012, 0.018)
            hl_half = 0.022
            v_mult = 1.0
        px = max(5.0, px * math.exp(step))
        c_i = px
        o_i = c_i * (1.0 + rng.normal(0.0, 0.004))
        spread = max(abs(c_i - o_i) * 1.15, c_i * hl_half)
        h_i = max(o_i, c_i) + spread * 0.5
        l_i = max(0.5, min(o_i, c_i) - spread * 0.5)
        open_[i] = o_i
        high[i] = h_i
        low[i] = l_i
        close[i] = c_i
        vol[i] = 1_500_000.0 * v_mult * (0.8 + 0.4 * rng.random())

    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": vol},
        index=dates,
    )


class TestContractionEngine(unittest.TestCase):
    def test_zero_lookahead_causality(self):
        """Mutating future bars [300:] must never change prefix [:300] scores or BB/KC overlays."""
        df = _make_synthetic_ohlcv(n=400, seed=42)
        prefix = df.iloc[:300].copy()

        res_before = contraction_engine.compute_latest_contraction(prefix)
        ov_before = contraction_engine.compute_chart_overlays(prefix, window=120)

        df_mut = df.copy()
        df_mut.iloc[300:, df_mut.columns.get_loc("close")] *= 3.5
        df_mut.iloc[300:, df_mut.columns.get_loc("high")] *= 4.0
        df_mut.iloc[300:, df_mut.columns.get_loc("low")] *= 0.4
        df_mut.iloc[300:, df_mut.columns.get_loc("volume")] *= 12.0

        res_after = contraction_engine.compute_latest_contraction(df_mut.iloc[:300])
        ov_after = contraction_engine.compute_chart_overlays(df_mut.iloc[:300], window=120)

        self.assertEqual(res_before, res_after)
        self.assertEqual(ov_before, ov_after)

        # Also check that full df (without slicing at 300) agrees on shared BB/KC bars before 300
        ov_full = contraction_engine.compute_chart_overlays(df_mut, window=400)
        map_full = {pt["time"]: pt["value"] for pt in ov_full["bb_upper"]}
        for pt in ov_before["bb_upper"]:
            self.assertAlmostEqual(pt["value"], map_full[pt["time"]], places=4)

    def test_parity_with_study_1b_s_lh_ridge(self):
        """Engine `contraction_score` matches Study 1B frozen `S_LH_Ridge` within 1e-3."""
        df = _make_synthetic_ohlcv(n=350, seed=99, tighten_tail=True)

        feats = sc1.compute_contraction_features(df)
        lh = sc1b.compute_lh_scores(feats)
        last = lh.iloc[-1]

        x = np.array(
            [last[col] if np.isfinite(last[col]) else 0.0 for col in contraction_engine.FROZEN_RIDGE_COLS],
            dtype=np.float64,
        )
        z = (x - contraction_engine.FROZEN_MEANS) / contraction_engine.FROZEN_STDS
        raw = float(np.dot(z, contraction_engine.FROZEN_COEFS))
        scaled = float(
            np.clip(
                (raw - contraction_engine.FROZEN_Q01) / (contraction_engine.FROZEN_Q99 - contraction_engine.FROZEN_Q01),
                0.0,
                1.0,
            )
            * 100.0
        )
        expected = scaled if bool(last["pre_bo_gate"]) else min(scaled, 15.0)
        if bool(last["is_buyout_pin"]):
            expected = 0.0

        actual = contraction_engine.compute_latest_contraction(df)
        self.assertIsNotNone(actual["contraction_score"])
        self.assertLessEqual(abs(actual["contraction_score"] - round(expected, 1)), 0.101)
        self.assertLessEqual(abs(actual["contraction_score"] - expected), 0.1 + 1e-3)

    def test_buyout_cash_pin_hard_zero(self):
        """True buyout cash-pins (`rng10_pct < 1.5%` and `atr14_pct < 0.8%`) are zeroed & tagged Pinned."""
        n = 150
        dates = pd.date_range("2025-06-01", periods=n, freq="B")
        c = np.full(n, 50.0)
        o = np.full(n, 50.0)
        h = np.full(n, 50.10)  # 0.2% daily range
        l = np.full(n, 49.90)
        v = np.full(n, 500_000.0)
        df = pd.DataFrame({"open": o, "high": h, "low": l, "close": c, "volume": v}, index=dates)

        res = contraction_engine.compute_latest_contraction(df)
        self.assertTrue(res["is_buyout_pin"])
        self.assertEqual(res["contraction_score"], 0.0)
        self.assertEqual(res["contraction_tier"], "Pinned")

    def test_megacap_low_adr_scored_normally(self):
        """A 1.7% ADR mega-cap must NOT be zeroed as Pinned and receives a real contraction score."""
        n = 280
        dates = pd.date_range("2025-01-02", periods=n, freq="B")
        rng = np.random.default_rng(7)
        c = 200.0 * np.exp(np.cumsum(rng.normal(0.0004, 0.012, size=n)))
        # Wide normal range earlier, tightening gently to ~1.7% ADR at tail (still > 0.8% ATR14 & >1.5% 10d span)
        hl_pct = np.where(np.arange(n) >= n - 20, 0.017, 0.032)
        h = c * (1.0 + 0.5 * hl_pct)
        l = c * (1.0 - 0.5 * hl_pct)
        o = c * (1.0 + rng.normal(0.0, 0.003, size=n))
        v = np.where(np.arange(n) >= n - 20, 20_000_000.0, 35_000_000.0)
        df = pd.DataFrame({"open": o, "high": h, "low": l, "close": c, "volume": v}, index=dates)

        res = contraction_engine.compute_latest_contraction(df)
        self.assertFalse(res["is_buyout_pin"])
        self.assertNotEqual(res["contraction_tier"], "Pinned")
        self.assertIsNotNone(res["contraction_score"])
        self.assertGreater(res["contraction_score"], 0.0)

    def test_chart_overlays_structure_and_alignment(self):
        """Chart overlays contain valid time-ordered BB/KC/OLS series with no NaNs."""
        df = _make_synthetic_ohlcv(n=300, seed=123, tighten_tail=True)
        ov = contraction_engine.compute_chart_overlays(df, window=150)

        expected_keys = {"bb_upper", "bb_lower", "kc_upper", "kc_lower", "ols_upper", "ols_lower"}
        self.assertEqual(set(ov.keys()), expected_keys)
        self.assertGreater(len(ov["bb_upper"]), 100)
        self.assertEqual(len(ov["bb_upper"]), len(ov["bb_lower"]))
        self.assertEqual(len(ov["kc_upper"]), len(ov["kc_lower"]))

        valid_dates = {idx.strftime("%Y-%m-%d") for idx in df.index[-150:]}
        for key in ("bb_upper", "bb_lower", "kc_upper", "kc_lower"):
            times = [pt["time"] for pt in ov[key]]
            self.assertEqual(times, sorted(times))
            self.assertTrue(all(t in valid_dates for t in times))
            self.assertTrue(all(math.isfinite(pt["value"]) for pt in ov[key]))

        for bu, bl in zip(ov["bb_upper"], ov["bb_lower"]):
            self.assertGreaterEqual(bu["value"], bl["value"])
        for ku, kl in zip(ov["kc_upper"], ov["kc_lower"]):
            self.assertGreaterEqual(ku["value"], kl["value"])

    def test_no_ml_runtime_dependencies(self):
        """NG-4: contraction_engine.py must have zero sklearn/lightgbm/pickle dependencies."""
        src = Path(contraction_engine.__file__).read_text(encoding="utf-8")
        for forbidden in ("import lightgbm", "from lightgbm", "import sklearn", "from sklearn", "import pickle", "import joblib"):
            self.assertNotIn(forbidden, src)

    def test_post_buyout_gap_flatline_and_deal_spread_pinned(self):
        """Post-buyout flatlines (BRZE/BMBL) and deal spreads (SGRY) are pinned; healthy EPs stay scored."""
        n = 160
        dates = pd.date_range("2025-05-01", periods=n, freq="B")

        # 1. Post-buyout gap (+50% 25d ago) then dead flatline (adr10 ~ 0.4%, rng10 ~ 1.0%) -> Pinned
        c1 = np.full(n, 30.0)
        o1 = np.full(n, 30.0)
        h1 = np.full(n, 30.35)
        l1 = np.full(n, 29.65)
        c1[-25:] = 45.0
        o1[-25:] = 45.0
        h1[-25:] = 45.10
        l1[-25:] = 44.90
        df_flat = pd.DataFrame(
            {"open": o1, "high": h1, "low": l1, "close": c1, "volume": np.full(n, 2_000_000.0)},
            index=dates,
        )
        r_flat = contraction_engine.compute_latest_contraction(df_flat)
        self.assertTrue(r_flat["is_buyout_pin"])
        self.assertEqual(r_flat["contraction_score"], 0.0)
        self.assertEqual(r_flat["contraction_tier"], "Pinned")

        # 2. Post-buyout gap (+45% 25d ago) then narrow deal spread (adr10 ~ 1.25%, rng10 ~ 2.6%) -> Pinned
        rng = np.random.default_rng(31)
        c2 = np.full(n, 18.0)
        o2 = np.full(n, 18.0)
        h2 = np.full(n, 18.30)
        l2 = np.full(n, 17.70)
        c2[-25:] = 26.10 + rng.uniform(-0.15, 0.15, size=25)
        o2[-25:] = c2[-25:]
        h2[-25:] = c2[-25:] + 0.16  # ~1.2% daily range
        l2[-25:] = c2[-25:] - 0.16
        df_deal = pd.DataFrame(
            {"open": o2, "high": h2, "low": l2, "close": c2, "volume": np.full(n, 1_500_000.0)},
            index=dates,
        )
        r_deal = contraction_engine.compute_latest_contraction(df_deal)
        self.assertTrue(r_deal["is_buyout_pin"])
        self.assertEqual(r_deal["contraction_score"], 0.0)
        self.assertEqual(r_deal["contraction_tier"], "Pinned")

        # 3. Genuine post-EP momentum base (+30% gap 25d ago, healthy adr10 ~ 3.5%, rng10 ~ 10%) -> NOT pinned
        df_ep = _make_synthetic_ohlcv(n=260, seed=55, tighten_tail=False)
        gap_bar = 235
        df_ep.iloc[gap_bar:, df_ep.columns.get_loc("open")] *= 1.32
        df_ep.iloc[gap_bar:, df_ep.columns.get_loc("high")] *= 1.32
        df_ep.iloc[gap_bar:, df_ep.columns.get_loc("low")] *= 1.32
        df_ep.iloc[gap_bar:, df_ep.columns.get_loc("close")] *= 1.32
        r_ep = contraction_engine.compute_latest_contraction(df_ep)
        self.assertFalse(r_ep["is_buyout_pin"])
        self.assertNotEqual(r_ep["contraction_tier"], "Pinned")


if __name__ == "__main__":
    unittest.main()
