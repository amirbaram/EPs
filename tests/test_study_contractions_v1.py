"""Unit & causality regression tests for study_contractions_v1.py."""
from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

import study_contractions_v1 as sc


def _make_synthetic_ohlcv(n: int = 300, seed: int = 42, base_vol_pct: float = 0.03) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2025-01-02", periods=n)
    rets = rng.normal(0.0008, base_vol_pct * 0.5, size=n)
    close = 100.0 * np.exp(np.cumsum(rets))
    open_p = close * (1.0 + rng.normal(0.0, base_vol_pct * 0.25, size=n))
    spread = np.abs(rng.normal(base_vol_pct, base_vol_pct * 0.25, size=n)) * close
    high = np.maximum(open_p, close) + 0.5 * spread
    low = np.minimum(open_p, close) - 0.5 * spread
    vol = rng.integers(1_000_000, 3_000_000, size=n).astype(np.float64)
    return pd.DataFrame(
        {"open": open_p, "high": high, "low": low, "close": close, "volume": vol},
        index=dates,
    )


class TestStudyContractionsV1(unittest.TestCase):
    def test_zero_lookahead_causality(self) -> None:
        """Mutating all bars after t=220 must leave EVERY feature at t=220 bit-identical."""
        df_base = _make_synthetic_ohlcv(n=300, seed=7)
        df_mut = df_base.copy()
        # Drastically mutate future bars [221:] (10x spike + crash)
        df_mut.iloc[221:, df_mut.columns.get_loc("high")] *= 10.0
        df_mut.iloc[221:, df_mut.columns.get_loc("low")] *= 0.2
        df_mut.iloc[221:, df_mut.columns.get_loc("close")] *= 5.0
        df_mut.iloc[221:, df_mut.columns.get_loc("open")] *= 4.0
        df_mut.iloc[221:, df_mut.columns.get_loc("volume")] *= 50.0

        f_base = sc.compute_contraction_features(df_base)
        f_mut = sc.compute_contraction_features(df_mut)

        t_idx = df_base.index[220]
        row_a = f_base.loc[t_idx]
        row_b = f_mut.loc[t_idx]

        for col in f_base.columns:
            va = row_a[col]
            vb = row_b[col]
            if isinstance(va, (bool, np.bool_, str, object)) and not isinstance(va, (float, np.floating, int, np.integer)):
                self.assertEqual(va, vb, f"Lookahead mismatch in column {col}: {va} != {vb}")
            elif pd.isna(va) and pd.isna(vb):
                continue
            else:
                self.assertAlmostEqual(float(va), float(vb), places=10, msg=f"Lookahead mismatch in {col}")

    def test_compression_squeeze_and_gates(self) -> None:
        """Tightening range compresses YZ/RS/SqueezeRatio while buyout-pin and Marubozu gates fire."""
        # 1. High-velocity leader followed by tight 15-bar coil
        df_coil = _make_synthetic_ohlcv(n=180, seed=11, base_vol_pct=0.045)
        # Compress last 15 bars tightly around final close
        anchor = float(df_coil["close"].iloc[-16])
        for k in range(165, 180):
            jitter = ((k % 3) - 1) * 0.002 * anchor
            c = anchor + jitter
            df_coil.iloc[k, df_coil.columns.get_loc("open")] = c - 0.001 * anchor
            df_coil.iloc[k, df_coil.columns.get_loc("close")] = c
            df_coil.iloc[k, df_coil.columns.get_loc("high")] = c + 0.003 * anchor
            df_coil.iloc[k, df_coil.columns.get_loc("low")] = c - 0.003 * anchor
            df_coil.iloc[k, df_coil.columns.get_loc("volume")] = 400_000.0

        fc = sc.compute_contraction_features(df_coil)
        last = fc.iloc[-1]
        self.assertTrue(bool(last["vel_gate_pass"]))
        self.assertFalse(bool(last["is_buyout_pin"]))
        self.assertLess(float(last["vcr_yz"]), 0.6)
        self.assertLess(float(last["vcr_rs"]), 0.6)
        self.assertLess(float(last["squeeze_ratio"]), 1.0)
        self.assertGreater(float(last["energy_score"]), 50.0)
        self.assertGreater(float(last["contraction_score_gated"]), 45.0)

        # 2. Buyout cash-pin flatline should fail vel_gate_pass
        df_pin = _make_synthetic_ohlcv(n=120, seed=19, base_vol_pct=0.003)
        fp = sc.compute_contraction_features(df_pin)
        self.assertTrue(bool(fp.iloc[-1]["is_buyout_pin"]))
        self.assertFalse(bool(fp.iloc[-1]["vel_gate_pass"]))
        self.assertEqual(float(fp.iloc[-1]["contraction_score_gated"]), 0.0)

        # 3. Wide Marubozu expansion bar on last bar should be capped by pre_bo_gate
        df_exp = df_coil.copy()
        df_exp.iloc[-1, df_exp.columns.get_loc("open")] = anchor * 0.99
        df_exp.iloc[-1, df_exp.columns.get_loc("low")] = anchor * 0.988
        df_exp.iloc[-1, df_exp.columns.get_loc("high")] = anchor * 1.12
        df_exp.iloc[-1, df_exp.columns.get_loc("close")] = anchor * 1.115
        fe = sc.compute_contraction_features(df_exp)
        self.assertFalse(bool(fe.iloc[-1]["pre_bo_gate"]))
        self.assertLessEqual(float(fe.iloc[-1]["contraction_score"]), 15.0)


if __name__ == "__main__":
    unittest.main()
