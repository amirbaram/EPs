"""Unit tests for Study 1B long-horizon score monotonicity and purged CV embargo."""
from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

import study_contractions_v1b as sc1b


class TestStudyContractionsV1B(unittest.TestCase):
    def test_s_lh_monotonicity_and_gate(self) -> None:
        """Tighter long-horizon compression monotonically increases s_lh; pre_bo_gate caps at <=15."""
        df = pd.DataFrame({
            "bbw_pct_125": [0.80, 0.30, 0.05, 0.05],
            "vpr_yz_252": [0.80, 0.30, 0.05, 0.05],
            "squeeze_ratio": [1.40, 0.95, 0.70, 0.70],
            "squeeze_bars": [0, 6, 20, 20],
            "tl_env_width_ratio": [1.10, 0.65, 0.35, 0.35],
            "vov_10": [0.95, 0.55, 0.30, 0.30],
            "vol_pct_60": [0.85, 0.40, 0.05, 0.05],
            "ribbon_spread_atr": [2.20, 1.00, 0.50, 0.50],
            "chop14": [42.0, 58.0, 66.0, 66.0],
            "pre_bo_gate": [True, True, True, False],
        })
        out = sc1b.compute_lh_scores(df)
        s = out["s_lh"].to_numpy()
        self.assertLess(s[0], s[1])
        self.assertLess(s[1], s[2])
        self.assertGreater(s[2], 85.0)
        self.assertLessEqual(s[3], 15.0)

    def test_purged_cv_embargo_zero_leakage(self) -> None:
        """Every train index must be >= 15 trading days away from every validation index."""
        td = np.repeat(np.arange(0, 200), 4)
        splits = sc1b.purged_block_cv_splits(td, n_folds=5, embargo_td=15)
        self.assertEqual(len(splits), 5)
        for tr_idx, va_idx in splits:
            self.assertEqual(len(np.intersect1d(tr_idx, va_idx)), 0)
            tr_td = td[tr_idx]
            va_td = td[va_idx]
            vmin, vmax = int(va_td.min()), int(va_td.max())
            self.assertTrue(np.all((tr_td < vmin - 15) | (tr_td > vmax + 15)))


if __name__ == "__main__":
    unittest.main()
