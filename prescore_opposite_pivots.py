#!/usr/bin/env python3
"""
prescore_opposite_pivots.py

Pre-scores the newly trained Opposite Pivot Models (`nq_opposite_pivot_models.pkl`):
1. `prob_hl_floor` & `prob_hl_floor_extreme` (Higher-Low Floor)
2. `prob_ll_ceiling` & `prob_ll_ceiling_extreme` (Lower-Low Ceiling)
and attaches them to `data/simulations/nq_intraday_scored/{prefix}_{tf}_scored.parquet`.
"""
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import nq_ml_engine
import train_opposite_pivot_models as top

SCORED_DIR = Path("data/simulations/nq_intraday_scored")
MODELS_PATH = Path("data/models/nq_opposite_pivot_models.pkl")


def main():
    if not MODELS_PATH.exists():
        print(f"Error: {MODELS_PATH} not found!")
        return

    models = joblib.load(MODELS_PATH)
    t0 = time.time()
    print("Loading 10-year 1-minute NQ futures dataset...")
    df_1m = nq_ml_engine.load_nq_1m_base(include_live_tail=True)
    print(f"Loaded {len(df_1m):,} 1m bars in {time.time()-t0:.1f}s")

    for tf in ("15m", "1h", "4h"):
        if tf not in models:
            continue
        p = SCORED_DIR / f"nq_{tf}_scored.parquet"
        if not p.exists():
            continue
        t_start = time.time()
        print(f"\nProcessing NQ {tf}...")
        bars = nq_ml_engine.resample_nq_with_1m_microstructure(df_1m, tf)
        feats = nq_ml_engine.compute_nq_intraday_features(bars, tf)
        feats = top.label_opposite_pivots(feats)

        hl_b = models[tf]["hl_floor"]
        ll_b = models[tf]["ll_ceiling"]

        p_hl_dual, p_hl_ex = top.score_opposite_bundle(feats, hl_b, "is_cand_hl_low")
        p_ll_dual, p_ll_ex = top.score_opposite_bundle(feats, ll_b, "is_cand_ll_high")

        feats["prob_hl_floor"] = p_hl_dual
        feats["prob_hl_floor_extreme"] = p_hl_ex
        feats["prob_ll_ceiling"] = p_ll_dual
        feats["prob_ll_ceiling_extreme"] = p_ll_ex

        # Merge with existing scored parquet
        orig = pd.read_parquet(p)
        for col in ["prob_hl_floor", "prob_hl_floor_extreme", "prob_ll_ceiling", "prob_ll_ceiling_extreme"]:
            orig[col] = feats[col].reindex(orig.index).fillna(0.0)

        nq_ml_engine._atomic_to_parquet(orig, p)
        print(f"Updated {p.name}: {len(orig):,} bars in {time.time()-t_start:.1f}s")

    # Also for GC
    if nq_ml_engine.GC_1M_PATH.exists():
        t_gc = time.time()
        print("\nLoading Gold futures GC 1m...")
        df_gc_1m = nq_ml_engine.load_gc_1m_base(include_live_tail=True)
        for tf in ("15m", "1h", "4h"):
            if tf not in models:
                continue
            p = SCORED_DIR / f"gc_{tf}_scored.parquet"
            if not p.exists():
                continue
            t_start = time.time()
            print(f"Processing GC {tf}...")
            bars = nq_ml_engine.resample_nq_with_1m_microstructure(df_gc_1m, tf)
            feats = nq_ml_engine.compute_nq_intraday_features(bars, tf)
            feats = top.label_opposite_pivots(feats)

            hl_b = models[tf]["hl_floor"]
            ll_b = models[tf]["ll_ceiling"]

            p_hl_dual, p_hl_ex = top.score_opposite_bundle(feats, hl_b, "is_cand_hl_low")
            p_ll_dual, p_ll_ex = top.score_opposite_bundle(feats, ll_b, "is_cand_ll_high")

            feats["prob_hl_floor"] = p_hl_dual
            feats["prob_hl_floor_extreme"] = p_hl_ex
            feats["prob_ll_ceiling"] = p_ll_dual
            feats["prob_ll_ceiling_extreme"] = p_ll_ex

            orig = pd.read_parquet(p)
            for col in ["prob_hl_floor", "prob_hl_floor_extreme", "prob_ll_ceiling", "prob_ll_ceiling_extreme"]:
                orig[col] = feats[col].reindex(orig.index).fillna(0.0)

            nq_ml_engine._atomic_to_parquet(orig, p)
            print(f"Updated {p.name}: {len(orig):,} bars in {time.time()-t_start:.1f}s")

    print(f"\nAll scored parquets successfully updated in {time.time()-t0:.1f}s!")


if __name__ == "__main__":
    main()
