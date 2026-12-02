#!/usr/bin/env python3
"""train_trendlab_pivot_models.py — Machine Learning Pivot Classifier Trained on TrendLab Ground Truth.

Trains specialized ML models to detect swing pivot highs and lows using the exact
ground-truth labels produced by the TrendLab causal ATR-fraction swing detector
(ported from the Pine 'SwingsTimes' indicator, delta = ATR(14) * 0.20):
- Target 1: TrendLab Pivot Highs (HH, LH, DT)
- Target 2: TrendLab Pivot Lows (HL, LL, DB)

Validation Strategy:
- Strict Chronological Train Split: 2021-01-01 through 2023-12-31
- Out-of-Sample Test Split: 2024-01-01 to present
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_score, recall_score, roc_auc_score
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
import datastore
import nq_ml_engine as nq
import trendlab

MODEL_OUT_PATH = ROOT / "data" / "models" / "trendlab_pivot_models.pkl"

TRENDLAB_FEATURE_COLS = [
    # Intra-bar Stretch & Extreme Distance (in ATR units)
    "ext_ema8_hi_atr",
    "ext_ema10_hi_atr",
    "ext_ema20_hi_atr",
    "ext_sma50_hi_atr",
    "ext_ema8_lo_atr",
    "ext_ema10_lo_atr",
    "ext_ema20_lo_atr",
    "ext_sma50_lo_atr",
    # Multi-period Wilder's RSI at High, Low, and Close
    "rsi14",
    "rsi14_high",
    "rsi14_low",
    "rsi9_high",
    "rsi9_low",
    "rsi5_high",
    "rsi5_low",
    "prev_rsi14",
    "prev_rsi14_high",
    "prev_rsi14_low",
    # Candle Anatomy & Rejection
    "upper_wick_atr",
    "lower_wick_atr",
    "body_atr",
    "close_loc",
    # Trend Slopes & Posture
    "ema20_slope5_atr",
    "sma50_slope10_atr",
    "ema10_vs_ema20_atr",
    "ema20_vs_sma50_atr",
    # Local rolling range position
    "dist_roll_hi5_atr",
    "dist_roll_lo5_atr",
    "dist_roll_hi10_atr",
    "dist_roll_lo10_atr",
]


def extract_features(df: pd.DataFrame) -> pd.DataFrame:
    """Computes point-in-time causal features at bar t for TrendLab ML training."""
    b = df.copy()
    h = b["high_cont" if "high_cont" in b.columns else "high"].astype(float)
    l = b["low_cont" if "low_cont" in b.columns else "low"].astype(float)
    c = b["close_cont" if "close_cont" in b.columns else "close"].astype(float)
    o = b["open_cont" if "open_cont" in b.columns else "open"].astype(float)

    # Base ATR(14)
    prev_c = c.shift(1).bfill()
    tr = np.maximum(h - l, np.maximum((h - prev_c).abs(), (l - prev_c).abs()))
    atr14 = np.maximum(tr.shift(1).ewm(alpha=1.0 / 14.0, min_periods=5, adjust=False).mean().bfill(), c * 0.001)

    # Moving averages (anchored at t-1 for zero lookahead)
    ema8 = c.ewm(span=8, adjust=False).mean().shift(1).bfill()
    ema10 = c.ewm(span=10, adjust=False).mean().shift(1).bfill()
    ema20 = c.ewm(span=20, adjust=False).mean().shift(1).bfill()
    sma50 = c.rolling(50, min_periods=10).mean().shift(1).bfill()

    b["ext_ema8_hi_atr"] = ((h - ema8) / atr14).clip(-10.0, 10.0)
    b["ext_ema10_hi_atr"] = ((h - ema10) / atr14).clip(-10.0, 10.0)
    b["ext_ema20_hi_atr"] = ((h - ema20) / atr14).clip(-12.0, 12.0)
    b["ext_sma50_hi_atr"] = ((h - sma50) / atr14).clip(-15.0, 15.0)

    b["ext_ema8_lo_atr"] = ((l - ema8) / atr14).clip(-10.0, 10.0)
    b["ext_ema10_lo_atr"] = ((l - ema10) / atr14).clip(-10.0, 10.0)
    b["ext_ema20_lo_atr"] = ((l - ema20) / atr14).clip(-12.0, 12.0)
    b["ext_sma50_lo_atr"] = ((l - sma50) / atr14).clip(-15.0, 15.0)

    # Candle anatomy
    rng = np.maximum(h - l, atr14 * 0.1)
    b["upper_wick_atr"] = ((h - np.maximum(o, c)) / atr14).clip(0.0, 5.0)
    b["lower_wick_atr"] = ((np.minimum(o, c) - l) / atr14).clip(0.0, 5.0)
    b["body_atr"] = ((c - o).abs() / atr14).clip(0.0, 8.0)
    b["close_loc"] = ((c - l) / rng).clip(0.0, 1.0)

    # Slopes and postures
    b["ema20_slope5_atr"] = ((ema20 - ema20.shift(5).bfill()) / atr14).clip(-6.0, 6.0)
    b["sma50_slope10_atr"] = ((sma50 - sma50.shift(10).bfill()) / atr14).clip(-8.0, 8.0)
    b["ema10_vs_ema20_atr"] = ((ema10 - ema20) / atr14).clip(-6.0, 6.0)
    b["ema20_vs_sma50_atr"] = ((ema20 - sma50) / atr14).clip(-8.0, 8.0)

    # Rolling window peak/trough distances
    roll_hi5 = h.shift(1).rolling(5, min_periods=1).max().bfill()
    roll_lo5 = l.shift(1).rolling(5, min_periods=1).min().bfill()
    roll_hi10 = h.shift(1).rolling(10, min_periods=1).max().bfill()
    roll_lo10 = l.shift(1).rolling(10, min_periods=1).min().bfill()

    b["dist_roll_hi5_atr"] = ((h - roll_hi5) / atr14).clip(-6.0, 6.0)
    b["dist_roll_lo5_atr"] = ((l - roll_lo5) / atr14).clip(-6.0, 6.0)
    b["dist_roll_hi10_atr"] = ((h - roll_hi10) / atr14).clip(-8.0, 8.0)
    b["dist_roll_lo10_atr"] = ((l - roll_lo10) / atr14).clip(-8.0, 8.0)

    # Ensure all RSI periods (14, 9, 5) and at-high / at-low variants are computed
    diff = c.diff()
    gain = diff.clip(lower=0.0)
    loss = -diff.clip(upper=0.0)
    for p in (14, 9, 5):
        if f"rsi{p}" not in b.columns or f"rsi{p}_high" not in b.columns or f"rsi{p}_low" not in b.columns:
            alpha = 1.0 / p
            ag = gain.ewm(alpha=alpha, min_periods=p, adjust=False).mean()
            al = loss.ewm(alpha=alpha, min_periods=p, adjust=False).mean()
            rs = ag / np.maximum(al, 1e-9)
            b[f"rsi{p}"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

            # At-high / at-low approximations
            diff_h = (h - c.shift(1).bfill()).clip(lower=0.0)
            ag_h = (ag.shift(1).bfill() * (p - 1) + diff_h) / p
            al_h = (al.shift(1).bfill() * (p - 1)) / p
            rs_h = ag_h / np.maximum(al_h, 1e-9)
            b[f"rsi{p}_high"] = (100.0 - (100.0 / (1.0 + rs_h))).clip(0.0, 100.0).fillna(50.0)

            diff_l = (c.shift(1).bfill() - l).clip(lower=0.0)
            ag_l = (ag.shift(1).bfill() * (p - 1)) / p
            al_l = (al.shift(1).bfill() * (p - 1) + diff_l) / p
            rs_l = ag_l / np.maximum(al_l, 1e-9)
            b[f"rsi{p}_low"] = (100.0 - (100.0 / (1.0 + rs_l))).clip(0.0, 100.0).fillna(50.0)

    b["prev_rsi14"] = b["rsi14"].shift(1).fillna(50.0)
    b["prev_rsi14_high"] = b["rsi14_high"].shift(1).fillna(50.0)
    b["prev_rsi14_low"] = b["rsi14_low"].shift(1).fillna(50.0)

    return b


def label_with_trendlab(df: pd.DataFrame, atr_fraction: float = 0.20) -> pd.DataFrame:
    """Labels bars with exact TrendLab confirmed swing pivot highs and lows."""
    b = df.copy()
    pidx, pprice, ptype, ptag, pconf = trendlab.pivots_conf(b, atr_fraction=atr_fraction)

    is_tl_hi = np.zeros(len(b), dtype=int)
    is_tl_lo = np.zeros(len(b), dtype=int)
    tl_tag = [""] * len(b)
    tl_lag = np.full(len(b), -1, dtype=int)

    for idx, p_type, tag, conf in zip(pidx, ptype, ptag, pconf):
        if p_type == trendlab.PIVOT_HIGH:
            is_tl_hi[idx] = 1
        elif p_type == trendlab.PIVOT_LOW:
            is_tl_lo[idx] = 1
        tl_tag[idx] = tag
        tl_lag[idx] = conf - idx

    b["is_trendlab_pivot_high"] = is_tl_hi
    b["is_trendlab_pivot_low"] = is_tl_lo
    b["trendlab_tag"] = tl_tag
    b["trendlab_conf_lag"] = tl_lag
    return b


def train_models(
    df: pd.DataFrame,
    train_end: str = "2023-12-31",
    test_start: str = "2024-01-01",
    out_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Trains Gradient Boosted models to detect TrendLab Pivot Highs and Lows."""
    target_path = out_path or MODEL_OUT_PATH
    print("=" * 85)
    print("🎯 TRAINING ML PIVOT DETECTORS ON TRENDLAB GROUND TRUTH")
    print(f"   Train Window: <= {train_end} | Out-of-Sample Test: >= {test_start}")
    print(f"   Output Path: {target_path}")
    print("=" * 85)

    feat_df = extract_features(df)
    labeled_df = label_with_trendlab(feat_df, atr_fraction=0.20)

    train_mask = labeled_df.index <= pd.Timestamp(train_end + " 23:59:59")
    test_mask = labeled_df.index >= pd.Timestamp(test_start)

    avail_features = [c for c in TRENDLAB_FEATURE_COLS if c in labeled_df.columns]

    X_train = labeled_df.loc[train_mask, avail_features].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    y_train_hi = labeled_df.loc[train_mask, "is_trendlab_pivot_high"].to_numpy()
    y_train_lo = labeled_df.loc[train_mask, "is_trendlab_pivot_low"].to_numpy()

    X_test = labeled_df.loc[test_mask, avail_features].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    y_test_hi = labeled_df.loc[test_mask, "is_trendlab_pivot_high"].to_numpy()
    y_test_lo = labeled_df.loc[test_mask, "is_trendlab_pivot_low"].to_numpy()

    print(f"Total Bars: {len(labeled_df):,}")
    print(f"  • Train Bars: {len(X_train):,} (Pivot Highs: {y_train_hi.sum():,}, Pivot Lows: {y_train_lo.sum():,})")
    print(f"  • Test Bars:  {len(X_test):,} (Pivot Highs: {y_test_hi.sum():,}, Pivot Lows: {y_test_lo.sum():,})")

    # Train Pivot High Model (LightGBM + XGBoost ensemble)
    print("\n▶ Training TrendLab Pivot High Detector...")
    lgb_hi = lgb.LGBMClassifier(
        n_estimators=180,
        max_depth=5,
        num_leaves=24,
        learning_rate=0.04,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbose=-1,
    )
    xgb_hi = XGBClassifier(
        n_estimators=180,
        max_depth=4,
        learning_rate=0.04,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        eval_metric="logloss",
    )
    lgb_hi.fit(X_train, y_train_hi)
    xgb_hi.fit(X_train, y_train_hi)

    p_test_hi = 0.55 * lgb_hi.predict_proba(X_test)[:, 1] + 0.45 * xgb_hi.predict_proba(X_test)[:, 1]
    auc_hi = roc_auc_score(y_test_hi, p_test_hi)
    prauc_hi = average_precision_score(y_test_hi, p_test_hi)
    pred_hi_50 = (p_test_hi >= 0.50).astype(int)
    rec_hi = recall_score(y_test_hi, pred_hi_50)
    prec_hi = precision_score(y_test_hi, pred_hi_50, zero_division=0)

    print(f"  ✓ Out-of-Sample Pivot High ROC-AUC: {auc_hi:.4f} | PR-AUC: {prauc_hi:.4f} (Base Rate: {y_test_hi.mean():.3f})")
    print(f"  ✓ Threshold 0.50 -> Recall: {rec_hi*100:.1f}% | Precision: {prec_hi*100:.1f}%")

    # Train Pivot Low Model (LightGBM + XGBoost ensemble)
    print("\n▶ Training TrendLab Pivot Low Detector...")
    lgb_lo = lgb.LGBMClassifier(
        n_estimators=180,
        max_depth=5,
        num_leaves=24,
        learning_rate=0.04,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbose=-1,
    )
    xgb_lo = XGBClassifier(
        n_estimators=180,
        max_depth=4,
        learning_rate=0.04,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        eval_metric="logloss",
    )
    lgb_lo.fit(X_train, y_train_lo)
    xgb_lo.fit(X_train, y_train_lo)

    p_test_lo = 0.55 * lgb_lo.predict_proba(X_test)[:, 1] + 0.45 * xgb_lo.predict_proba(X_test)[:, 1]
    auc_lo = roc_auc_score(y_test_lo, p_test_lo)
    prauc_lo = average_precision_score(y_test_lo, p_test_lo)
    pred_lo_50 = (p_test_lo >= 0.50).astype(int)
    rec_lo = recall_score(y_test_lo, pred_lo_50)
    prec_lo = precision_score(y_test_lo, pred_lo_50, zero_division=0)

    print(f"  ✓ Out-of-Sample Pivot Low ROC-AUC:  {auc_lo:.4f} | PR-AUC: {prauc_lo:.4f} (Base Rate: {y_test_lo.mean():.3f})")
    print(f"  ✓ Threshold 0.50 -> Recall: {rec_lo*100:.1f}% | Precision: {prec_lo*100:.1f}%")

    bundle = {
        "version": "trendlab_v1",
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "features": avail_features,
        "train_end": train_end,
        "test_start": test_start,
        "pivot_high_model": {
            "lgb": lgb_hi,
            "xgb": xgb_hi,
            "test_auc": auc_hi,
            "test_prauc": prauc_hi,
        },
        "pivot_low_model": {
            "lgb": lgb_lo,
            "xgb": xgb_lo,
            "test_auc": auc_lo,
            "test_prauc": prauc_lo,
        },
    }

    target_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, target_path)
    print(f"\n✅ Model bundle successfully saved to {target_path}")
    return bundle


_CACHED_BUNDLES: Dict[str, Dict[str, Any]] = {}

def get_trendlab_model_bundle(symbol: str = "NQ") -> Optional[Dict[str, Any]]:
    """Loads and caches the appropriate TrendLab ML model bundle for a symbol."""
    sym_clean = symbol.upper().replace("=F", "")
    is_fut = nq.is_intraday_futures_symbol(sym_clean) or sym_clean in ("NQ", "ES", "GC", "CL", "BTC", "SI", "RTY", "YM")
    key = "futures" if is_fut else "equities"
    
    if key in _CACHED_BUNDLES:
        return _CACHED_BUNDLES[key]

    nq_path = ROOT / "data" / "models" / "trendlab_nq_pivot_models.pkl"
    eq_path = ROOT / "data" / "models" / "trendlab_equity_pivot_models.pkl"

    target_path = nq_path if is_fut else eq_path
    if not target_path.exists():
        target_path = MODEL_OUT_PATH

    if target_path.exists():
        try:
            bundle = joblib.load(target_path)
            _CACHED_BUNDLES[key] = bundle
            return bundle
        except Exception:
            pass
    return None


def predict_trendlab_probabilities(
    df: pd.DataFrame,
    symbol: str = "NQ",
    bundle: Optional[Dict[str, Any]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Scores a DataFrame using the trained TrendLab ML pivot models."""
    if bundle is None:
        bundle = get_trendlab_model_bundle(symbol)

    if bundle is None:
        return np.zeros(len(df)), np.zeros(len(df))

    features = bundle["features"]
    feat_df = extract_features(df)
    X = feat_df.reindex(columns=features).replace([np.inf, -np.inf], np.nan).fillna(0.0)

    hi_bundle = bundle["pivot_high_model"]
    lo_bundle = bundle["pivot_low_model"]

    p_hi = 0.55 * hi_bundle["lgb"].predict_proba(X)[:, 1] + 0.45 * hi_bundle["xgb"].predict_proba(X)[:, 1]
    p_lo = 0.55 * lo_bundle["lgb"].predict_proba(X)[:, 1] + 0.45 * lo_bundle["xgb"].predict_proba(X)[:, 1]
    return p_hi, p_lo


def main():
    parser = argparse.ArgumentParser(description="Train ML models on TrendLab Ground-Truth Pivots")
    parser.add_argument("--symbol", default="NQ", help="Symbol to train on (default NQ)")
    parser.add_argument("--tf", default="15m", help="Timeframe (default 15m)")
    parser.add_argument("--train-end", default="2023-12-31", help="Train end date (default 2023-12-31)")
    parser.add_argument("--test-start", default="2024-01-01", help="Test start date (default 2024-01-01)")
    args = parser.parse_args()

    import serve_training_pivots as stp

    print(f"Loading data for {args.symbol} {args.tf} (2021-01-01 to present)...")
    if nq.is_intraday_futures_symbol(args.symbol) or args.symbol.upper() in ("NQ", "ES", "GC", "CL", "BTC"):
        df = stp.load_futures_data(args.symbol, tf=args.tf, start_date="2021-01-01", end_date="2026-10-23")
    else:
        raw = datastore.load_bars(args.symbol)
        df = raw[(raw.index >= "2021-01-01")].copy()

    train_models(df, train_end=args.train_end, test_start=args.test_start)


if __name__ == "__main__":
    main()
