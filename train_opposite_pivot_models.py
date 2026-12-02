#!/usr/bin/env python3
"""
train_opposite_pivot_models.py

Trains and chronologically evaluates (2016-2024 Train vs 2024-2026 Out-of-Sample Test)
two new structural candle pivot ML models requested by the user:

1. Bullish Higher-Low Floor Detector (`hl_low`):
   - Condition: Candle is making a Higher Low vs previous candle (Low[t] > Low[t-1]).
   - Objective: Detect the candle's low (Low[t]) at the earliest moment intrabar.
   - Outcome: Identifies the exact floor of a shallow dip / pullback before expansion into a green close.

2. Bearish Lower-Low Ceiling Detector (`ll_high`):
   - Condition: Candle is making a Lower Low vs previous candle (Low[t] < Low[t-1]).
   - Objective: Detect the candle's high (High[t]) at the earliest moment intrabar.
   - Outcome: Identifies the exact ceiling of a counter-trend bounce before the rollover and flush.

Zero-lookahead:
- Sub-Model A (At-Extreme Touch): uses only t-1 state + developing Low[t] / High[t].
- Sub-Model B (Full-Bar + Micro-Reversal): adds wick, candle close, and 1m volume delta.
- Calibrated on 2023-2024 validation fold; evaluated strictly out-of-sample on 2024-2026.
- Preserves all existing models (saved to `data/models/nq_opposite_pivot_models.pkl`).
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, precision_score, recall_score, roc_auc_score
from xgboost import XGBClassifier

import nq_ml_engine

OUT_DIR = Path("data/models")
MODELS_OPPOSITE_PATH = OUT_DIR / "nq_opposite_pivot_models.pkl"
RESULTS_JSON_PATH = Path("data/simulations/nq_opposite_pivot_oos_results.json")

STUDY_START = "2016-07-15 00:00:00"
TRAIN_CUTOFF = "2024-07-15 00:00:00"
CAL_START = "2023-07-15 00:00:00"
OOS_START = "2024-07-15 00:00:00"
OOS_END = "2026-07-14 23:59:59"

TIMEFRAMES = ("15m", "1h", "4h")


def label_opposite_pivots(b: pd.DataFrame, fwd_k: int = 6) -> pd.DataFrame:
    """
    Computes candidate flags and ground-truth labels for:
    1. `hl_low`: Higher-Low Floor
    2. `ll_high`: Lower-Low Ceiling
    """
    df = b.copy()
    hc = df["high_cont"].to_numpy(dtype=np.float64)
    lc = df["low_cont"].to_numpy(dtype=np.float64)
    cc = df["close_cont"].to_numpy(dtype=np.float64)
    oc = df["open_cont"].to_numpy(dtype=np.float64)
    adr = np.maximum(1e-6, df["adr20_cont"].to_numpy(dtype=np.float64))
    is_roll = df["is_roll"].to_numpy(dtype=bool) if "is_roll" in df.columns else np.zeros(len(df), dtype=bool)
    n = len(df)

    prev_l = np.roll(lc, 1)
    prev_l[0] = lc[0]
    prev_h = np.roll(hc, 1)
    prev_h[0] = hc[0]

    # Candidate flags
    # HL Low Candidate: Low[t] > Low[t-1] and price dipped below Open or into support
    dist_above_prev_l_atr = (lc - prev_l) / adr
    dist_below_prev_h_atr = (prev_h - hc) / adr
    df["dist_above_prev_l_atr"] = dist_above_prev_l_atr
    df["dist_below_prev_h_atr"] = dist_below_prev_h_atr

    is_cand_hl_low = (lc > prev_l) & (dist_above_prev_l_atr <= 2.5) & (lc <= oc + 0.15 * adr)
    is_cand_ll_high = (lc < prev_l) & (hc >= oc - 0.15 * adr)

    df["is_cand_hl_low"] = is_cand_hl_low
    df["is_cand_ll_high"] = is_cand_ll_high

    is_hl_floor = np.zeros(n, dtype=int)
    is_ll_ceiling = np.zeros(n, dtype=int)

    # Label evaluation over forward fwd_k bars
    for i in range(1, n - fwd_k):
        # Roll seam check
        if np.any(is_roll[i : i + fwd_k + 1]):
            continue

        curr_adr = adr[i]
        fwd_min_l = np.min(lc[i + 1 : i + fwd_k + 1])
        fwd_max_h = np.max(hc[i + 1 : i + fwd_k + 1])

        # 1. Higher-Low Floor:
        # Candle forms higher low (lc[i] > prev_l[i]), rebounds inside candle (close in upper half and green),
        # and forward 6 bars: low is defended (MAE <= 0.25 ATR) while price rallies (MFE >= 1.2 ATR).
        if is_cand_hl_low[i]:
            if cc[i] > oc[i] and (cc[i] - lc[i]) >= 0.40 * (hc[i] - lc[i]):
                mae_l = max(0.0, lc[i] - fwd_min_l)
                mfe_l = max(0.0, fwd_max_h - lc[i])
                if (mae_l <= 0.25 * curr_adr) and (mfe_l >= 1.20 * curr_adr) and (mfe_l >= 1.5 * max(0.15 * curr_adr, mae_l)):
                    is_hl_floor[i] = 1

        # 2. Lower-Low Ceiling:
        # Candle breaks below prior low (lc[i] < prev_l[i]), rejects inside candle (close in lower half and red),
        # and forward 6 bars: high is defended (MAE <= 0.25 ATR) while price flushes (MFE >= 1.2 ATR).
        if is_cand_ll_high[i]:
            if cc[i] < oc[i] and (hc[i] - cc[i]) >= 0.40 * (hc[i] - lc[i]):
                mae_s = max(0.0, fwd_max_h - hc[i])
                mfe_s = max(0.0, hc[i] - fwd_min_l)
                if (mae_s <= 0.25 * curr_adr) and (mfe_s >= 1.20 * curr_adr) and (mfe_s >= 1.5 * max(0.15 * curr_adr, mae_s)):
                    is_ll_ceiling[i] = 1

    df["is_hl_floor"] = is_hl_floor
    df["is_ll_ceiling"] = is_ll_ceiling
    return df


HL_LOW_AT_EXTREME_COLS = [
    "dist_above_prev_l_atr",
    "rsi14_low",
    "rsi9_low",
    "rsi5_low",
    "prev_rsi14",
    "prev_rsi14_low",
    "inv_rsi25_overshoot_atr",
    "inv_rsi5_20_overshoot_atr",
    "hit_inv_os25",
    "ext_ema8_lo_atr",
    "ext_ema10_lo_atr",
    "ext_ema20_lo_atr",
    "ext_sma50_lo_atr",
    "kiss_rising_ema10_atr",
    "kiss_rising_ema20_atr",
    "kiss_rising_sma50_atr",
    "kiss_vwap_from_above_atr",
    "min_support_kiss_atr",
    "dist_above_40b_low_atr",
    "pullback_retracement_40b",
    "ema20_slope5_atr",
    "sma50_slope10_atr",
    "drop_lo_3b_atr",
    "drop_lo_5b_atr",
    "sin_tod",
    "cos_tod",
    "day_of_week",
    "session_id",
    "is_rth",
    "is_ny_open_drive",
    "dist_rth_vwap_lo_atr",
    "dist_on_low_atr",
    "daily_rsi14_low",
    "mtf_os_confluence",
    "is_uptrend_regime",
]

HL_LOW_FULL_BAR_COLS = HL_LOW_AT_EXTREME_COLS + [
    "bar_range_atr",
    "close_pos_in_bar",
    "lower_wick_frac",
    "body_signed_atr",
    "rvol_raw",
    "tod_rvol",
    "m1_vol_delta_frac",
    "m1_vol_bot25_frac",
    "m1_low_time_frac",
    "m1_up_bar_frac",
]

LL_HIGH_AT_EXTREME_COLS = [
    "dist_below_prev_h_atr",
    "rsi14_high",
    "rsi9_high",
    "rsi5_high",
    "prev_rsi14",
    "prev_rsi14_high",
    "inv_rsi75_overshoot_atr",
    "inv_rsi5_80_overshoot_atr",
    "hit_inv_ob75",
    "ext_ema8_hi_atr",
    "ext_ema10_hi_atr",
    "ext_ema20_hi_atr",
    "ext_sma50_hi_atr",
    "kiss_falling_ema10_atr",
    "kiss_falling_ema20_atr",
    "kiss_falling_sma50_atr",
    "kiss_vwap_from_below_atr",
    "min_overhead_kiss_atr",
    "dist_below_40b_high_atr",
    "bounce_retracement_40b",
    "ema20_slope5_atr",
    "sma50_slope10_atr",
    "thrust_hi_3b_atr",
    "thrust_hi_5b_atr",
    "sin_tod",
    "cos_tod",
    "day_of_week",
    "session_id",
    "is_rth",
    "is_ny_open_drive",
    "dist_rth_vwap_hi_atr",
    "dist_on_high_atr",
    "daily_rsi14_high",
    "mtf_ob_confluence",
    "is_uptrend_regime",
]

LL_HIGH_FULL_BAR_COLS = LL_HIGH_AT_EXTREME_COLS + [
    "bar_range_atr",
    "close_pos_in_bar",
    "upper_wick_frac",
    "body_signed_atr",
    "fade_from_high_atr",
    "rvol_raw",
    "tod_rvol",
    "m1_vol_delta_frac",
    "m1_vol_top25_frac",
    "m1_high_time_frac",
]


def _fit_dual_model(
    df_train: pd.DataFrame,
    label_col: str,
    at_ext_cols: List[str],
    full_cols: List[str],
) -> Dict[str, Any]:
    """Fits Sub-Model A, Sub-Model B, Blended Ensemble, and Isotonic Calibrators."""
    tr_cal_mask = df_train.index >= pd.Timestamp(CAL_START)
    if tr_cal_mask.sum() >= 150:
        tr_core = df_train[~tr_cal_mask]
        tr_cal = df_train[tr_cal_mask]
    else:
        tr_core = df_train.iloc[: int(len(df_train) * 0.85)]
        tr_cal = df_train.iloc[int(len(df_train) * 0.85) :]

    y_core = tr_core[label_col].to_numpy(dtype=int)
    pos_rate = max(0.01, float(y_core.mean()))
    spw_fb = float(np.clip((1.0 - pos_rate) / max(pos_rate, 1e-4) * 0.50, 1.4, 5.0))
    spw_ex = float(np.clip((1.0 - pos_rate) / max(pos_rate, 1e-4) * 0.85, 2.0, 7.5))

    def _fit_pair(X_df: pd.DataFrame, y_arr: np.ndarray, spw_val: float):
        X_clean = X_df.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        m_lgb = lgb.LGBMClassifier(
            n_estimators=220,
            learning_rate=0.035,
            num_leaves=31,
            max_depth=6,
            min_child_samples=40,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=spw_val,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )
        m_xgb = XGBClassifier(
            n_estimators=200,
            learning_rate=0.035,
            max_depth=5,
            min_child_weight=30,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=spw_val,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
            verbosity=0,
        )
        m_lgb.fit(X_clean, y_arr)
        m_xgb.fit(X_clean, y_arr)
        return m_lgb, m_xgb

    lgb_ex_c, xgb_ex_c = _fit_pair(tr_core[at_ext_cols], y_core, spw_ex)
    lgb_fb_c, xgb_fb_c = _fit_pair(tr_core[full_cols], y_core, spw_fb)

    X_cal_ex = tr_cal[at_ext_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    X_cal_fb = tr_cal[full_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    y_cal = tr_cal[label_col].to_numpy(dtype=int)

    p_ex_cal = 0.55 * lgb_ex_c.predict_proba(X_cal_ex)[:, 1] + 0.45 * xgb_ex_c.predict_proba(X_cal_ex)[:, 1]
    p_fb_cal = 0.55 * lgb_fb_c.predict_proba(X_cal_fb)[:, 1] + 0.45 * xgb_fb_c.predict_proba(X_cal_fb)[:, 1]
    p_dual_cal = 0.35 * p_ex_cal + 0.65 * p_fb_cal

    iso_dual = IsotonicRegression(y_min=0.01, y_max=0.96, out_of_bounds="clip")
    iso_dual.fit(p_dual_cal, y_cal)

    iso_ex = IsotonicRegression(y_min=0.01, y_max=0.96, out_of_bounds="clip")
    iso_ex.fit(p_ex_cal, y_cal)

    # Refit trees on full 8-year training window
    y_all = df_train[label_col].to_numpy(dtype=int)
    lgb_ex, xgb_ex = _fit_pair(df_train[at_ext_cols], y_all, spw_ex)
    lgb_fb, xgb_fb = _fit_pair(df_train[full_cols], y_all, spw_fb)

    imp = pd.Series(lgb_fb.feature_importances_, index=full_cols).sort_values(ascending=False)
    top_features = [{"feature": k, "importance": int(v)} for k, v in imp.head(10).items()]

    return {
        "lgb_extreme": lgb_ex,
        "xgb_extreme": xgb_ex,
        "lgb_full": lgb_fb,
        "xgb_full": xgb_fb,
        "iso_dual": iso_dual,
        "iso_extreme": iso_ex,
        "at_extreme_cols": at_ext_cols,
        "full_bar_cols": full_cols,
        "top_features": top_features,
    }


def score_opposite_bundle(
    df: pd.DataFrame, bundle: Dict[str, Any], cand_col: str
) -> Tuple[np.ndarray, np.ndarray]:
    """Scores dataframe with trained bundle, returning (prob_dual_cal, prob_extreme_cal)."""
    ex_cols = bundle["at_extreme_cols"]
    fb_cols = bundle["full_bar_cols"]

    X_ex = df[ex_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    X_fb = df[fb_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)

    p_ex_raw = 0.55 * bundle["lgb_extreme"].predict_proba(X_ex)[:, 1] + 0.45 * bundle["xgb_extreme"].predict_proba(X_ex)[:, 1]
    p_fb_raw = 0.55 * bundle["lgb_full"].predict_proba(X_fb)[:, 1] + 0.45 * bundle["xgb_full"].predict_proba(X_fb)[:, 1]
    p_dual_raw = 0.35 * p_ex_raw + 0.65 * p_fb_raw

    p_dual_iso = bundle["iso_dual"].predict(p_dual_raw)
    p_ex_iso = bundle["iso_extreme"].predict(p_ex_raw)

    p_dual_final = np.clip(0.55 * p_dual_raw + 0.45 * p_dual_iso, 0.0, 0.98)
    p_ex_final = np.clip(0.72 * p_ex_raw + 0.28 * p_ex_iso, 0.0, 0.98)

    mask = df[cand_col].to_numpy(dtype=bool)
    return (
        np.where(mask, p_dual_final, 0.0),
        np.where(mask, p_ex_final, 0.0),
    )


def evaluate_opposite_oos(oos_df: pd.DataFrame, prob_col: str, label_col: str, cand_col: str) -> Dict[str, Any]:
    """Calculates empirical OOS ROC-AUC, PR-AUC, and threshold precisions."""
    cand_mask = oos_df[cand_col].to_numpy(dtype=bool)
    sub = oos_df[cand_mask].copy()
    y_true = sub[label_col].to_numpy(dtype=int)
    y_score = sub[prob_col].to_numpy(dtype=np.float64)

    if len(y_true) == 0 or y_true.sum() == 0:
        return {"roc_auc": 0.5, "pr_auc": 0.0, "thresholds": {}}

    roc = float(roc_auc_score(y_true, y_score))
    pr = float(average_precision_score(y_true, y_score))
    base_rate = float(y_true.mean())

    thresholds: Dict[str, Any] = {}
    for thr in (0.40, 0.50, 0.60, 0.70):
        preds = y_score >= thr
        n_hits = int(preds.sum())
        prec = float(precision_score(y_true, preds, zero_division=0.0) * 100.0)
        rec = float(recall_score(y_true, preds, zero_division=0.0) * 100.0)
        thresholds[str(int(thr * 100))] = {
            "n_signals": n_hits,
            "precision_pct": round(prec, 1),
            "recall_pct": round(rec, 1),
            "lift_over_base": round(prec / max(1e-4, base_rate * 100.0), 2),
        }

    return {
        "n_candidates": len(sub),
        "n_positives": int(y_true.sum()),
        "base_rate_pct": round(base_rate * 100.0, 1),
        "roc_auc": round(roc, 4),
        "pr_auc": round(pr, 4),
        "thresholds": thresholds,
    }


def main():
    t0 = time.time()
    print("==================================================================")
    print("Training Opposite Candle Pivot Models (NQ 15m, 1h, 4h)")
    print("==================================================================")
    print("Loading 10-year 1-minute NQ futures dataset...")
    df_1m = nq_ml_engine.load_nq_1m_base(start_date=STUDY_START, include_live_tail=False)
    print(f"Loaded {len(df_1m):,} bars in {time.time()-t0:.1f}s")

    all_models: Dict[str, Any] = {}
    all_results: Dict[str, Any] = {
        "generated_at": pd.Timestamp.now().isoformat(),
        "timeframes": {},
    }

    for tf in TIMEFRAMES:
        t_tf = time.time()
        print(f"\n------------------------------------------------------------------")
        print(f"Timeframe: {tf}")
        print(f"------------------------------------------------------------------")
        bars = nq_ml_engine.resample_nq_with_1m_microstructure(df_1m, tf)
        feats = nq_ml_engine.compute_nq_intraday_features(bars, tf)
        labeled = label_opposite_pivots(feats, fwd_k=6 if tf != "4h" else 4)

        labeled = labeled.iloc[150:].copy()
        train_df = labeled[labeled.index < pd.Timestamp(TRAIN_CUTOFF)].copy()
        oos_df = labeled[(labeled.index >= pd.Timestamp(OOS_START)) & (labeled.index <= pd.Timestamp(OOS_END))].copy()

        print(f"  Bars: Train={len(train_df):,} | OOS={len(oos_df):,}")

        # 1. Fit Higher-Low Floor Model
        tr_hl = train_df[train_df["is_cand_hl_low"]].copy()
        print(f"  Training Higher-Low Floor Model on {len(tr_hl):,} candidates ({tr_hl['is_hl_floor'].sum():,} positives)...")
        hl_bundle = _fit_dual_model(tr_hl, "is_hl_floor", HL_LOW_AT_EXTREME_COLS, HL_LOW_FULL_BAR_COLS)

        # 2. Fit Lower-Low Ceiling Model
        tr_ll = train_df[train_df["is_cand_ll_high"]].copy()
        print(f"  Training Lower-Low Ceiling Model on {len(tr_ll):,} candidates ({tr_ll['is_ll_ceiling'].sum():,} positives)...")
        ll_bundle = _fit_dual_model(tr_ll, "is_ll_ceiling", LL_HIGH_AT_EXTREME_COLS, LL_HIGH_FULL_BAR_COLS)

        # Score OOS
        p_hl_dual, p_hl_ex = score_opposite_bundle(oos_df, hl_bundle, "is_cand_hl_low")
        p_ll_dual, p_ll_ex = score_opposite_bundle(oos_df, ll_bundle, "is_cand_ll_high")
        oos_df["prob_hl_floor"] = p_hl_dual
        oos_df["prob_hl_floor_extreme"] = p_hl_ex
        oos_df["prob_ll_ceiling"] = p_ll_dual
        oos_df["prob_ll_ceiling_extreme"] = p_ll_ex

        # Evaluate OOS
        eval_hl_dual = evaluate_opposite_oos(oos_df, "prob_hl_floor", "is_hl_floor", "is_cand_hl_low")
        eval_hl_ex = evaluate_opposite_oos(oos_df, "prob_hl_floor_extreme", "is_hl_floor", "is_cand_hl_low")

        eval_ll_dual = evaluate_opposite_oos(oos_df, "prob_ll_ceiling", "is_ll_ceiling", "is_cand_ll_high")
        eval_ll_ex = evaluate_opposite_oos(oos_df, "prob_ll_ceiling_extreme", "is_ll_ceiling", "is_cand_ll_high")

        print(f"  [{tf} OOS Higher-Low Floor] ROC-AUC: {eval_hl_dual['roc_auc']:.4f} (PR-AUC: {eval_hl_dual['pr_auc']:.4f}) | Base Rate: {eval_hl_dual['base_rate_pct']}%")
        print(f"    @60% Thr: {eval_hl_dual['thresholds'].get('60', {}).get('precision_pct', 0.0)}% Precision (Lift: {eval_hl_dual['thresholds'].get('60', {}).get('lift_over_base', 0.0)}x)")
        print(f"    At-Extreme Touch ROC-AUC: {eval_hl_ex['roc_auc']:.4f}")

        print(f"  [{tf} OOS Lower-Low Ceiling] ROC-AUC: {eval_ll_dual['roc_auc']:.4f} (PR-AUC: {eval_ll_dual['pr_auc']:.4f}) | Base Rate: {eval_ll_dual['base_rate_pct']}%")
        print(f"    @60% Thr: {eval_ll_dual['thresholds'].get('60', {}).get('precision_pct', 0.0)}% Precision (Lift: {eval_ll_dual['thresholds'].get('60', {}).get('lift_over_base', 0.0)}x)")
        print(f"    At-Extreme Touch ROC-AUC: {eval_ll_ex['roc_auc']:.4f}")

        all_models[tf] = {
            "hl_floor": hl_bundle,
            "ll_ceiling": ll_bundle,
        }
        all_results["timeframes"][tf] = {
            "higher_low_floor": {
                "dual_metrics": eval_hl_dual,
                "extreme_metrics": eval_hl_ex,
                "top_features": hl_bundle["top_features"],
            },
            "lower_low_ceiling": {
                "dual_metrics": eval_ll_dual,
                "extreme_metrics": eval_ll_ex,
                "top_features": ll_bundle["top_features"],
            },
        }

    # Persist separately (zero overwriting of existing models)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(all_models, MODELS_OPPOSITE_PATH)
    with open(RESULTS_JSON_PATH, "w") as f:
        json.dump(all_results, f, indent=2)

    print("\n==================================================================")
    print(f"Successfully saved opposite pivot models to: {MODELS_OPPOSITE_PATH}")
    print(f"Saved OOS evaluation report to: {RESULTS_JSON_PATH}")
    print(f"Total pipeline completed in {time.time()-t0:.1f}s")
    print("==================================================================")


if __name__ == "__main__":
    main()
