"""Long-Horizon Contraction Ranker & ML Benchmark (Study 1B).

Implements the approved STUDY spec:
`specs/2026-12-02-long-horizon-contraction-study-1b.md`

Reuses strictly causal features & forward targets from:
`data/simulations/contraction_study_v1.parquet`
"""
from __future__ import annotations

import argparse
import json
import math
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

import config
import datastore
import trendlab
import study_contractions_v1 as sc1

warnings.filterwarnings("ignore", category=RuntimeWarning)

PARQUET_PATH = Path(config.DATA_DIR) / "simulations" / "contraction_study_v1.parquet"
LGBM_COLS = [
    "bbw_pct_125",
    "vpr_yz_252",
    "squeeze_ratio",
    "squeeze_bars",
    "tl_env_width_ratio",
    "vov_10",
    "vol_pct_60",
    "ribbon_spread_atr",
    "chop14",
]


# ---------------------------------------------------------------------------
# Long-Horizon Feature Block & Transparent Geometric Ranker (S_LH)
# ---------------------------------------------------------------------------

def compute_lh_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Compute the 5 orthogonal long-horizon compression features and transparent S_LH."""
    out = df.copy()
    f_bbw = np.where(np.isfinite(out["bbw_pct_125"]), np.clip(1.0 - out["bbw_pct_125"].to_numpy(dtype=np.float64), 0.0, 1.0), 0.0)
    f_vpr = np.where(np.isfinite(out["vpr_yz_252"]), np.clip(1.0 - out["vpr_yz_252"].to_numpy(dtype=np.float64), 0.0, 1.0), 0.0)

    sqz_r = out["squeeze_ratio"].to_numpy(dtype=np.float64)
    sqz_b = out["squeeze_bars"].to_numpy(dtype=np.float64)
    s_sqz_lvl = sc1._ramp(sqz_r, 0.60, 1.25, invert=True)
    sqz_mat = np.where(
        sqz_b <= 0,
        0.0,
        np.where(sqz_b <= 20, np.minimum(1.0, 0.45 + 0.0275 * sqz_b), np.where(sqz_b <= 35, 1.0, 0.90)),
    )
    f_sqz = np.maximum(0.65 * s_sqz_lvl + 0.35 * sqz_mat, s_sqz_lvl)

    s_env = sc1._ramp(out["tl_env_width_ratio"].to_numpy(dtype=np.float64), 0.30, 0.95, invert=True)
    s_vov = sc1._ramp(out["vov_10"].to_numpy(dtype=np.float64), 0.30, 0.85, invert=True)
    f_geom = 0.50 * s_env + 0.50 * s_vov

    f_vol = np.where(np.isfinite(out["vol_pct_60"]), np.clip(1.0 - out["vol_pct_60"].to_numpy(dtype=np.float64), 0.0, 1.0), 0.0)

    eps = sc1.PILLAR_EPS
    s_lh_raw = 100.0 * (
        (np.maximum(f_bbw, eps) ** 0.25)
        * (np.maximum(f_vpr, eps) ** 0.25)
        * (np.maximum(f_sqz, eps) ** 0.20)
        * (np.maximum(f_geom, eps) ** 0.15)
        * (np.maximum(f_vol, eps) ** 0.15)
    )
    gate = out["pre_bo_gate"].to_numpy(dtype=bool)
    out["f_bbw"] = f_bbw
    out["f_vpr"] = f_vpr
    out["f_sqz"] = f_sqz
    out["f_geom"] = f_geom
    out["f_vol"] = f_vol
    out["f_rib"] = sc1._ramp(out["ribbon_spread_atr"].to_numpy(dtype=np.float64), 0.40, 2.00, invert=True) if "ribbon_spread_atr" in out.columns else 0.0
    out["f_chop"] = sc1._ramp(out["chop14"].to_numpy(dtype=np.float64), 48.0, 68.0, invert=False) if "chop14" in out.columns else 0.0
    out["s_lh"] = np.where(gate, s_lh_raw, np.minimum(s_lh_raw, 15.0))
    return out


# ---------------------------------------------------------------------------
# Purged Chronological Block CV with Embargo
# ---------------------------------------------------------------------------

def purged_block_cv_splits(
    td_idx: np.ndarray,
    n_folds: int = 5,
    embargo_td: int = 15,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Split rows into chronological validation blocks with >= embargo_td separation."""
    uniq_td = np.sort(np.unique(td_idx))
    if len(uniq_td) < n_folds:
        raise ValueError("Not enough unique trading days for requested folds.")
    fold_bounds = np.array_split(uniq_td, n_folds)
    splits: List[Tuple[np.ndarray, np.ndarray]] = []
    for fb in fold_bounds:
        vmin = int(fb[0])
        vmax = int(fb[-1])
        val_mask = (td_idx >= vmin) & (td_idx <= vmax)
        tr_mask = (td_idx < vmin - embargo_td) | (td_idx > vmax + embargo_td)
        splits.append((np.flatnonzero(tr_mask), np.flatnonzero(val_mask)))
    return splits


# ---------------------------------------------------------------------------
# IS-Only Ridge & Purged LightGBM Training (Frozen Before Touching OOS)
# ---------------------------------------------------------------------------

def fit_is_models_and_score(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Train Ridge & shallow LightGBM strictly on IS (2017-2022) and score entire dataset."""
    out = compute_lh_scores(df)

    # Derived 20d targets + Study 1 frozen S_Calibrated_IS
    out["explosive_hit_20"] = out["fwd_exc_20"] >= 5.0
    out["fwd_exc_pct_20"] = np.where(
        out["close"] > sc1.EPS, out["fwd_exc_20"] * out["adr20_abs"] / out["close"] * 100.0, np.nan
    )
    out["hit_15pct_20d"] = out["fwd_exc_pct_20"] >= 15.0

    p1 = np.maximum(out["p1_vol"].to_numpy(dtype=np.float64), sc1.PILLAR_EPS)
    gate = out["pre_bo_gate"].to_numpy(dtype=bool)
    out["s_calibrated_is"] = np.where(gate, 100.0 * p1, np.minimum(100.0 * p1, 15.0))

    # Map td_idx globally
    uniq_dates = np.sort(out["date"].unique())
    td_map = {d: i for i, d in enumerate(uniq_dates)}
    out["td_idx"] = out["date"].map(td_map).astype(np.int64)

    is_train_mask = (
        (out["date"] <= pd.Timestamp("2022-12-31"))
        & out["vel_gate_pass"].fillna(False)
        & out["pre_bo_gate"].fillna(False)
        & out["vol_exp_5"].notna()
        & out["fwd_exc_10"].notna()
        & out["fwd_exc_20"].notna()
    ).to_numpy(dtype=bool)

    train_df = out.iloc[is_train_mask].reset_index(drop=True)

    # --- Model B: IS Ridge Ranker ---
    ridge_cols = ["f_bbw", "f_vpr", "f_sqz", "f_geom", "f_vol", "f_rib", "f_chop"]
    X_tr_r = train_df[ridge_cols].fillna(0.0).to_numpy(dtype=np.float64)
    ve5_log = np.log(np.clip(train_df["vol_exp_5"].to_numpy(dtype=np.float64), 0.2, 5.0))
    fe10_c = np.clip(train_df["fwd_exc_10"].to_numpy(dtype=np.float64), 0.0, 15.0)
    fe20_c = np.clip(train_df["fwd_exc_20"].to_numpy(dtype=np.float64), 0.0, 25.0)

    def _z(a: np.ndarray) -> np.ndarray:
        sd = float(np.std(a))
        return (a - float(np.mean(a))) / sd if sd > 1e-9 else np.zeros_like(a)

    y_ridge = _z(ve5_log) + _z(fe10_c) + _z(fe20_c)
    scaler = StandardScaler()
    X_tr_rs = scaler.fit_transform(X_tr_r)
    ridge = Ridge(alpha=100.0, random_state=42)
    ridge.fit(X_tr_rs, y_ridge)

    raw_tr_pred = ridge.predict(X_tr_rs)
    q01, q99 = float(np.quantile(raw_tr_pred, 0.01)), float(np.quantile(raw_tr_pred, 0.99))

    X_all_r = scaler.transform(out[ridge_cols].fillna(0.0).to_numpy(dtype=np.float64))
    pred_all_r = ridge.predict(X_all_r)
    r_scaled = np.clip((pred_all_r - q01) / max(q99 - q01, 1e-6), 0.0, 1.0) * 100.0
    out["s_lh_ridge"] = np.where(gate, r_scaled, np.minimum(r_scaled, 15.0))

    ridge_coefs = {c: float(w) for c, w in zip(ridge_cols, ridge.coef_)}

    # --- Model C: IS Shallow LightGBM with Purged 5-Fold CV (15-td embargo) ---
    X_tr_g = train_df[LGBM_COLS].to_numpy(dtype=np.float64)
    X_all_g = out[LGBM_COLS].to_numpy(dtype=np.float64)
    td_tr = train_df["td_idx"].to_numpy(dtype=np.int64)
    splits = purged_block_cv_splits(td_tr, n_folds=5, embargo_td=15)

    n_trees_grid = [40, 80, 120, 180, 250]
    lgbm_info: Dict[str, Any] = {}
    probs: Dict[str, np.ndarray] = {}

    for targ_col in ["explosive_hit_10", "explosive_hit_20"]:
        y_bin = train_df[targ_col].to_numpy(dtype=np.int32)
        oof_preds = {nt: np.full(len(train_df), np.nan, dtype=np.float64) for nt in n_trees_grid}
        for tr_idx, va_idx in splits:
            clf = lgb.LGBMClassifier(
                n_estimators=max(n_trees_grid),
                learning_rate=0.05,
                max_depth=3,
                num_leaves=7,
                min_child_samples=500,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                reg_lambda=5.0,
                random_state=42,
                n_jobs=6,
                verbose=-1,
            )
            clf.fit(X_tr_g[tr_idx], y_bin[tr_idx])
            for nt in n_trees_grid:
                oof_preds[nt][va_idx] = clf.predict_proba(X_tr_g[va_idx], num_iteration=nt)[:, 1]

        best_nt = 80
        best_auc = -1.0
        auc_by_nt: Dict[int, float] = {}
        for nt in n_trees_grid:
            m_ok = np.isfinite(oof_preds[nt])
            auc_val = float(roc_auc_score(y_bin[m_ok], oof_preds[nt][m_ok]))
            auc_by_nt[nt] = auc_val
            if auc_val > best_auc:
                best_auc = auc_val
                best_nt = nt

        final_clf = lgb.LGBMClassifier(
            n_estimators=best_nt,
            learning_rate=0.05,
            max_depth=3,
            num_leaves=7,
            min_child_samples=500,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=5.0,
            random_state=42,
            n_jobs=6,
            verbose=-1,
        )
        final_clf.fit(X_tr_g, y_bin)
        probs[targ_col] = final_clf.predict_proba(X_all_g)[:, 1]
        gains = final_clf.booster_.feature_importance(importance_type="gain")
        gain_tot = max(float(np.sum(gains)), 1e-9)
        lgbm_info[targ_col] = {
            "best_n_estimators": best_nt,
            "is_purged_cv_auc": best_auc,
            "auc_by_nt": auc_by_nt,
            "gain_pct": {c: float(g / gain_tot * 100.0) for c, g in zip(LGBM_COLS, gains)},
        }

    lgbm_raw = 50.0 * (probs["explosive_hit_10"] + probs["explosive_hit_20"])
    out["s_lh_lgbm"] = np.where(gate, lgbm_raw, np.minimum(lgbm_raw, 15.0))

    # --- Ablation 2: Institutional Accumulation Context ---
    accum_bull = (
        0.40 * sc1._ramp(out["cmf_20"].to_numpy(dtype=np.float64), -0.15, 0.25)
        + 0.35 * sc1._ramp(out["ibs_5"].to_numpy(dtype=np.float64), 0.35, 0.70)
        + 0.25 * sc1._ramp(out["udv_20"].to_numpy(dtype=np.float64), 0.80, 1.80)
    )
    accum_sym = (
        0.50 * sc1._ramp(np.abs(out["cmf_20"].to_numpy(dtype=np.float64)), 0.02, 0.25)
        + 0.50 * sc1._ramp(np.abs(out["ibs_5"].to_numpy(dtype=np.float64) - 0.5), 0.02, 0.22)
    )
    out["s_lh_bull_accum"] = np.where(gate, 0.75 * out["s_lh"] + 25.0 * accum_bull, out["s_lh"])
    out["s_lh_sym_accum"] = np.where(gate, 0.75 * out["s_lh"] + 25.0 * accum_sym, out["s_lh"])

    # OOS LightGBM AUCs for diagnostic transparency
    oos_m = (
        (out["date"] >= pd.Timestamp("2023-01-01"))
        & out["vel_gate_pass"].fillna(False)
        & out["pre_bo_gate"].fillna(False)
        & out["fwd_exc_10"].notna()
        & out["fwd_exc_20"].notna()
    ).to_numpy(dtype=bool)
    lgbm_info["oos_auc_10d"] = float(roc_auc_score(out.loc[oos_m, "explosive_hit_10"].to_numpy(int), probs["explosive_hit_10"][oos_m]))
    lgbm_info["oos_auc_20d"] = float(roc_auc_score(out.loc[oos_m, "explosive_hit_20"].to_numpy(int), probs["explosive_hit_20"][oos_m]))

    return out, {"ridge_coefs": ridge_coefs, "lgbm_info": lgbm_info}


# ---------------------------------------------------------------------------
# Extended Evaluation Helpers (10d + 20d Horizons)
# ---------------------------------------------------------------------------

def _eval_daily_top_k_v1b(
    df_sub: pd.DataFrame,
    score_col: str,
    k: int = 20,
    ascending: bool = False,
    filter_col: Optional[str] = None,
) -> Dict[str, Any]:
    cols = [
        "date", score_col, "vol_exp_5", "fwd_exc_10", "fwd_exc_20",
        "fwd_exc_10_rng5", "explosive_hit_10", "explosive_hit_20", "hit_15pct_20d",
    ]
    if filter_col:
        cols.append(filter_col)
    sub = df_sub[cols].dropna(subset=[score_col, "vol_exp_5", "fwd_exc_10", "fwd_exc_20"]).copy()
    if filter_col:
        sub = sub[sub[filter_col] == 1]
    if len(sub) < 100:
        return {}
    sub = sub.sort_values(["date", score_col], ascending=[True, ascending])
    top = sub.groupby("date", sort=False).head(k)
    n_days = int(top["date"].nunique())
    return {
        "n_days": n_days,
        "avg_per_day": float(len(top) / max(1, n_days)),
        "med_ve5": float(top["vol_exp_5"].median()),
        "med_fe10": float(top["fwd_exc_10"].median()),
        "hit_3x_10d": float(top["explosive_hit_10"].mean() * 100.0),
        "med_fe20": float(top["fwd_exc_20"].median()),
        "hit_5x_20d": float(top["explosive_hit_20"].mean() * 100.0),
        "hit_15pct_20d": float(top["hit_15pct_20d"].mean() * 100.0),
        "med_fe10_rng5": float(top["fwd_exc_10_rng5"].median()),
        "dead_pct": float((top["fwd_exc_10"] < 1.5).mean() * 100.0),
    }


def _eval_dedup_v1b(df_sub: pd.DataFrame, score_col: str, cooldown_td: int = 10) -> Dict[str, Any]:
    cols = ["date", "symbol", "td_idx", score_col, "vol_exp_5", "fwd_exc_10", "fwd_exc_20", "explosive_hit_10", "explosive_hit_20"]
    sub = df_sub[cols].dropna().copy()
    sub["pct_rank"] = sub.groupby("date")[score_col].rank(pct=True, method="average")
    sub = sub.sort_values(["symbol", "td_idx"]).reset_index(drop=True)
    m_top = (sub["pct_rank"] >= 0.90).to_numpy()
    m_all = np.ones(len(sub), dtype=bool)
    res: Dict[str, Any] = {}
    for name, m in [("top10", m_top), ("all", m_all)]:
        kd = sc1._cooldown_dedup_mask(sub, m, cooldown_td=cooldown_td)
        blk = sub.iloc[kd]
        res[name] = {
            "n": int(len(blk)),
            "med_ve5": float(blk["vol_exp_5"].median()),
            "med_fe10": float(blk["fwd_exc_10"].median()),
            "hit_3x_10d": float(blk["explosive_hit_10"].mean() * 100.0),
            "med_fe20": float(blk["fwd_exc_20"].median()),
            "hit_5x_20d": float(blk["explosive_hit_20"].mean() * 100.0),
            "dead_pct": float((blk["fwd_exc_10"] < 1.5).mean() * 100.0),
        }
    return res


def sample_kc1b_charts(df: pd.DataFrame, n_charts: int = 20) -> pd.DataFrame:
    """Sample 20 deduplicated Top-ranked S_LH charts from 2025-2026."""
    pool = df[
        (df["date"] >= pd.Timestamp("2025-01-01"))
        & (df["vel_gate_pass"])
        & (df["pre_bo_gate"])
        & (df["s_lh"] >= df["s_lh"].quantile(0.985))
    ].sort_values("s_lh", ascending=False)

    picked: List[pd.Series] = []
    seen_syms: set[str] = set()
    for _, row in pool.iterrows():
        sym = str(row["symbol"])
        if sym in seen_syms:
            continue
        picked.append(row)
        seen_syms.add(sym)
        if len(picked) >= n_charts:
            break
    return pd.DataFrame(picked).reset_index(drop=True)


def render_kc1b_contact_sheets(top_df: pd.DataFrame, artifact_dir: Path) -> List[Path]:
    """Render 4 blind dark-theme contact sheets (20 charts) showing BB vs KC + OLS envelopes."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    artifact_dir.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []
    cache: Dict[str, pd.DataFrame] = {}

    def _get_bars(sym: str) -> pd.DataFrame:
        if sym not in cache:
            cache[sym] = datastore.load_bars(sym)
        return cache[sym]

    for page_idx, start in enumerate(range(0, len(top_df), 5), start=1):
        chunk = top_df.iloc[start : start + 5]
        n_c = len(chunk)
        fig = plt.figure(figsize=(14, 3.35 * max(1, n_c)), facecolor="#0e1117")
        gs = fig.add_gridspec(n_c, 1, hspace=0.46)

        for idx in range(n_c):
            row = chunk.iloc[idx]
            sym = str(row["symbol"])
            dt = pd.Timestamp(row["date"])
            raw = _get_bars(sym).copy()
            raw.index = pd.to_datetime(raw.index).normalize()
            raw = raw[~raw.index.duplicated(keep="last")].sort_index()
            raw_le = raw[raw.index <= dt].copy()

            # Strictly causal indicators up to dt
            c_s = raw_le["close"].astype(float)
            h_s = raw_le["high"].astype(float)
            l_s = raw_le["low"].astype(float)
            tr_s = np.maximum(h_s - l_s, np.maximum((h_s - c_s.shift(1)).abs(), (l_s - c_s.shift(1)).abs()))
            atr20 = pd.Series(sc1._wilder_rma(tr_s.to_numpy(dtype=np.float64), 20), index=raw_le.index)
            sma20 = c_s.rolling(20, min_periods=10).mean()
            std20 = c_s.rolling(20, min_periods=10).std(ddof=0)

            raw_le["bb_u"] = sma20 + 2.0 * std20
            raw_le["bb_l"] = sma20 - 2.0 * std20
            raw_le["kc_u"] = sma20 + 1.5 * atr20
            raw_le["kc_l"] = sma20 - 1.5 * atr20
            raw_le["ema8"] = c_s.ewm(span=8, adjust=False).mean()
            raw_le["ema12"] = c_s.ewm(span=12, adjust=False).mean()
            raw_le["ema16"] = c_s.ewm(span=16, adjust=False).mean()
            raw_le["ema21"] = c_s.ewm(span=21, adjust=False).mean()
            raw_le["sma50"] = c_s.rolling(50, min_periods=20).mean()

            sub = raw_le.tail(65)
            sub_gs = gs[idx].subgridspec(2, 1, height_ratios=[3.6, 1.0], hspace=0.05)
            ax = fig.add_subplot(sub_gs[0])
            axv = fig.add_subplot(sub_gs[1], sharex=ax)
            for a in (ax, axv):
                a.set_facecolor("#131722")
                a.tick_params(colors="#9ca3af", labelsize=7)
                for sp in a.spines.values():
                    sp.set_color("#2a2e39")

            xs = np.arange(len(sub))
            op = sub["open"].to_numpy(float)
            hi = sub["high"].to_numpy(float)
            lo = sub["low"].to_numpy(float)
            cl = sub["close"].to_numpy(float)
            vo = sub["volume"].to_numpy(float)

            for k in range(len(sub)):
                col = "#26a69a" if cl[k] >= op[k] else "#ef5350"
                ax.plot([xs[k], xs[k]], [lo[k], hi[k]], color=col, linewidth=0.9, zorder=2)
                b_lo = min(op[k], cl[k])
                b_h = max(abs(cl[k] - op[k]), (hi[k] - lo[k]) * 0.03 + 1e-6)
                ax.add_patch(Rectangle((xs[k] - 0.32, b_lo), 0.64, b_h, facecolor=col, edgecolor=col, linewidth=0.5, zorder=3))
                axv.bar(xs[k], vo[k], width=0.65, color=col, alpha=0.65)

            # EMA ribbon + SMA50
            for rcol, rname in [("#f59e0b", "ema8"), ("#fbbf24", "ema12"), ("#a78bfa", "ema16"), ("#60a5fa", "ema21")]:
                ax.plot(xs, sub[rname].to_numpy(float), color=rcol, linewidth=0.75, alpha=0.80)
            ax.plot(xs, sub["sma50"].to_numpy(float), color="#e5e7eb", linewidth=0.95, linestyle="--", alpha=0.65)

            # BB (cyan dashed) vs KC (orange dotted)
            ax.plot(xs, sub["bb_u"].to_numpy(float), color="#22d3ee", linewidth=0.9, linestyle="--", alpha=0.8)
            ax.plot(xs, sub["bb_l"].to_numpy(float), color="#22d3ee", linewidth=0.9, linestyle="--", alpha=0.8)
            ax.plot(xs, sub["kc_u"].to_numpy(float), color="#fb923c", linewidth=0.85, linestyle=":", alpha=0.85)
            ax.plot(xs, sub["kc_l"].to_numpy(float), color="#fb923c", linewidth=0.85, linestyle=":", alpha=0.85)

            # Causal TrendLab OLS upper/lower envelope lines over trailing 35 bars
            try:
                p_idx, p_price, p_type, _ptag, p_conf = trendlab.pivots_conf(raw_le)
                n_all = len(raw_le)
                w_start_all = n_all - 35
                h_pts = [(ix - (n_all - len(sub)), float(pr)) for ix, pr, tp, cf in zip(p_idx, p_price, p_type, p_conf)
                         if tp == trendlab.PIVOT_HIGH and cf < n_all and ix >= w_start_all]
                l_pts = [(ix - (n_all - len(sub)), float(pr)) for ix, pr, tp, cf in zip(p_idx, p_price, p_type, p_conf)
                         if tp == trendlab.PIVOT_LOW and cf < n_all and ix >= w_start_all]
                if len(h_pts) >= 2 and len(l_pts) >= 2:
                    hx = np.array([p[0] for p in h_pts]); hp = np.array([p[1] for p in h_pts])
                    lx = np.array([p[0] for p in l_pts]); lp = np.array([p[1] for p in l_pts])
                    hs, hb = np.polyfit(hx, hp, 1)
                    ls, lb = np.polyfit(lx, lp, 1)
                    x_line = np.arange(max(0, len(sub) - 35), len(sub), dtype=float)
                    ax.plot(x_line, hs * x_line + hb, color="#e879f9", linewidth=1.2, alpha=0.9)
                    ax.plot(x_line, ls * x_line + lb, color="#e879f9", linewidth=1.2, alpha=0.9)
            except Exception:
                pass

            ax.axvline(xs[-1], color="#38bdf8", linewidth=0.8, linestyle="-.", alpha=0.6)
            ax.set_xlim(-1, len(sub) + 1.5)
            ax.grid(True, color="#1e222d", linewidth=0.5)
            axv.grid(True, color="#1e222d", linewidth=0.5)
            plt.setp(ax.get_xticklabels(), visible=False)
            tick_idx = xs[::10]
            axv.set_xticks(tick_idx)
            axv.set_xticklabels([sub.index[t].strftime("%m-%d") for t in tick_idx], fontsize=7)

            env_s = f"{row['tl_env_width_ratio']:.2f}" if np.isfinite(row["tl_env_width_ratio"]) else "N/A"
            title = (
                f"#{start + idx + 1} | {sym} | {dt.strftime('%Y-%m-%d')} | S_LH={row['s_lh']:.1f} LGBM={row['s_lh_lgbm']:.1f} | "
                f"ADR20={row['adr20_pct']:.1f}% BBWpct={row['bbw_pct_125']*100:.0f}% VPR252={row['vpr_yz_252']*100:.0f}% "
                f"Sqz={row['squeeze_ratio']:.2f}({int(row['squeeze_bars'])}b) EnvW={env_s} VolPct={row['vol_pct_60']*100:.0f}%"
            )
            ax.set_title(title, color="#f3f4f6", fontsize=8.8, loc="left", pad=4)

        fig.suptitle(
            f"KC-1B-1 Blind Visual Pre-Check (Page {page_idx}) — Bars [t-65..t] | BB(cyan) vs KC(orange) + OLS Env(violet)",
            color="#e5e7eb", fontsize=10.5, fontweight="bold", y=0.995,
        )
        out_p = artifact_dir / f"kc1b_precheck_page_{page_idx}.png"
        fig.savefig(out_p, dpi=140, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close(fig)
        saved.append(out_p)
    return saved


def _render_v1b_summary_charts(metrics: Dict[str, Any], oos_vel: pd.DataFrame, artifact_dir: Path) -> List[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paths: List[Path] = []
    # 1. OOS Top-20 Bar Comparison + Decile Monotonicity (10d & 20d)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), facecolor="#0e1117")
    for ax in axes:
        ax.set_facecolor("#131722")
        ax.tick_params(colors="#d1d5db", labelsize=8)
        for sp in ax.spines.values():
            sp.set_color("#2a2e39")
        ax.grid(True, color="#1e222d", linewidth=0.6)

    bar_models = [
        ("baseline", "Universe Base", "#6b7280"),
        ("lbr_trend_day_score", "LBR TrendDay", "#f87171"),
        ("dc_active", "DC Active", "#fb923c"),
        ("s_calibrated_is", "Study1 Cal(IS)", "#fbbf24"),
        ("s_lh", "S_LH (Rule)", "#38bdf8"),
        ("s_lh_ridge", "S_LH Ridge", "#c084fc"),
        ("s_lh_lgbm", "S_LH LGBM", "#34d399"),
    ]
    base_10 = metrics["topk_oos"]["baseline"]["hit_3x_10d"]
    base_20 = metrics["topk_oos"]["baseline"]["hit_5x_20d"]
    names = [m[1] for m in bar_models]
    h10 = [base_10 if m[0] == "baseline" else metrics["topk_oos"][m[0]]["top20"]["hit_3x_10d"] for m in bar_models]
    h20 = [base_20 if m[0] == "baseline" else metrics["topk_oos"][m[0]]["top20"]["hit_5x_20d"] for m in bar_models]
    cols_b = [m[2] for m in bar_models]
    xb = np.arange(len(names))
    axes[0].bar(xb - 0.18, h10, width=0.35, color=cols_b, alpha=0.95, label="10d Hit >=3x ADR20")
    axes[0].bar(xb + 0.18, h20, width=0.35, color=cols_b, alpha=0.55, edgecolor="#f3f4f6", linewidth=0.6, label="20d Hit >=5x ADR20")
    axes[0].axhline(base_10 + 5.0, color="#38bdf8", linestyle="--", linewidth=0.9, label="KC 10d (+5pp)")
    axes[0].axhline(base_20 + 6.0, color="#34d399", linestyle=":", linewidth=0.9, label="KC 20d (+6pp)")
    axes[0].set_xticks(xb)
    axes[0].set_xticklabels(names, rotation=25, ha="right", fontsize=7.5, color="#d1d5db")
    axes[0].set_title("OOS Top-20 Daily List Hit Rates (%)", color="#f3f4f6", fontsize=10)
    axes[0].legend(fontsize=7, facecolor="#131722", edgecolor="#2a2e39", labelcolor="#e5e7eb")

    dec_models = [
        ("s_lh", "S_LH (Rule)", "#38bdf8"),
        ("s_lh_ridge", "S_LH Ridge", "#c084fc"),
        ("s_lh_lgbm", "S_LH LGBM", "#34d399"),
        ("s_calibrated_is", "Study1 Cal(IS)", "#fbbf24"),
        ("lbr_trend_day_score", "LBR TrendDay", "#f87171"),
    ]
    sub = oos_vel[["date", "explosive_hit_10", "explosive_hit_20"] + [m[0] for m in dec_models]].dropna()
    for col, label, color in dec_models:
        dec = np.ceil(sub.groupby("date")[col].rank(pct=True) * 10.0).clip(1, 10).astype(int)
        grp = sub.groupby(dec).agg(h10=("explosive_hit_10", lambda s: s.mean() * 100.0), h20=("explosive_hit_20", lambda s: s.mean() * 100.0))
        axes[1].plot(grp.index, grp["h10"], marker="o", markersize=4, label=label, color=color, linewidth=1.8)
        axes[2].plot(grp.index, grp["h20"], marker="o", markersize=4, label=label, color=color, linewidth=1.8)

    axes[1].set_title("OOS 10d Hit (>=3x ADR20, %) by Decile", color="#f3f4f6", fontsize=10)
    axes[2].set_title("OOS 20d Hit (>=5x ADR20, %) by Decile", color="#f3f4f6", fontsize=10)
    for ax in (axes[1], axes[2]):
        ax.set_xticks(range(1, 11))
        ax.set_xlabel("Cross-Sectional Decile", color="#9ca3af", fontsize=8)
    axes[1].legend(fontsize=7.5, facecolor="#131722", edgecolor="#2a2e39", labelcolor="#e5e7eb")

    fig.suptitle("Study 1B OOS (2023-2026) Top-20 List Performance & Decile Monotonicity", color="#f3f4f6", fontsize=11.5, fontweight="bold")
    p1 = artifact_dir / "study_v1b_topk_and_deciles.png"
    fig.savefig(p1, dpi=140, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    paths.append(p1)

    # 2. Annual Rank IC (2017-2026) for FE10 & FE20
    ann = metrics["annual_ic"]
    years = sorted([int(y) for y in ann["s_lh"]["fe10"].keys()])
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.3), facecolor="#0e1117")
    for ax in axes:
        ax.set_facecolor("#131722")
        ax.tick_params(colors="#d1d5db", labelsize=8)
        for sp in ax.spines.values():
            sp.set_color("#2a2e39")
        ax.grid(True, color="#1e222d", linewidth=0.6)
        ax.axhline(0.0, color="#6b7280", linewidth=0.8)
        ax.axvline(2022.5, color="#f59e0b", linestyle="--", linewidth=1.0, label="IS | OOS Split")

    for col, label, color in dec_models:
        axes[0].plot(years, [ann[col]["fe10"][y] for y in years], marker="o", markersize=4, label=label, color=color, linewidth=1.8)
        axes[1].plot(years, [ann[col]["fe20"][y] for y in years], marker="o", markersize=4, label=label, color=color, linewidth=1.8)
    axes[0].set_title("Annual Rank IC: FwdExcursion_10", color="#f3f4f6", fontsize=10)
    axes[1].set_title("Annual Rank IC: FwdExcursion_20", color="#f3f4f6", fontsize=10)
    axes[0].legend(fontsize=7.5, facecolor="#131722", edgecolor="#2a2e39", labelcolor="#e5e7eb")
    fig.suptitle("Study 1B Annual Rank IC Stability (IS 2017-2022 | OOS 2023-2026)", color="#f3f4f6", fontsize=11.5, fontweight="bold")
    p2 = artifact_dir / "study_v1b_annual_ic.png"
    fig.savefig(p2, dpi=140, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    paths.append(p2)
    return paths


# ---------------------------------------------------------------------------
# Main Study 1B Runner
# ---------------------------------------------------------------------------

def run_study_1b(artifact_dir: Path) -> Dict[str, Any]:
    t0 = time.time()
    artifact_dir.mkdir(parents=True, exist_ok=True)
    print(f"Loading Study 1 dataset from {PARQUET_PATH}...")
    df = pd.read_parquet(PARQUET_PATH)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()

    print("Computing Long-Horizon features & fitting IS-only Ridge / LightGBM...")
    df, model_meta = fit_is_models_and_score(df)

    vel_m = df["vel_gate_pass"].fillna(False).to_numpy(dtype=bool)
    ok_m = df["vol_exp_5"].notna() & df["fwd_exc_10"].notna() & df["fwd_exc_20"].notna()
    is_vel = df[(df["date"] <= pd.Timestamp("2022-12-31")) & vel_m & ok_m].copy()
    oos_vel = df[(df["date"] >= pd.Timestamp("2023-01-01")) & vel_m & ok_m].copy()
    print(f"IS vel rows={len(is_vel):,}, OOS vel rows={len(oos_vel):,} (fit in {time.time()-t0:.1f}s)")

    models_list = [
        "s_lh", "s_lh_ridge", "s_lh_lgbm", "s_lh_bull_accum", "s_lh_sym_accum",
        "s_calibrated_is", "lbr_trend_day_score", "dc_active_flag",
    ]

    def _compute_ic_dict(sub_df: pd.DataFrame) -> Dict[str, Any]:
        sdf, uniq_d, starts, ends = sc1._prepare_date_groups(sub_df)
        ve5 = sdf["vol_exp_5"].to_numpy(float)
        fe10 = sdf["fwd_exc_10"].to_numpy(float)
        fe20 = sdf["fwd_exc_20"].to_numpy(float)
        fe10_r5 = sdf["fwd_exc_10_rng5"].to_numpy(float)
        res = {}
        for col in models_list:
            arr = sdf[col].to_numpy(float)
            iv, tv, _, yv = sc1._fast_rank_ic(arr, ve5, starts, ends, uniq_d)
            i10, t10, _, y10 = sc1._fast_rank_ic(arr, fe10, starts, ends, uniq_d)
            i20, t20, _, y20 = sc1._fast_rank_ic(arr, fe20, starts, ends, uniq_d)
            ir5, tr5, _, _ = sc1._fast_rank_ic(arr, fe10_r5, starts, ends, uniq_d)
            res[col] = {
                "ic_ve5": iv, "t_ve5": tv,
                "ic_fe10": i10, "t_fe10": t10,
                "ic_fe20": i20, "t_fe20": t20,
                "ic_fe10_rng5": ir5, "t_fe10_rng5": tr5,
                "yr_ve5": yv, "yr_fe10": y10, "yr_fe20": y20,
            }
        return res

    ic_is = _compute_ic_dict(is_vel)
    ic_oos = _compute_ic_dict(oos_vel)

    annual_ic: Dict[str, Any] = {}
    for col in ["s_lh", "s_lh_ridge", "s_lh_lgbm", "s_lh_bull_accum", "s_calibrated_is", "lbr_trend_day_score"]:
        y10 = {**ic_is[col]["yr_fe10"], **ic_oos[col]["yr_fe10"]}
        y20 = {**ic_is[col]["yr_fe20"], **ic_oos[col]["yr_fe20"]}
        annual_ic[col] = {
            "fe10": y10, "fe20": y20,
            "pos_yrs_fe10": int(sum(1 for v in y10.values() if v > 0)),
            "pos_yrs_fe20": int(sum(1 for v in y20.values() if v > 0)),
        }

    # Daily Top-10 & Top-20 Watchlists (OOS)
    topk_oos: Dict[str, Any] = {
        "baseline": {
            "med_ve5": float(oos_vel["vol_exp_5"].median()),
            "med_fe10": float(oos_vel["fwd_exc_10"].median()),
            "hit_3x_10d": float(oos_vel["explosive_hit_10"].mean() * 100.0),
            "med_fe20": float(oos_vel["fwd_exc_20"].median()),
            "hit_5x_20d": float(oos_vel["explosive_hit_20"].mean() * 100.0),
            "hit_15pct_20d": float(oos_vel["hit_15pct_20d"].mean() * 100.0),
            "med_fe10_rng5": float(oos_vel["fwd_exc_10_rng5"].median()),
            "dead_pct": float((oos_vel["fwd_exc_10"] < 1.5).mean() * 100.0),
        }
    }
    for col in ["s_lh", "s_lh_ridge", "s_lh_lgbm", "s_lh_bull_accum", "s_lh_sym_accum", "s_calibrated_is", "lbr_trend_day_score"]:
        topk_oos[col] = {
            "top10": _eval_daily_top_k_v1b(oos_vel, col, k=10),
            "top20": _eval_daily_top_k_v1b(oos_vel, col, k=20),
        }
    topk_oos["dc_active"] = {
        "top10": _eval_daily_top_k_v1b(oos_vel, "dc_min_ratio", k=10, ascending=True, filter_col="dc_active_flag"),
        "top20": _eval_daily_top_k_v1b(oos_vel, "dc_min_ratio", k=20, ascending=True, filter_col="dc_active_flag"),
    }

    # 10-td Deduped Decile Lift (OOS)
    dedup_oos = {col: _eval_dedup_v1b(oos_vel, col, cooldown_td=10) for col in ["s_lh", "s_lh_ridge", "s_lh_lgbm", "s_calibrated_is"]}

    # Ablation 1: Micro-Trigger Badge inside OOS Top-Decile of S_LH
    slh_pct = oos_vel.groupby("date")["s_lh"].rank(pct=True)
    slh_top10 = oos_vel[slh_pct >= 0.90].copy()
    micro_flag = (slh_top10["is_nr7"] | slh_top10["is_id"] | slh_top10["is_3bt"]).to_numpy(bool)
    ablation_micro = {}
    for lab, m in [("S_LH Top10% WITH MicroBadge", micro_flag), ("S_LH Top10% WITHOUT MicroBadge", ~micro_flag)]:
        sub = slh_top10[m]
        ablation_micro[lab] = {
            "n": int(len(sub)),
            "med_ve5": float(sub["vol_exp_5"].median()),
            "med_fe10": float(sub["fwd_exc_10"].median()),
            "hit_3x_10d": float(sub["explosive_hit_10"].mean() * 100.0),
            "med_fe20": float(sub["fwd_exc_20"].median()),
            "hit_5x_20d": float(sub["explosive_hit_20"].mean() * 100.0),
        }

    # OOS Slices (Leaders, Trend Split, SPY Regime)
    above50 = oos_vel["above_50"].fillna(False).to_numpy(bool)
    leaders_m = above50 & (oos_vel["dist_52w_high"] >= -25.0) & (oos_vel["rs_score"] >= 70)
    slices_oos: Dict[str, Any] = {}
    for sname, smask in [
        ("Trend-Aligned Leaders", leaders_m),
        ("Bull Trend (>50SMA)", above50),
        ("Bear / Correction (<=50SMA)", ~above50),
        ("SPY Bull (>20EMA)", (oos_vel["spy_regime"] == "bull").to_numpy()),
        ("SPY Bear (<50SMA)", (oos_vel["spy_regime"] == "bear").to_numpy()),
        ("SPY Neutral", (oos_vel["spy_regime"] == "neutral").to_numpy()),
    ]:
        sub = oos_vel[smask]
        b_h10 = float(sub["explosive_hit_10"].mean() * 100.0)
        b_h20 = float(sub["explosive_hit_20"].mean() * 100.0)
        t20_lh = _eval_daily_top_k_v1b(sub, "s_lh", k=20)
        t20_lgbm = _eval_daily_top_k_v1b(sub, "s_lh_lgbm", k=20)
        slices_oos[sname] = {
            "n": int(len(sub)),
            "base_hit10": b_h10, "base_hit20": b_h20,
            "base_up_pct": float((sub["fwd_dir_10"] == 1).mean() * 100.0),
            "s_lh_top20_hit10": t20_lh.get("hit_3x_10d", np.nan),
            "s_lh_top20_hit20": t20_lh.get("hit_5x_20d", np.nan),
            "lgbm_top20_hit10": t20_lgbm.get("hit_3x_10d", np.nan),
            "lgbm_top20_hit20": t20_lgbm.get("hit_5x_20d", np.nan),
        }

    # Formal Pre-Registered Kill Criteria (KC-1B-1..KC-1B-4)
    b = topk_oos["baseline"]
    kc_scorecard: Dict[str, Any] = {}
    for mk in ["s_lh", "s_lh_ridge", "s_lh_lgbm"]:
        t20 = topk_oos[mk]["top20"]
        ve5_lift = (t20["med_ve5"] / b["med_ve5"] - 1.0) * 100.0
        h10_lift = t20["hit_3x_10d"] - b["hit_3x_10d"]
        h20_lift = t20["hit_5x_20d"] - b["hit_5x_20d"]
        kc2 = (h10_lift >= 5.0) and (h20_lift >= 6.0) and (ve5_lift >= 18.0) and (t20["dead_pct"] < b["dead_pct"])

        ii, oo = ic_is[mk], ic_oos[mk]
        pos10 = annual_ic[mk]["pos_yrs_fe10"]
        pos20 = annual_ic[mk]["pos_yrs_fe20"]
        kc3 = (
            ii["ic_ve5"] > 0 and ii["t_ve5"] >= 5.0 and oo["ic_ve5"] > 0 and oo["t_ve5"] >= 5.0
            and ii["ic_fe10"] > 0 and ii["t_fe10"] >= 5.0 and oo["ic_fe10"] > 0 and oo["t_fe10"] >= 5.0
            and ii["ic_fe20"] > 0 and ii["t_fe20"] >= 5.0 and oo["ic_fe20"] > 0 and oo["t_fe20"] >= 5.0
            and (pos10 >= 8 or pos20 >= 8)
        )

        s1_t20 = topk_oos["s_calibrated_is"]["top20"]
        dc_t20 = topk_oos["dc_active"]["top20"]
        lbr_t20 = topk_oos["lbr_trend_day_score"]["top20"]
        kc4 = (
            t20["hit_3x_10d"] > max(s1_t20["hit_3x_10d"], dc_t20["hit_3x_10d"], lbr_t20["hit_3x_10d"])
            and t20["hit_5x_20d"] > max(s1_t20["hit_5x_20d"], dc_t20["hit_5x_20d"], lbr_t20["hit_5x_20d"])
            and oo["ic_fe10"] > max(ic_oos["s_calibrated_is"]["ic_fe10"], ic_oos["dc_active_flag"]["ic_fe10"], ic_oos["lbr_trend_day_score"]["ic_fe10"])
            and oo["ic_fe20"] > max(ic_oos["s_calibrated_is"]["ic_fe20"], ic_oos["dc_active_flag"]["ic_fe20"], ic_oos["lbr_trend_day_score"]["ic_fe20"])
        )
        kc_scorecard[mk] = {
            "KC-1B-1": "Pending Amir eyeball (20 charts rendered)",
            "KC-1B-2_pass": bool(kc2),
            "KC-1B-2_detail": f"VE5={ve5_lift:+.1f}% (need >=+18%), 10dHit={h10_lift:+.2f}pp (need >=+5.0pp), 20dHit={h20_lift:+.2f}pp (need >=+6.0pp), Dead={t20['dead_pct']:.1f}% vs Base {b['dead_pct']:.1f}%",
            "KC-1B-3_pass": bool(kc3),
            "KC-1B-3_detail": f"OOS IC(VE5,FE10,FE20)=({oo['ic_ve5']:+.4f},{oo['ic_fe10']:+.4f},{oo['ic_fe20']:+.4f}) [t={oo['t_ve5']:.1f},{oo['t_fe10']:.1f},{oo['t_fe20']:.1f}], PosYrs(10d,20d)=({pos10}/10,{pos20}/10)",
            "KC-1B-4_pass": bool(kc4),
            "KC-1B-4_detail": f"Top20 10d={t20['hit_3x_10d']:.2f}% (S1={s1_t20['hit_3x_10d']:.2f}%, DC={dc_t20['hit_3x_10d']:.2f}%, LBR={lbr_t20['hit_3x_10d']:.2f}%), Top20 20d={t20['hit_5x_20d']:.2f}% (S1={s1_t20['hit_5x_20d']:.2f}%)",
        }

    # ML Complexity Rule check
    lgbm_vs_slh = {
        "delta_top20_hit10_pp": topk_oos["s_lh_lgbm"]["top20"]["hit_3x_10d"] - topk_oos["s_lh"]["top20"]["hit_3x_10d"],
        "delta_top20_hit20_pp": topk_oos["s_lh_lgbm"]["top20"]["hit_5x_20d"] - topk_oos["s_lh"]["top20"]["hit_5x_20d"],
        "delta_ic_fe10": ic_oos["s_lh_lgbm"]["ic_fe10"] - ic_oos["s_lh"]["ic_fe10"],
        "delta_ic_fe20": ic_oos["s_lh_lgbm"]["ic_fe20"] - ic_oos["s_lh"]["ic_fe20"],
    }

    metrics = {
        "runtime_sec": float(time.time() - t0),
        "model_meta": model_meta,
        "ic_is": ic_is,
        "ic_oos": ic_oos,
        "annual_ic": annual_ic,
        "topk_oos": topk_oos,
        "dedup_oos": dedup_oos,
        "ablation_micro": ablation_micro,
        "slices_oos": slices_oos,
        "kc_scorecard": kc_scorecard,
        "lgbm_vs_slh": lgbm_vs_slh,
    }

    with open(artifact_dir / "study_v1b_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, default=str)

    # Render 20 blind KC-1B-1 charts + 2 summary charts
    top20_charts = sample_kc1b_charts(oos_vel, n_charts=20)
    top20_charts.to_csv(artifact_dir / "kc1b_sampled_20.csv", index=False)
    render_kc1b_contact_sheets(top20_charts, artifact_dir)
    _render_v1b_summary_charts(metrics, oos_vel, artifact_dir)

    print(f"\nStudy 1B completed in {time.time()-t0:.1f}s")
    print("ML Complexity Delta (S_LH_LGBM - S_LH):", lgbm_vs_slh)
    print("\n=== STUDY 1B KILL CRITERIA SCORECARD ===")
    for mk, r in kc_scorecard.items():
        print(f"Model: {mk}")
        print(f"  KC-1B-2: {'PASS' if r['KC-1B-2_pass'] else 'FAIL'} | {r['KC-1B-2_detail']}")
        print(f"  KC-1B-3: {'PASS' if r['KC-1B-3_pass'] else 'FAIL'} | {r['KC-1B-3_detail']}")
        print(f"  KC-1B-4: {'PASS' if r['KC-1B-4_pass'] else 'FAIL'} | {r['KC-1B-4_detail']}")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Long-Horizon Contraction Study 1B")
    parser.add_argument("--artifact-dir", type=str, default=str(Path(config.DATA_DIR) / "simulations" / "kc1b_charts"))
    args = parser.parse_args()
    run_study_1b(Path(args.artifact_dir))


if __name__ == "__main__":
    main()
