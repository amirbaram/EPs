"""Gil Morales 360° OWL + Martin Luk Masterclass Multi-Timeframe Context Engine.

Implements the empirically verified Qullamaggie / Martin Luk QQQ 10/20 Traffic-Light
Market Regime (with rally-age exit switch) alongside strictly non-repainting prior-day
Morales 360° structural levels & Martin Luk execution guardrails:
  - Short-history / IPO support (>= 6 bars: D6_EMA, D9_EMA, IPO Base Low U&R)
  - Daily 10-DMA (SMA), 20-DEMA (EMA), 50-DMA (SMA), 200-DMA (SMA)
  - Causal confirmed Daily Price U&R swing low (10..120d, <=20% depth)
  - Active Drendel Support / Resistance Gaps + Window-Sill U&R
  - Recent OWL Daily Catalysts: BGU, BFBGU, GUPP + BGU_LOW 360° flip-to-short
  - OWL Daily Tags: PP10/PP5 (with close_pos>=0.45 stall rejection), VDU, Big-Cap VDU,
    Light-Vol PB, MAU&R, Window-Sill U&R
  - Short-Side & 360° Overhead Levels: DTSS left-side peak, MA Resistance Short,
    Livermore $100 Century Marks, Inverse ETF Proxy Map (XLF->FAZ, QQQ->SQQQ, etc.)
  - Martin Luk Masterclass Telemetry: ADR14, LOD/HOD distance in ADR, Weekly 9/50 EMA
    & air-gap check, ATH AVWAP, 20d Prior-Day-Low Chop Rate, 42D/3D quiet leader PB,
    60m 9/21 EMA confluence, Daily 9 EMA trail
  - 360° Action Plan with Gil's <=3% MA distance rule
  - Composite Morales Setup Quality Grade (A+, A, B, CAUTION)

Zero extra IBKR API calls — reuses EPs local `datastore`, `live_charts_cache`,
`swing_pivots`, `drendel_gaps`, and `rs_universe_scores.parquet` with TTL caching.
"""

from __future__ import annotations

import datetime as dt
import math
import time
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from .pine_indicators import _load_1h_df, _load_daily_df, _load_rs_map, _merge_live_daily_bar

ET_TZ = ZoneInfo("America/New_York")

_QQQ_CACHE: Dict[str, Any] = {"ts": 0.0, "data": None}
_QQQ_TTL_SEC = 60.0

_CTX_CACHE: Dict[Tuple[str, str], Tuple[float, Dict[str, Any]]] = {}
_CTX_TTL_SEC = 10.0

INVERSE_PROXY_MAP: Dict[str, str] = {
    "XLF": "FAZ",
    "KRE": "FAZ",
    "QQQ": "SQQQ",
    "SPY": "SPXS",
    "IWM": "TZA",
    "SOXX": "SOXS",
    "SMH": "SOXS",
    "GDX": "DUST",
    "XLK": "TECS",
    "XBI": "LABD",
    "NVDA": "NVD",
    "TSLA": "TSLQ",
    "COIN": "CONI",
}


def get_inverse_proxy(symbol: str) -> Optional[str]:
    return INVERSE_PROXY_MAP.get(str(symbol or "").strip().upper().lstrip("/"))


def _safe_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        fv = float(val)
    except Exception:
        return None
    return fv if math.isfinite(fv) else None


def _round_opt(val: Any, digits: int = 2) -> Optional[float]:
    fv = _safe_float(val)
    return round(fv, digits) if fv is not None else None


def _adr_tier(dist_adr: Optional[float]) -> str:
    if dist_adr is None:
        return "na"
    if dist_adr <= 0.50:
        return "ok"
    if dist_adr <= 0.75:
        return "warn"
    return "err"


def classify_qqq_regime_from_df(df: pd.DataFrame) -> Dict[str, Any]:
    """Classify Qullamaggie / Martin Luk QQQ 10/20 Traffic-Light regime + rally-age exit switch."""
    empty: Dict[str, Any] = {
        "state": "CHOP",
        "label": "🟡 QQQ CHOP",
        "detail": "QQQ daily bars unavailable",
        "tone": "warn",
        "close": None,
        "sma10": None,
        "sma20": None,
        "ema10": None,
        "ema20": None,
        "ema21": None,
        "sma50": None,
        "ema20_rising": False,
        "rally_days": 0,
        "dist_10d_pct": None,
        "exit_style": "Defensive → Quick Cover / Tight Stops",
    }
    if df is None or len(df) < 25:
        return empty

    closes = pd.to_numeric(df["close"], errors="coerce").dropna().astype(np.float64)
    if len(closes) < 25:
        return empty

    sma10_s = closes.rolling(10, min_periods=10).mean()
    sma20_s = closes.rolling(20, min_periods=20).mean()
    c_now = float(closes.iloc[-1])
    sma10 = float(sma10_s.iloc[-1])
    sma20 = float(sma20_s.iloc[-1])
    ema10 = float(closes.ewm(span=10, adjust=False).mean().iloc[-1])
    ema20_s = closes.ewm(span=20, adjust=False).mean()
    ema20 = float(ema20_s.iloc[-1])
    ema21 = float(closes.ewm(span=21, adjust=False).mean().iloc[-1])
    sma50_val = float(closes.rolling(50, min_periods=50).mean().iloc[-1]) if len(closes) >= 50 else None
    ema20_rising = bool(len(ema20_s) >= 5 and float(ema20_s.iloc[-1]) > float(ema20_s.iloc[-4]))

    # Consecutive sessions since QQQ last closed < sma10 (or 10d swing low)
    c_arr = closes.to_numpy(dtype=np.float64)
    s10_arr = sma10_s.to_numpy(dtype=np.float64)
    rally_days = 0
    for i in range(len(c_arr) - 1, -1, -1):
        mv = float(s10_arr[i])
        if math.isnan(mv):
            break
        if c_arr[i] >= mv:
            rally_days += 1
        else:
            break
    if rally_days == 0 and len(c_arr) >= 6:
        # Fallback: sessions since lowest close of last 10 bars
        tail = c_arr[-10:]
        rally_days = int((len(tail) - 1) - int(np.argmin(tail)))

    dist_10d_pct = ((c_now / sma10 - 1.0) * 100.0) if sma10 > 0 else 0.0

    above_floor = (sma50_val is not None and c_now >= sma50_val) or (c_now >= ema20)
    if (sma10 > sma20 or ema10 > ema20) and c_now <= sma10 and above_floor:
        state = "PULLBACK"
        label = "🔥 QQQ PB 10>20"
        detail = "Prime undercut zone (+0.88R, PF 1.83)"
        tone = "sweet"
    elif c_now > sma10 and sma10 > sma20 and c_now >= ema21:
        state = "BULL"
        label = "🟢 QQQ >10>20"
        detail = "Bull trend (+0.71R, PF 1.60)"
        tone = "ok"
    elif c_now < sma20 and sma10 <= sma20 and c_now < ema20:
        state = "BEAR"
        label = "🔴 QQQ <10/20"
        detail = "Defensive / reduced size (+0.29R)"
        tone = "err"
    else:
        state = "CHOP"
        label = "🟡 QQQ CHOP"
        detail = "Selective / mixed 10/20/50"
        tone = "warn"

    if state in ("BULL", "PULLBACK") and rally_days <= 4 and dist_10d_pct <= 2.5:
        exit_style = "Early → Trail 9E/20E"
    elif state in ("BULL", "PULLBACK") and (rally_days >= 5 or dist_10d_pct > 2.5):
        exit_style = "Extended → Trim into Strength"
    else:
        exit_style = "Defensive → Quick Cover / Tight Stops"

    return {
        "state": state,
        "label": label,
        "detail": detail,
        "tone": tone,
        "close": round(c_now, 2),
        "sma10": round(sma10, 2),
        "sma20": round(sma20, 2),
        "ema10": round(ema10, 2),
        "ema20": round(ema20, 2),
        "ema21": round(ema21, 2),
        "sma50": round(sma50_val, 2) if sma50_val is not None and math.isfinite(sma50_val) else None,
        "ema20_rising": ema20_rising,
        "rally_days": int(rally_days),
        "dist_10d_pct": round(dist_10d_pct, 2),
        "exit_style": exit_style,
    }


def compute_qqq_regime(qqq_quote: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Return TTL-cached QQQ 10/20 Traffic-Light market regime."""
    now = time.monotonic()
    if qqq_quote is None and _QQQ_CACHE.get("data") is not None and (now - float(_QQQ_CACHE["ts"])) < _QQQ_TTL_SEC:
        return dict(_QQQ_CACHE["data"])
    raw = _load_daily_df("QQQ")
    work = _merge_live_daily_bar(raw, qqq_quote) if (raw is not None and not raw.empty and qqq_quote) else raw
    res = classify_qqq_regime_from_df(work)
    if qqq_quote is None:
        _QQQ_CACHE["ts"] = now
        _QQQ_CACHE["data"] = dict(res)
    return res


def _strip_incomplete_today_bar(df: pd.DataFrame, now_et: dt.datetime) -> pd.DataFrame:
    """Exclude today's incomplete daily bar so Daily Morales levels never repaint intrabar."""
    if df is None or len(df) < 2:
        return df
    today = now_et.date()
    try:
        last_idx = df.index[-1]
        last_d = last_idx.date() if hasattr(last_idx, "date") else pd.Timestamp(last_idx).date()
        hhmm = now_et.hour * 100 + now_et.minute
        if last_d == today and now_et.weekday() < 5 and hhmm < 1605:
            return df.iloc[:-1]
        if last_d > today:
            return df.iloc[:-1]
    except Exception:
        pass
    return df


def _compute_session_extremes(
    intraday_bars: Optional[List[Dict[str, Any]]],
    quote: Optional[Dict[str, Any]],
    now_et: dt.datetime,
) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """Return (session_low, session_high, last_price) from quote + today's ET intraday bars."""
    lows: List[float] = []
    highs: List[float] = []
    last_px: Optional[float] = None
    if quote:
        ql = _safe_float(quote.get("low"))
        qh = _safe_float(quote.get("high"))
        qc = _safe_float(quote.get("last"))
        if not qc or qc <= 0:
            qb = _safe_float(quote.get("bid"))
            qa = _safe_float(quote.get("ask"))
            if qb and qa and qb > 0 and qa > 0:
                qc = 0.5 * (qb + qa)
        if ql and ql > 0:
            lows.append(ql)
        if qh and qh > 0:
            highs.append(qh)
        if qc and qc > 0:
            last_px = qc

    if intraday_bars:
        today_d = now_et.date()
        bar_lows: List[float] = []
        bar_highs: List[float] = []
        for b in intraday_bars:
            ts = int(b.get("time") or 0)
            if ts <= 0:
                continue
            bd = dt.datetime.fromtimestamp(ts, tz=ET_TZ).date()
            if bd == today_d:
                bl = _safe_float(b.get("low"))
                bh = _safe_float(b.get("high"))
                if bl and bl > 0:
                    bar_lows.append(bl)
                if bh and bh > 0:
                    bar_highs.append(bh)
        if not bar_lows:
            last_ts = int(intraday_bars[-1].get("time") or 0)
            if last_ts > 0:
                last_d = dt.datetime.fromtimestamp(last_ts, tz=ET_TZ).date()
                for b in intraday_bars[-160:]:
                    ts = int(b.get("time") or 0)
                    if ts > 0 and dt.datetime.fromtimestamp(ts, tz=ET_TZ).date() == last_d:
                        bl = _safe_float(b.get("low"))
                        bh = _safe_float(b.get("high"))
                        if bl and bl > 0:
                            bar_lows.append(bl)
                        if bh and bh > 0:
                            bar_highs.append(bh)
        if bar_lows:
            lows.append(min(bar_lows))
        if bar_highs:
            highs.append(max(bar_highs))
        if last_px is None:
            bc = _safe_float(intraday_bars[-1].get("close"))
            if bc and bc > 0:
                last_px = bc

    return (min(lows) if lows else None, max(highs) if highs else None, last_px)


def _consec_above_and_below(closes: np.ndarray, ma_arr: np.ndarray) -> Tuple[int, int]:
    """Return (consec_closes_above, consec_closes_below) ending at last bar."""
    n = len(closes)
    ca = 0
    cb = 0
    for i in range(n - 1, -1, -1):
        mv = float(ma_arr[i])
        cv = float(closes[i])
        if math.isnan(mv) or mv <= 0 or math.isnan(cv):
            break
        if cv > mv:
            if cb > 0:
                break
            ca += 1
        else:
            if ca > 0:
                break
            cb += 1
    return ca, cb


def _consec_up_days(closes: np.ndarray) -> int:
    cnt = 0
    for i in range(len(closes) - 1, 0, -1):
        if closes[i] > closes[i - 1]:
            cnt += 1
        else:
            break
    return cnt


def _find_price_ur_low(df_prev: pd.DataFrame, c_prev: float, session_low: Optional[float]) -> Optional[Dict[str, Any]]:
    """Find lowest meaningful confirmed daily pivot low (age 10..120d, <=20% depth)."""
    if len(df_prev) < 25:
        return None
    try:
        import swing_pivots as sp

        work = df_prev.tail(260)
        sp_res = sp.detect_swing_pivots(
            work[["open", "high", "low", "close", "volume"]],
            tf="1D",
            atr_length=14,
            eq_tol_atr=0.1,
            struct_confirm=True,
            intrabar=True,
        )
        n = len(work)
        last_idx = n - 1
        closes = pd.to_numeric(work["close"], errors="coerce").to_numpy(dtype=np.float64)
        best: Optional[Dict[str, Any]] = None
        for p in reversed(sp_res.confirmed_pivots):
            if p.is_high or p.conf_bar >= n:
                continue
            age = last_idx - p.bar
            if age > 120:
                break
            if age < 10:
                continue
            p_px = float(p.price)
            if p_px <= 0:
                continue
            ref_lo = session_low if (session_low is not None and session_low > 0) else c_prev
            if (p_px - ref_lo) / p_px > 0.20:
                continue
            recent_hi_ok = any(closes[k] > p_px for k in range(max(0, last_idx - 2), n))
            if not recent_hi_ok:
                continue
            if (c_prev - p_px) / c_prev > 0.15:
                continue
            if best is None or p_px < best["price"]:
                best = {
                    "price": round(p_px, 4),
                    "date": str(work.index[p.bar])[:10],
                    "tag": str(p.tag),
                    "age": int(age),
                }
        return best
    except Exception:
        return None


def _find_dtss_peak(df_prev: pd.DataFrame, c_prev: float, session_high: Optional[float]) -> Optional[Dict[str, Any]]:
    """Find nearest causal confirmed daily pivot HIGH (age 10..120d, within -4%..+12% of price) for DTSS."""
    if len(df_prev) < 25 or c_prev <= 0:
        return None
    try:
        import swing_pivots as sp

        work = df_prev.tail(260)
        sp_res = sp.detect_swing_pivots(
            work[["open", "high", "low", "close", "volume"]],
            tf="1D",
            atr_length=14,
            eq_tol_atr=0.1,
            struct_confirm=True,
            intrabar=True,
        )
        n = len(work)
        last_idx = n - 1
        cands: List[Dict[str, Any]] = []
        ref_hi = max(c_prev, float(session_high or 0.0))
        for p in reversed(sp_res.confirmed_pivots):
            if not p.is_high or p.conf_bar >= n:
                continue
            age = last_idx - p.bar
            if age > 120:
                break
            if age < 10:
                continue
            p_px = float(p.price)
            if p_px <= 0:
                continue
            # Within -4% (just cleared) to +12% overhead
            rel = (p_px - c_prev) / c_prev
            if rel < -0.04 or rel > 0.12:
                continue
            cands.append({
                "price": round(p_px, 4),
                "date": str(work.index[p.bar])[:10],
                "tag": str(p.tag),
                "age": int(age),
                "dist_pct": round(rel * 100.0, 2),
                "tested": bool(ref_hi >= p_px * 0.99),
            })
        if not cands:
            return None
        # Prefer closest peak that is near/overhead
        cands.sort(key=lambda x: abs(x["dist_pct"]))
        return cands[0]
    except Exception:
        return None


def _find_drendel_gaps(
    df_prev: pd.DataFrame, c_prev: float
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]], bool]:
    """Return (nearest_support_gap, nearest_resistance_gap, window_sill_ur_triggered)."""
    if len(df_prev) < 20 or c_prev <= 0:
        return None, None, False
    try:
        import drendel_gaps as dg

        work = df_prev.tail(260)
        res = dg.detect_drendel_gaps(work[["open", "high", "low", "close", "volume"]])

        def _pick_sup(gaps: List[Any], state_lbl: str) -> Optional[Dict[str, Any]]:
            cands = []
            for g in gaps:
                top = float(g.top)
                bot = float(g.bottom)
                if top <= 0 or bot > c_prev * 1.02 or (c_prev - top) / c_prev > 0.15:
                    continue
                cands.append(g)
            if not cands:
                return None
            chosen = max(cands, key=lambda x: float(x.top))
            return {
                "top": round(float(chosen.top), 4),
                "bottom": round(float(chosen.bottom), 4),
                "day2_date": str(chosen.day2_date),
                "state": state_lbl,
                "gap_pct": round(float(chosen.gap_pct), 2),
            }

        def _pick_res(gaps: List[Any], state_lbl: str) -> Optional[Dict[str, Any]]:
            cands = []
            for g in gaps:
                bot = float(g.bottom)
                top = float(g.top)
                if bot <= 0 or top < c_prev * 0.99 or (bot - c_prev) / c_prev > 0.12:
                    continue
                cands.append(g)
            if not cands:
                return None
            chosen = min(cands, key=lambda x: float(x.bottom))
            return {
                "top": round(float(chosen.top), 4),
                "bottom": round(float(chosen.bottom), 4),
                "day2_date": str(chosen.day2_date),
                "state": state_lbl,
                "gap_pct": round(float(chosen.gap_pct), 2),
            }

        sup = _pick_sup(res.active_support, "support")
        if sup is None:
            sup = _pick_sup([g for g in res.active_untested if g.direction == "up"], "untested")

        res_g = _pick_res(res.active_resistance, "resistance")
        if res_g is None:
            res_g = _pick_res([g for g in res.active_untested if g.direction == "down"], "untested")

        # Window-Sill U&R: latest bar undercut bottom of a rising gap and closed back above it (NEM Dec 16)
        last_lo = float(work["low"].iloc[-1])
        last_cl = float(work["close"].iloc[-1])
        sill_ur = False
        for g in list(res.active_support) + [x for x in res.active_untested if x.direction == "up"]:
            if str(g.day2_date) >= str(work.index[-1])[:10]:
                continue
            gb = float(g.bottom)
            if gb > 0 and last_lo < gb <= last_cl:
                sill_ur = True
                break

        return sup, res_g, sill_ur
    except Exception:
        return None, None, False


def _detect_recent_owl_catalysts(
    df_prev: pd.DataFrame,
    sma50_arr: np.ndarray,
    atr_ref_arr: np.ndarray,
    vol_avg50_arr: np.ndarray,
    high_52w: float,
    dvol_avg50: float,
    sma10_arr: np.ndarray,
    ema20_arr: np.ndarray,
    sma200_arr: Optional[np.ndarray],
    window_sill_ur: bool,
) -> Tuple[Optional[Dict[str, Any]], List[str]]:
    """Detect recent BGU/BFBGU/GUPP (last 10 bars) and OWL tags on latest completed bar."""
    n = len(df_prev)
    if n < 5:
        return None, []
    opens = pd.to_numeric(df_prev["open"], errors="coerce").to_numpy(dtype=np.float64)
    highs = pd.to_numeric(df_prev["high"], errors="coerce").to_numpy(dtype=np.float64)
    lows = pd.to_numeric(df_prev["low"], errors="coerce").to_numpy(dtype=np.float64)
    closes = pd.to_numeric(df_prev["close"], errors="coerce").to_numpy(dtype=np.float64)
    vols = pd.to_numeric(df_prev["volume"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)

    def _max_dn(idx: int, lb: int) -> float:
        mx = 0.0
        for j in range(max(1, idx - lb), idx):
            if closes[j] < closes[j - 1] and vols[j] > mx:
                mx = vols[j]
        return mx

    def _classify_gap_bar(i: int) -> Optional[Dict[str, Any]]:
        if i < 1:
            return None
        pc = closes[i - 1]
        if not (math.isfinite(pc) and pc > 0):
            return None
        o, h, l, c, v = opens[i], highs[i], lows[i], closes[i], vols[i]
        rng = h - l
        close_pos = (c - l) / rng if rng > 0 else 0.5
        gap_abs = o - pc
        gap_pct = (gap_abs / pc) * 100.0
        v_avg = float(vol_avg50_arr[i]) if i < len(vol_avg50_arr) and math.isfinite(vol_avg50_arr[i]) else 0.0
        atr_v = float(atr_ref_arr[i]) if i < len(atr_ref_arr) and math.isfinite(atr_ref_arr[i]) else 0.0
        if v_avg <= 0 or c <= pc or close_pos < 0.45:
            return None
        rvol = v / v_avg
        # BGU / BFBGU: exact Morales >= 0.75 * ATR40 OR >= 2.25% gap in high-ATR regimes (ORCL Dec 15, CRWD Dec 18, NVDA Dec 17)
        if gap_pct >= 2.0 and (atr_v <= 0 or gap_abs >= 0.75 * atr_v or gap_pct >= 2.25) and rvol >= 1.50:
            s50_prev = float(sma50_arr[i - 1]) if (i - 1) < len(sma50_arr) and math.isfinite(sma50_arr[i - 1]) else float("nan")
            is_bf = (math.isfinite(s50_prev) and pc < s50_prev) or (high_52w > 0 and pc <= high_52w * 0.85)
            cat_type = "BFBGU" if is_bf else "BGU"
            return {
                "type": cat_type,
                "date": str(df_prev.index[i])[:10],
                "bars_ago": int(n - 1 - i),
                "low": round(float(l), 4),
                "high": round(float(h), 4),
                "close": round(float(c), 4),
                "gap_pct": round(float(gap_pct), 2),
                "rvol": round(float(rvol), 2),
            }
        # GUPP (Gap-Up Pocket Pivot): gap >= 1.5%, vol > max_down_10, vol < 1.5x vol50 (OKTA Dec 18 vs CRWD Dec 18)
        md10 = _max_dn(i, 10)
        if gap_pct >= 1.5 and md10 > 0 and v > md10 and rvol < 1.50:
            return {
                "type": "GUPP",
                "date": str(df_prev.index[i])[:10],
                "bars_ago": int(n - 1 - i),
                "low": round(float(l), 4),
                "high": round(float(h), 4),
                "close": round(float(c), 4),
                "gap_pct": round(float(gap_pct), 2),
                "rvol": round(float(rvol), 2),
            }
        return None

    recent_cat: Optional[Dict[str, Any]] = None
    start_i = max(1, n - 10)
    for i in range(n - 1, start_i - 1, -1):
        cand = _classify_gap_bar(i)
        if cand is not None:
            recent_cat = cand
            break

    # Latest completed bar OWL tags
    tags: List[str] = []
    i = n - 1
    pc = closes[i - 1]
    c, h, l, v = closes[i], highs[i], lows[i], vols[i]
    rng = h - l
    close_pos = (c - l) / rng if rng > 0 else 0.5
    v_avg = float(vol_avg50_arr[i]) if math.isfinite(vol_avg50_arr[i]) else 0.0
    md10 = _max_dn(i, 10)
    md5 = _max_dn(i, 5)
    is_up = c > pc

    if recent_cat is not None and recent_cat["bars_ago"] == 0:
        tags.append(recent_cat["type"])

    if is_up and md10 > 0 and v > md10:
        if close_pos >= 0.45:
            # Standard PP check: avoid duplicating GUPP if already tagged
            if "GUPP" not in tags:
                tags.append("PP10")
        else:
            tags.append("PP_STALL")
    elif is_up and md5 > 0 and v > md5 and close_pos >= 0.45 and "GUPP" not in tags:
        tags.append("PP5")

    if v_avg > 0:
        is_bigcap = dvol_avg50 >= 500_000_000.0
        if v <= v_avg * 0.65:
            tags.append("VDU")
        elif is_bigcap and v <= v_avg * 0.70:
            tags.append("Big-Cap VDU")
        elif v <= v_avg * 0.80:
            tags.append("Light-Vol PB")

    # MAU&R at 50-DMA or 200-DMA (reclaimed after undercutting on last bar)
    for lbl, arr in (("50D", sma50_arr), ("200D", sma200_arr)):
        if arr is None:
            continue
        mv = float(arr[i])
        if math.isfinite(mv) and mv > 0 and l < mv <= c:
            prev_below = any(
                (i - k) >= 0 and math.isfinite(float(arr[i - k])) and closes[i - k] < float(arr[i - k])
                for k in range(1, min(4, i + 1))
            )
            if prev_below:
                tags.append(f"MAU&R {lbl}")

    if window_sill_ur:
        tags.append("Window-Sill U&R")

    return recent_cat, tags


def _compute_luk_masterclass_data(
    df_prev: pd.DataFrame,
    c_prev: float,
    d20_ema: Optional[float],
    session_low: Optional[float],
    session_high: Optional[float],
    last_px: Optional[float],
    symbol: str,
) -> Dict[str, Any]:
    """Compute Martin Luk btDs_3qvU_c telemetry: ADR14, Weekly 9/50, ATH AVWAP, Chop%, 42D/3D, 60m."""
    highs = pd.to_numeric(df_prev["high"], errors="coerce").to_numpy(dtype=np.float64)
    lows = pd.to_numeric(df_prev["low"], errors="coerce").to_numpy(dtype=np.float64)
    closes = pd.to_numeric(df_prev["close"], errors="coerce").to_numpy(dtype=np.float64)
    vols = pd.to_numeric(df_prev["volume"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    n = len(df_prev)

    # ADR14 (points & %)
    hl = np.maximum(0.0, highs - lows)
    w_adr = min(14, n)
    adr14_pts = float(np.nanmean(hl[-w_adr:])) if w_adr > 0 else None
    adr14_pct = float(np.nanmean((hl[-w_adr:] / np.maximum(closes[-w_adr:], 1e-9)) * 100.0)) if w_adr > 0 else None

    ref_px = last_px if (last_px is not None and last_px > 0) else c_prev
    dist_lod_adr = ((ref_px - session_low) / adr14_pts) if (adr14_pts and adr14_pts > 0 and session_low is not None and session_low > 0) else None
    dist_hod_adr = ((session_high - ref_px) / adr14_pts) if (adr14_pts and adr14_pts > 0 and session_high is not None and session_high > 0) else None

    # True PDL Whipsaw Chop rate: % of last 20 sessions where low[k] < low[k-1] AND close[k] > low[k-1]
    # Empirically validated 2024-2026: <35% = +0.343R (PF 1.55) vs >=35% = +0.148R (PF 1.24)
    chop_w = min(20, max(0, n - 1))
    if chop_w >= 5:
        uc_cnt = sum(1 for k in range(n - chop_w, n) if lows[k] < lows[k - 1] and closes[k] > lows[k - 1])
        chop_uc_rate_20d = round((uc_cnt / chop_w) * 100.0, 1)
    else:
        chop_uc_rate_20d = None
    is_choppy = bool(chop_uc_rate_20d is not None and chop_uc_rate_20d >= 35.0)

    # Weekly 9 EMA & 50 EMA (resampled W-FRI from daily history)
    w_ema9: Optional[float] = None
    w_ema50: Optional[float] = None
    try:
        wk = df_prev["close"].resample("W-FRI").last().dropna().astype(np.float64)
        if len(wk) >= 4:
            w_ema9 = float(wk.ewm(span=9, adjust=False).mean().iloc[-1])
        if len(wk) >= 20:
            w_ema50 = float(wk.ewm(span=50, adjust=False).mean().iloc[-1])
    except Exception:
        pass
    dist_w9_pct = ((c_prev / w_ema9 - 1.0) * 100.0) if (w_ema9 and w_ema9 > 0) else None
    weekly_air_gap = bool(
        d20_ema is not None and c_prev < d20_ema and dist_w9_pct is not None and dist_w9_pct > 3.0
    )

    # ATH AVWAP (anchored to highest high in trailing 252 bars)
    ath_avwap: Optional[float] = None
    ath_date: Optional[str] = None
    tail_n = min(252, n)
    h_tail = highs[-tail_n:]
    if len(h_tail) >= 3:
        rel_idx = int(np.nanargmax(h_tail))
        abs_idx = n - tail_n + rel_idx
        hlc3 = (highs[abs_idx:] + lows[abs_idx:] + closes[abs_idx:]) / 3.0
        v_sl = vols[abs_idx:]
        v_sum = float(np.nansum(v_sl))
        if v_sum > 0:
            ath_avwap = float(np.nansum(hlc3 * v_sl) / v_sum)
            ath_date = str(df_prev.index[abs_idx])[:10]

    # Multi-horizon RS (42D strong + 3D quiet pullback like CBRS)
    roc42 = round(((closes[-1] / closes[-43]) - 1.0) * 100.0, 2) if (n >= 43 and closes[-43] > 0) else None
    roc3 = round(((closes[-1] / closes[-4]) - 1.0) * 100.0, 2) if (n >= 4 and closes[-4] > 0) else None
    vol3 = float(np.nanmean(vols[-3:])) if n >= 3 else 0.0
    vol20 = float(np.nanmean(vols[-20:])) if n >= 20 else (float(np.nanmean(vols)) if n > 0 else 0.0)
    vol3_vs_vol20 = round(vol3 / vol20, 2) if vol20 > 0 else None
    is_quiet_leader_pb = bool(
        roc42 is not None and roc42 >= 10.0 and roc3 is not None and -10.0 <= roc3 <= -1.0 and vol3_vs_vol20 is not None and vol3_vs_vol20 <= 0.85
    )

    # Optional 60m 9/21 EMA confluence from cached IBKR 1h bars (zero API calls)
    h60_ema9: Optional[float] = None
    h60_ema21: Optional[float] = None
    h60_confluence: Optional[str] = None
    try:
        df_1h = _load_1h_df(symbol)
        if df_1h is not None and len(df_1h) >= 25:
            hc = pd.to_numeric(df_1h["close"], errors="coerce").dropna().astype(np.float64)
            if len(hc) >= 25:
                h9 = float(hc.ewm(span=9, adjust=False).mean().iloc[-1])
                h21 = float(hc.ewm(span=21, adjust=False).mean().iloc[-1])
                h_last = float(hc.iloc[-1])
                h60_ema9 = round(h9, 4)
                h60_ema21 = round(h21, 4)
                if h_last >= h9 and h9 >= h21:
                    h60_confluence = "BULL (9>21)"
                elif h9 <= h_last <= h21 or h21 <= h_last <= h9 or (h21 > 0 and abs(h_last - h21) / h21 <= 0.01):
                    h60_confluence = "AT 9/21 ZONE"
                elif h_last < h9 and h9 < h21:
                    h60_confluence = "BEAR (9<21)"
                else:
                    h60_confluence = "MIXED"
    except Exception:
        pass

    return {
        "adr14_pts": _round_opt(adr14_pts, 4),
        "adr14_pct": _round_opt(adr14_pct, 2),
        "dist_lod_adr": _round_opt(dist_lod_adr, 2),
        "dist_hod_adr": _round_opt(dist_hod_adr, 2),
        "lod_tier": _adr_tier(dist_lod_adr),
        "hod_tier": _adr_tier(dist_hod_adr),
        "chop_uc_rate_20d": chop_uc_rate_20d,
        "is_choppy": is_choppy,
        "weekly_ema9": _round_opt(w_ema9, 4),
        "weekly_ema50": _round_opt(w_ema50, 4),
        "dist_w9_pct": _round_opt(dist_w9_pct, 2),
        "weekly_air_gap": weekly_air_gap,
        "ath_avwap": _round_opt(ath_avwap, 4),
        "ath_date": ath_date,
        "roc42": roc42,
        "roc3": roc3,
        "vol3_vs_vol20": vol3_vs_vol20,
        "is_quiet_leader_pb": is_quiet_leader_pb,
        "hourly_ema9": h60_ema9,
        "hourly_ema21": h60_ema21,
        "h60_confluence": h60_confluence,
    }


def compute_morales_context_from_dfs(
    symbol: str,
    df_daily: pd.DataFrame,
    intraday_bars: Optional[List[Dict[str, Any]]] = None,
    quote: Optional[Dict[str, Any]] = None,
    qqq_df: Optional[pd.DataFrame] = None,
    qqq_quote: Optional[Dict[str, Any]] = None,
    rs_rating: Optional[int] = None,
    is_future: bool = False,
    now_et: Optional[dt.datetime] = None,
    skip_h1: bool = False,
) -> Dict[str, Any]:
    """Pure, testable core computing Morales 360° OWL Levels + Luk Masterclass + QQQ 10/20 Regime."""
    sym = str(symbol or "").strip().upper().lstrip("/")
    now = now_et or dt.datetime.now(ET_TZ)
    qqq_work = _merge_live_daily_bar(qqq_df, qqq_quote) if (qqq_df is not None and not qqq_df.empty and qqq_quote) else qqq_df
    qqq_regime = classify_qqq_regime_from_df(qqq_work) if qqq_work is not None else compute_qqq_regime(qqq_quote)

    afternoon_window = (now.weekday() < 5) and (1400 <= (now.hour * 100 + now.minute) <= 1600)

    if is_future or not sym or df_daily is None or len(df_daily) < 6:
        return {
            "enabled": False,
            "symbol": sym,
            "is_future": bool(is_future),
            "afternoon_window": afternoon_window,
            "qqq_regime": qqq_regime,
            "daily_levels": {},
        }

    df_prev = _strip_incomplete_today_bar(df_daily.sort_index(), now)
    n_bars = len(df_prev)
    if n_bars < 6:
        return {
            "enabled": False,
            "symbol": sym,
            "is_future": False,
            "afternoon_window": afternoon_window,
            "qqq_regime": qqq_regime,
            "daily_levels": {},
        }

    is_ipo = n_bars < 55
    closes_s = pd.to_numeric(df_prev["close"], errors="coerce").astype(np.float64)
    highs_s = pd.to_numeric(df_prev["high"], errors="coerce").astype(np.float64)
    lows_s = pd.to_numeric(df_prev["low"], errors="coerce").astype(np.float64)
    vols_s = pd.to_numeric(df_prev["volume"], errors="coerce").fillna(0.0).astype(np.float64)

    c_prev = float(closes_s.iloc[-1])
    prev_low = float(lows_s.iloc[-1])
    prev_high = float(highs_s.iloc[-1])

    ema6_s = closes_s.ewm(span=6, adjust=False).mean()
    ema9_s = closes_s.ewm(span=9, adjust=False).mean()
    sma10_s = closes_s.rolling(10, min_periods=10).mean()
    ema20_s = closes_s.ewm(span=20, adjust=False).mean() if n_bars >= 20 else None
    sma50_s = closes_s.rolling(50, min_periods=50).mean() if n_bars >= 50 else None
    sma200_s = closes_s.rolling(200, min_periods=200).mean() if n_bars >= 200 else None

    d6_ema = float(ema6_s.iloc[-1])
    d9_ema = float(ema9_s.iloc[-1])
    d10_sma = float(sma10_s.iloc[-1]) if (n_bars >= 10 and math.isfinite(float(sma10_s.iloc[-1]))) else None
    d20_ema = float(ema20_s.iloc[-1]) if (ema20_s is not None and math.isfinite(float(ema20_s.iloc[-1]))) else None
    d50_sma = float(sma50_s.iloc[-1]) if (sma50_s is not None and math.isfinite(float(sma50_s.iloc[-1]))) else None
    d200_sma = float(sma200_s.iloc[-1]) if (sma200_s is not None and math.isfinite(float(sma200_s.iloc[-1]))) else None

    # Volatility & volume arrays for catalysts & VDU
    import swing_pivots as sp

    h_np = highs_s.to_numpy(dtype=np.float64)
    l_np = lows_s.to_numpy(dtype=np.float64)
    c_np = closes_s.to_numpy(dtype=np.float64)
    v_np = vols_s.to_numpy(dtype=np.float64)

    atr_arr = sp.atr_wilder(h_np, l_np, c_np, length=min(14, max(3, n_bars - 1)))
    atr14 = float(atr_arr[-1]) if (len(atr_arr) and math.isfinite(float(atr_arr[-1])) and float(atr_arr[-1]) > 0) else None
    prev_c_shift = np.roll(c_np, 1)
    prev_c_shift[0] = c_np[0]
    tr_np = np.maximum(h_np - l_np, np.maximum(np.abs(h_np - prev_c_shift), np.abs(l_np - prev_c_shift)))
    atr40_arr = pd.Series(tr_np).rolling(40, min_periods=10).mean().to_numpy(dtype=np.float64)
    atr_ref_arr = np.where(np.isfinite(atr40_arr) & (atr40_arr > 0), atr40_arr, atr_arr)
    # Use prior 50-bar avg volume (shifted by 1 so current bar compares against PRIOR 50d avg!)
    vol_avg50_arr = vols_s.shift(1).rolling(50, min_periods=5).mean().to_numpy(dtype=np.float64)
    dvol_s = closes_s * vols_s
    dvol_avg50_val = float(dvol_s.shift(1).rolling(50, min_periods=5).mean().iloc[-1]) if n_bars >= 6 else 0.0
    if not math.isfinite(dvol_avg50_val):
        dvol_avg50_val = 0.0

    sma50_arr = sma50_s.to_numpy(dtype=np.float64) if sma50_s is not None else np.full(n_bars, np.nan)
    sma10_arr = sma10_s.to_numpy(dtype=np.float64)
    ema20_arr = ema20_s.to_numpy(dtype=np.float64) if ema20_s is not None else np.full(n_bars, np.nan)
    sma200_arr = sma200_s.to_numpy(dtype=np.float64) if sma200_s is not None else None

    dist_50_atr = ((c_prev - d50_sma) / atr14) if (d50_sma is not None and atr14 and atr14 > 0) else None
    ext_ok = True if dist_50_atr is None else (dist_50_atr < 4.0)

    sma50_rising = bool(sma50_s is not None and len(sma50_s) >= 62 and d50_sma is not None and math.isfinite(float(sma50_s.iloc[-11])) and d50_sma > float(sma50_s.iloc[-11]))
    hi52 = float(highs_s.tail(252).max())
    off_52wh_pct = ((c_prev / hi52 - 1.0) * 100.0) if hi52 > 0 else 0.0
    above_200 = True if d200_sma is None else (c_prev > d200_sma)
    if is_ipo:
        stage2_ok = bool(c_prev >= (d10_sma or d6_ema))
    else:
        stage2_ok = bool((d50_sma is not None and c_prev > d50_sma) and (d20_ema is not None and d50_sma is not None and d20_ema > d50_sma) and sma50_rising and above_200 and (off_52wh_pct >= -25.0))

    rs_val = int(rs_rating) if rs_rating is not None else None
    rs_tier = "90+" if (rs_val is not None and rs_val >= 90) else ("80-89" if (rs_val is not None and rs_val >= 80) else ("<80" if rs_val is not None else "—"))

    session_low, session_high, last_px = _compute_session_extremes(intraday_bars, quote, now)
    ref_px = last_px if (last_px is not None and last_px > 0) else c_prev

    # Support levels: Price U&R (or IPO base low for IPOs) + Drendel Support/Resistance Gaps
    price_ur = _find_price_ur_low(df_prev, c_prev, session_low) if not is_ipo else None
    ipo_ur_low: Optional[Dict[str, Any]] = None
    if is_ipo:
        first_k = min(5, n_bars)
        ipo_min_idx = int(np.argmin(l_np[:first_k]))
        ipo_px = float(l_np[ipo_min_idx])
        if ipo_px > 0:
            ipo_ur_low = {
                "price": round(ipo_px, 4),
                "date": str(df_prev.index[ipo_min_idx])[:10],
                "tag": "IPO_LOW",
                "age": int(n_bars - 1 - ipo_min_idx),
            }
            if price_ur is None:
                price_ur = ipo_ur_low

    drendel_sup, drendel_res, window_sill_ur = _find_drendel_gaps(df_prev, c_prev)

    # Recent OWL Catalysts (BGU / BFBGU / GUPP) + latest bar tags
    recent_gap_cat, owl_tags = _detect_recent_owl_catalysts(
        df_prev=df_prev,
        sma50_arr=sma50_arr,
        atr_ref_arr=atr_ref_arr,
        vol_avg50_arr=vol_avg50_arr,
        high_52w=hi52,
        dvol_avg50=dvol_avg50_val,
        sma10_arr=sma10_arr,
        ema20_arr=ema20_arr,
        sma200_arr=sma200_arr,
        window_sill_ur=window_sill_ur,
    )
    bgu_low_px: Optional[float] = None
    bgu_flip_short = False
    if recent_gap_cat is not None:
        bl = float(recent_gap_cat["low"])
        rel_bgu = (c_prev - bl) / bl if bl > 0 else 99.0
        if -0.05 <= rel_bgu <= 0.18:
            bgu_low_px = bl
            check_lo = session_low if (session_low is not None and session_low > 0) else ref_px
            if check_lo < bl and ref_px < bl * 1.002 and recent_gap_cat["bars_ago"] >= 1:
                bgu_flip_short = True

    # Live long-side undercut families against today's session_low
    undercut_families: List[str] = []
    undercut_hits: List[str] = []
    if session_low is not None and session_low > 0:
        if ext_ok:
            ma_hit_labels: List[str] = []
            for lbl, m_arr, m_val in (
                ("10D", sma10_arr, d10_sma),
                ("20E", ema20_arr, d20_ema),
                ("50D", sma50_arr, d50_sma),
            ):
                if m_val is None or not math.isfinite(m_val) or m_val <= 0:
                    continue
                ca, cb = _consec_above_and_below(c_np, m_arr)
                eligible = (ca >= 5) or (cb in (1, 2))
                if eligible and session_low <= m_val:
                    ma_hit_labels.append(lbl)
            if is_ipo and session_low <= d6_ema and c_prev >= d6_ema * 0.99:
                ma_hit_labels.append("6E")
            if ma_hit_labels:
                undercut_families.append("MA")
                undercut_hits.extend(ma_hit_labels)

            if drendel_sup and session_low <= float(drendel_sup["top"]):
                undercut_families.append("GAP")
                undercut_hits.append("SupGap" if drendel_sup["state"] == "support" else "UntGap")

        if price_ur and session_low <= float(price_ur["price"]):
            depth_pct = (float(price_ur["price"]) - session_low) / float(price_ur["price"])
            if depth_pct <= 0.20:
                undercut_families.append("UR")
                undercut_hits.append("IPO Low" if price_ur.get("tag") == "IPO_LOW" else "UR Low")

    undercut_any = len(undercut_families) >= 1
    clean_1_of_1 = len(undercut_families) == 1
    multi_slice_warn = len(undercut_families) >= 2

    # Short-Side & 360° Overhead Levels: DTSS, MA Resistance Short, Livermore Century Mark
    dtss_peak = _find_dtss_peak(df_prev, c_prev, session_high) if not is_ipo else None
    up_streak = _consec_up_days(c_np)
    dtss_watch = False
    dtss_active = False
    if dtss_peak is not None:
        pk = float(dtss_peak["price"])
        if -4.0 <= dtss_peak["dist_pct"] <= 3.0 and (up_streak >= 3 or dtss_peak["tested"]):
            dtss_watch = True
        eff_hi = max(prev_high, float(session_high or 0.0))
        if eff_hi >= pk * 0.99 and ref_px < pk:
            dtss_active = True

    short_res_hits: List[str] = []
    short_res_levels: List[Tuple[str, float]] = []
    if not is_ipo:
        for lbl, m_arr, m_val in (
            ("10D", sma10_arr, d10_sma),
            ("20E", ema20_arr, d20_ema),
            ("50D", sma50_arr, d50_sma),
            ("200D", sma200_arr, d200_sma),
        ):
            if m_arr is None or m_val is None or not math.isfinite(m_val) or m_val <= 0:
                continue
            lb = min(5, n_bars)
            below_cnt = sum(
                1 for k in range(n_bars - lb, n_bars)
                if math.isfinite(float(m_arr[k])) and c_np[k] < float(m_arr[k])
            )
            eff_hi = max(prev_high, float(session_high or 0.0))
            if below_cnt >= 3 and c_prev <= m_val * 1.01 and (eff_hi >= m_val * 0.985 or c_prev >= m_val * 0.975):
                short_res_hits.append(lbl)
                short_res_levels.append((lbl, m_val))

    # Livermore $100 Century Mark (for stocks >= $80, within +-4%)
    century_mark: Optional[float] = None
    century_short = False
    if c_prev >= 80.0:
        cm = round(c_prev / 100.0) * 100.0
        if cm >= 100.0 and abs(c_prev - cm) / cm <= 0.04:
            century_mark = float(cm)
            eff_hi = max(prev_high, float(session_high or 0.0))
            if eff_hi >= cm * 0.995 and ref_px < cm:
                century_short = True

    if dtss_active:
        owl_tags.append("DTSS")
    elif dtss_watch:
        owl_tags.append("DTSS Watch")
    if century_short:
        owl_tags.append(f"Century ${int(century_mark)}")
    if bgu_flip_short:
        owl_tags.append("BGU Flip↓")
    if short_res_hits:
        owl_tags.append(f"MA Res {'/'.join(short_res_hits[:2])}")

    # 2-Step Daily Swing Trailing Guide (strictly causal from last confirmed daily bar)
    ema9_armed = bool(c_prev < d9_ema)
    ema20_armed = bool(d20_ema is not None and c_prev < d20_ema)
    sma10_armed = bool(d10_sma is not None and c_prev < d10_sma)
    swing_guide = {
        "ema9": round(d9_ema, 4),
        "ema9_armed": ema9_armed,
        "ema9_viol_px": round(prev_low, 4) if ema9_armed else None,
        "ema20": round(d20_ema, 4) if d20_ema is not None else None,
        "ema20_armed": ema20_armed,
        "ema20_viol_px": round(prev_low, 4) if ema20_armed else None,
        "sma10": round(d10_sma, 4) if d10_sma is not None else None,
        "sma10_armed": sma10_armed,
        "sma10_viol_px": round(prev_low, 4) if sma10_armed else None,
    }

    # Martin Luk Masterclass metrics
    luk_metrics = _compute_luk_masterclass_data(
        df_prev=df_prev,
        c_prev=c_prev,
        d20_ema=d20_ema,
        session_low=session_low,
        session_high=session_high,
        last_px=ref_px,
        symbol=sym if not skip_h1 else "",
    )

    # 360° Action Plan (Long Anchor w/ Gil's <=3% rule + Short Flip + Inverse Proxy)
    long_cands: List[Tuple[str, float]] = []
    if bgu_low_px is not None and ref_px >= bgu_low_px * 0.99:
        long_cands.append((f"{recent_gap_cat['type']} Low", bgu_low_px))
    if d10_sma is not None and ref_px >= d10_sma * 0.985:
        long_cands.append(("10-DMA", d10_sma))
    if is_ipo and ref_px >= d6_ema * 0.985:
        long_cands.append(("6-EMA", d6_ema))
    if d20_ema is not None and ref_px >= d20_ema * 0.985:
        long_cands.append(("20-DEMA", d20_ema))
    if d50_sma is not None and ref_px >= d50_sma * 0.985:
        long_cands.append(("50-DMA", d50_sma))
    if price_ur is not None and ref_px >= float(price_ur["price"]) * 0.985:
        long_cands.append(("IPO Low" if price_ur.get("tag") == "IPO_LOW" else "U&R Low", float(price_ur["price"])))
    if long_cands:
        long_anchor_lbl, long_anchor_px = min(long_cands, key=lambda x: abs(ref_px - x[1]))
        long_dist_pct = ((ref_px - long_anchor_px) / long_anchor_px) * 100.0
    else:
        long_anchor_lbl, long_anchor_px, long_dist_pct = "—", None, None
    within_3pct_rule = bool(long_dist_pct is not None and -1.0 <= long_dist_pct <= 3.0)

    short_flip_lbl = "—"
    short_flip_px: Optional[float] = None
    if bgu_flip_short and bgu_low_px is not None:
        short_flip_lbl, short_flip_px = f"<{recent_gap_cat['type']} Low", bgu_low_px
    elif century_short and century_mark is not None:
        short_flip_lbl, short_flip_px = f"CM ${int(century_mark)}", century_mark
    elif dtss_active and dtss_peak is not None:
        short_flip_lbl, short_flip_px = "DTSS Peak", float(dtss_peak["price"])
    elif short_res_levels:
        s_lbl, s_px = min(short_res_levels, key=lambda x: abs(ref_px - x[1]))
        short_flip_lbl, short_flip_px = f"{s_lbl} Res", s_px
    elif dtss_watch and dtss_peak is not None:
        short_flip_lbl, short_flip_px = "DTSS Watch", float(dtss_peak["price"])
    elif bgu_low_px is not None:
        short_flip_lbl, short_flip_px = f"<{recent_gap_cat['type']} Low", bgu_low_px
    elif century_mark is not None and century_mark >= ref_px * 0.99:
        short_flip_lbl, short_flip_px = f"CM ${int(century_mark)}", century_mark
    elif long_anchor_px is not None:
        short_flip_lbl, short_flip_px = f"<{long_anchor_lbl}", long_anchor_px

    inv_proxy = get_inverse_proxy(sym)
    has_vdu = ("VDU" in owl_tags) or ("Big-Cap VDU" in owl_tags)
    if bgu_flip_short or century_short:
        bias_360 = "SHORT"
    elif dtss_active:
        bias_360 = "TWO-WAY" if (within_3pct_rule and has_vdu) else "SHORT"
    elif short_res_hits and not undercut_any:
        bias_360 = "TWO-WAY" if (within_3pct_rule and (has_vdu or stage2_ok)) else "SHORT"
    elif dtss_watch:
        bias_360 = "EXTENDED / DTSS"
    elif undercut_any and clean_1_of_1 and within_3pct_rule:
        bias_360 = "LONG"
    elif within_3pct_rule and short_flip_px is not None:
        bias_360 = "TWO-WAY"
    else:
        bias_360 = "WAIT"

    plan_360 = {
        "long_anchor": long_anchor_lbl,
        "long_anchor_px": _round_opt(long_anchor_px, 2),
        "long_dist_pct": _round_opt(long_dist_pct, 2),
        "within_3pct_rule": within_3pct_rule,
        "short_flip_lbl": short_flip_lbl,
        "short_flip_px": _round_opt(short_flip_px, 2),
        "inverse_proxy": inv_proxy,
        "bias_360": bias_360,
    }

    qqq_state = qqq_regime.get("state", "CHOP")
    qqq_ok = qqq_state in ("PULLBACK", "BULL")
    if (rs_val or 0) >= 90 and stage2_ok and qqq_ok and not multi_slice_warn and not luk_metrics["is_choppy"]:
        grade = "A+"
    elif (rs_val or 0) >= 80 and stage2_ok and qqq_state != "BEAR" and not multi_slice_warn:
        grade = "A"
    elif multi_slice_warn or qqq_state == "BEAR" or not stage2_ok:
        grade = "CAUTION"
    else:
        grade = "B"

    # Intraday daily-level overlays
    daily_levels: Dict[str, float] = {}
    roc15 = ((c_np[-1] / c_np[-16]) - 1.0) * 100.0 if (n_bars >= 16 and c_np[-16] > 0) else 0.0
    if is_ipo or roc15 >= 20.0:
        daily_levels["D6_EMA"] = round(d6_ema, 4)
    if d10_sma is not None:
        daily_levels["D10_SMA"] = round(d10_sma, 4)
    if d20_ema is not None:
        daily_levels["D20_EMA"] = round(d20_ema, 4)
    if d50_sma is not None:
        daily_levels["D50_SMA"] = round(d50_sma, 4)
    if price_ur and price_ur.get("price"):
        daily_levels["UR_LOW"] = round(float(price_ur["price"]), 4)
    if drendel_sup and drendel_sup.get("top"):
        daily_levels["SUP_GAP"] = round(float(drendel_sup["top"]), 4)
    if drendel_res and drendel_res.get("bottom"):
        daily_levels["RES_GAP"] = round(float(drendel_res["bottom"]), 4)
    if ema20_armed and swing_guide["ema20_viol_px"] is not None:
        daily_levels["SWING_20E_VIOL"] = round(float(swing_guide["ema20_viol_px"]), 4)
    if bgu_low_px is not None:
        daily_levels["BGU_LOW"] = round(float(bgu_low_px), 4)
    if dtss_peak is not None:
        daily_levels["DTSS_PEAK"] = round(float(dtss_peak["price"]), 4)
    if century_mark is not None:
        daily_levels["CENTURY_MARK"] = round(float(century_mark), 4)
    w9 = luk_metrics.get("weekly_ema9")
    if w9 and c_prev > 0 and abs(w9 - c_prev) / c_prev <= 0.15:
        daily_levels["W9_EMA"] = round(float(w9), 4)
    ath_av = luk_metrics.get("ath_avwap")
    if ath_av and c_prev > 0 and abs(ath_av - c_prev) / c_prev <= 0.15:
        daily_levels["ATH_AVWAP"] = round(float(ath_av), 4)

    return {
        "enabled": True,
        "symbol": sym,
        "is_future": False,
        "is_ipo": is_ipo,
        "bar_count": n_bars,
        "as_of_date": str(df_prev.index[-1])[:10],
        "grade": grade,
        "rs_rating": rs_val,
        "rs_tier": rs_tier,
        "stage2_ok": stage2_ok,
        "off_52wh_pct": round(off_52wh_pct, 1),
        "dist_50_atr": _round_opt(dist_50_atr, 2),
        "ext_ok": ext_ok,
        "atr14": _round_opt(atr14, 2),
        "session_low": _round_opt(session_low, 4),
        "session_high": _round_opt(session_high, 4),
        "last_price": _round_opt(ref_px, 4),
        "price_ur": price_ur,
        "drendel_sup": drendel_sup,
        "drendel_res": drendel_res,
        "window_sill_ur": window_sill_ur,
        "recent_gap_catalyst": recent_gap_cat,
        "bgu_low": _round_opt(bgu_low_px, 4),
        "bgu_flip_short": bgu_flip_short,
        "dtss_peak": dtss_peak,
        "dtss_watch": dtss_watch,
        "dtss_active": dtss_active,
        "short_res_hits": short_res_hits,
        "century_mark": _round_opt(century_mark, 2),
        "century_short": century_short,
        "inverse_proxy": inv_proxy,
        "owl_tags": owl_tags,
        "undercut_families": undercut_families,
        "undercut_hits": undercut_hits,
        "undercut_any": undercut_any,
        "clean_1_of_1": clean_1_of_1,
        "multi_slice_warn": multi_slice_warn,
        "afternoon_window": afternoon_window,
        "swing_guide": swing_guide,
        "luk_metrics": luk_metrics,
        "plan_360": plan_360,
        "qqq_regime": qqq_regime,
        "daily_levels": daily_levels,
    }


def compute_morales_setup_context(
    symbol: str,
    intraday_bars: Optional[List[Dict[str, Any]]] = None,
    tf: str = "5m",
    quote: Optional[Dict[str, Any]] = None,
    qqq_quote: Optional[Dict[str, Any]] = None,
    is_future: bool = False,
    now_et: Optional[dt.datetime] = None,
) -> Dict[str, Any]:
    """Live TTL-cached wrapper backed by EPs datastore + IBKR 1D cache + rs_universe_scores.parquet."""
    sym = str(symbol or "").strip().upper().lstrip("/")
    if is_future or not sym:
        now = now_et or dt.datetime.now(ET_TZ)
        return {
            "enabled": False,
            "symbol": sym,
            "is_future": bool(is_future),
            "afternoon_window": bool(now.weekday() < 5 and 1400 <= now.hour * 100 + now.minute <= 1600),
            "qqq_regime": compute_qqq_regime(qqq_quote),
            "daily_levels": {},
        }

    now_m = time.monotonic()
    key = (sym, str(tf or "5m"))
    if quote is None and qqq_quote is None and now_et is None:
        hit = _CTX_CACHE.get(key)
        if hit and (now_m - hit[0]) < _CTX_TTL_SEC:
            return hit[1]

    df_daily = _load_daily_df(sym)
    qqq_df = _load_daily_df("QQQ")
    rs_rating = _load_rs_map().get(sym)
    res = compute_morales_context_from_dfs(
        symbol=sym,
        df_daily=df_daily,
        intraday_bars=intraday_bars,
        quote=quote,
        qqq_df=qqq_df,
        qqq_quote=qqq_quote,
        rs_rating=rs_rating,
        is_future=is_future,
        now_et=now_et,
    )
    if quote is None and qqq_quote is None and now_et is None:
        _CTX_CACHE[key] = (now_m, res)
    return res
