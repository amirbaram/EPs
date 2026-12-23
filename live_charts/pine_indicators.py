"""Pine Script Indicators Engine (620.pine, BB_SS.pine, UC_MA_GAP.pine, tickerInfo.pine).

Faithfully ports all four indicators from `IB/pine/` into fast, zero-extra-IBKR-call Python
routines that reuse EPs institutional engines (`datastore`, `undercut_detectors`,
`drendel_gaps`, `labels`, and `rs_universe_scores.parquet`).
"""

from __future__ import annotations

import datetime as dt
import math
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Optional, Set, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from .bar_cache import compute_overlays

ET_TZ = ZoneInfo("America/New_York")
ROOT_DIR = Path(__file__).resolve().parent.parent
RS_PARQUET_PATH = ROOT_DIR / "data" / "simulations" / "rs_universe_scores.parquet"

_DAILY_CACHE: Dict[str, Tuple[float, Tuple[int, int], pd.DataFrame]] = {}
_H1_CACHE: Dict[str, Tuple[float, int, pd.DataFrame]] = {}
_RS_CACHE: Dict[str, Any] = {"loaded_ts": 0.0, "map": {}}
_ALERT_CACHE: Dict[Tuple[str, str], Tuple[float, Dict[str, Any]]] = {}

_DAILY_TTL_SEC = 60.0
_RS_TTL_SEC = 900.0
_ALERT_TTL_SEC = 10.0
_LIVE_CACHE_DIR = ROOT_DIR / "data" / "live_charts_cache"

MTF_GRID_TFS: Tuple[str, ...] = ("5m", "15m", "30m", "1h", "4h", "1D", "1W")
MTF_BUCKET_SEC: Dict[str, int] = {
    "1m": 60,
    "2m": 120,
    "5m": 300,
    "15m": 900,
    "30m": 1800,
    "1h": 3600,
    "4h": 14400,
}


def _norm_sym(symbol: str) -> str:
    return str(symbol or "").strip().upper().lstrip("/")


def _ema(values: List[float], span: int) -> List[Optional[float]]:
    n = len(values)
    out: List[Optional[float]] = [None] * n
    if n == 0 or span <= 0:
        return out
    alpha = 2.0 / (span + 1.0)
    prev = float(values[0])
    out[0] = prev
    for i in range(1, n):
        v = float(values[i])
        prev = alpha * v + (1.0 - alpha) * prev
        out[i] = prev
    return out


def _wilder_rma(values: List[float], length: int) -> List[Optional[float]]:
    """Pine `ta.rma`: SMA seed over first `length` values, then Wilder smoothing."""
    n = len(values)
    out: List[Optional[float]] = [None] * n
    if n < length or length <= 0:
        return out
    seed = sum(float(v) for v in values[:length]) / float(length)
    out[length - 1] = seed
    prev = seed
    for i in range(length, n):
        prev = prev + (float(values[i]) - prev) / float(length)
        out[i] = prev
    return out


def _fmt_dollar_compact(val: Optional[float]) -> str:
    if val is None or not math.isfinite(val):
        return "—"
    av = abs(val)
    if av >= 1e9:
        return f"${val / 1e9:.2f}B"
    if av >= 1e6:
        return f"${val / 1e6:.1f}M"
    if av >= 1e3:
        return f"${val / 1e3:.0f}K"
    return f"${val:.0f}"


def _fmt_vol_compact(val: Optional[float]) -> str:
    if val is None or not math.isfinite(val):
        return "—"
    av = abs(val)
    if av >= 1e9:
        return f"{val / 1e9:.2f}B"
    if av >= 1e6:
        return f"{val / 1e6:.2f}M"
    if av >= 1e3:
        return f"{val / 1e3:.1f}K"
    return f"{val:.0f}"


def _read_cache_1d_parquet(sym: str) -> Tuple[int, pd.DataFrame]:
    p = _LIVE_CACHE_DIR / f"{sym.replace('/', '_')}_1D.parquet"
    if not p.exists():
        return 0, pd.DataFrame()
    try:
        mtime_ns = int(p.stat().st_mtime_ns)
        raw = pd.read_parquet(p)
        if raw is None or raw.empty or "time" not in raw.columns:
            return mtime_ns, pd.DataFrame()
        work = raw.rename(columns={c: str(c).lower() for c in raw.columns}).copy()
        for col in ("open", "high", "low", "close", "volume"):
            if col not in work.columns:
                work[col] = 0.0
            work[col] = pd.to_numeric(work[col], errors="coerce")
        work = work.dropna(subset=["open", "high", "low", "close", "time"])
        if work.empty:
            return mtime_ns, pd.DataFrame()
        # IBKR 1D bar epochs are UTC midnight of the trading date
        dates = [dt.datetime.fromtimestamp(int(t), tz=dt.timezone.utc).date() for t in work["time"]]
        idx = pd.DatetimeIndex([pd.Timestamp(d) for d in dates])
        out = pd.DataFrame(
            {
                "open": work["open"].to_numpy(dtype=np.float64),
                "high": work["high"].to_numpy(dtype=np.float64),
                "low": work["low"].to_numpy(dtype=np.float64),
                "close": work["close"].to_numpy(dtype=np.float64),
                "volume": work["volume"].fillna(0.0).to_numpy(dtype=np.float64),
            },
            index=idx,
        )
        out = out[~out.index.duplicated(keep="last")].sort_index()
        return mtime_ns, out
    except Exception:
        return 0, pd.DataFrame()


def _load_daily_df(symbol: str) -> pd.DataFrame:
    """Load daily OHLCV merging EPs datastore with fresher IBKR 1D cache bars (supports IPOs)."""
    sym = _norm_sym(symbol)
    if not sym:
        return pd.DataFrame()
    now = time.monotonic()
    ds_mtime = 0
    cache_p = _LIVE_CACHE_DIR / f"{sym.replace('/', '_')}_1D.parquet"
    cache_mtime = int(cache_p.stat().st_mtime_ns) if cache_p.exists() else 0
    try:
        import datastore

        dsp = datastore.bar_path(sym)
        if dsp.exists():
            ds_mtime = int(dsp.stat().st_mtime_ns)
    except Exception:
        ds_mtime = 0
    mtimes = (ds_mtime, cache_mtime)
    hit = _DAILY_CACHE.get(sym)
    if hit and hit[1] == mtimes and (now - hit[0]) < _DAILY_TTL_SEC:
        return hit[2]

    ds_df = pd.DataFrame()
    try:
        import datastore

        raw = datastore.load_bars(sym)
        if raw is not None and len(raw) >= 2:
            work = raw.rename(columns={c: str(c).lower() for c in raw.columns}).sort_index()
            for col in ("open", "high", "low", "close", "volume"):
                if col not in work.columns:
                    work[col] = 0.0
                work[col] = pd.to_numeric(work[col], errors="coerce")
            work = work.dropna(subset=["open", "high", "low", "close"])
            if len(work) >= 2:
                idx = pd.DatetimeIndex([pd.Timestamp(x).normalize().tz_localize(None) for x in work.index])
                ds_df = work[["open", "high", "low", "close", "volume"]].copy()
                ds_df.index = idx
                ds_df = ds_df[~ds_df.index.duplicated(keep="last")].sort_index()
    except Exception:
        ds_df = pd.DataFrame()

    _, cache_df = _read_cache_1d_parquet(sym)
    if ds_df.empty and not cache_df.empty:
        df = cache_df
    elif not ds_df.empty and not cache_df.empty:
        last_ds = ds_df.index[-1]
        newer = cache_df[cache_df.index > last_ds]
        if not newer.empty:
            # Scale IBKR TRADES volume to match datastore consolidated SIP volume baseline
            overlap = ds_df.index.intersection(cache_df.index)
            if len(overlap) >= 5:
                ov_tail = overlap[-25:]
                ratios = (ds_df.loc[ov_tail, "volume"] / cache_df.loc[ov_tail, "volume"].replace(0, np.nan)).dropna()
                ratios = ratios[(ratios > 0.5) & (ratios < 5.0)]
                vol_scale = float(ratios.median()) if len(ratios) >= 3 else 1.0
            else:
                vol_scale = 1.0
            newer = newer.copy()
            newer["volume"] = newer["volume"] * vol_scale
            df = pd.concat([ds_df, newer]).sort_index()
            df = df[~df.index.duplicated(keep="last")]
        else:
            df = ds_df
    else:
        df = ds_df

    _DAILY_CACHE[sym] = (now, mtimes, df)
    return df


def _load_1h_df(symbol: str) -> pd.DataFrame:
    """Load cached IBKR 1h bars from `data/live_charts_cache/{SYM}_1h.parquet` (zero API calls)."""
    sym = _norm_sym(symbol)
    if not sym:
        return pd.DataFrame()
    p = _LIVE_CACHE_DIR / f"{sym.replace('/', '_')}_1h.parquet"
    if not p.exists():
        return pd.DataFrame()
    try:
        mtime_ns = int(p.stat().st_mtime_ns)
    except OSError:
        return pd.DataFrame()
    now = time.monotonic()
    hit = _H1_CACHE.get(sym)
    if hit and hit[1] == mtime_ns and (now - hit[0]) < _DAILY_TTL_SEC:
        return hit[2]
    try:
        raw = pd.read_parquet(p)
        if raw is None or raw.empty:
            return pd.DataFrame()
        work = raw.rename(columns={c: str(c).lower() for c in raw.columns}).copy()
        for col in ("open", "high", "low", "close", "volume"):
            if col not in work.columns:
                work[col] = 0.0
            work[col] = pd.to_numeric(work[col], errors="coerce")
        work = work.dropna(subset=["open", "high", "low", "close"])
        if "time" in work.columns:
            work = work.sort_values("time").reset_index(drop=True)
        _H1_CACHE[sym] = (now, mtime_ns, work)
        return work
    except Exception:
        return pd.DataFrame()


def _load_rs_map() -> Dict[str, int]:
    now = time.monotonic()
    if (now - float(_RS_CACHE.get("loaded_ts", 0.0))) < _RS_TTL_SEC and _RS_CACHE.get("map"):
        return _RS_CACHE["map"]
    rs_map: Dict[str, int] = {}
    if RS_PARQUET_PATH.exists():
        try:
            df = pd.read_parquet(RS_PARQUET_PATH, columns=["symbol", "rs_score"])
            for row in df.itertuples(index=False):
                sym = _norm_sym(row.symbol)
                if sym and row.rs_score is not None and not pd.isna(row.rs_score):
                    rs_map[sym] = int(round(float(row.rs_score)))
        except Exception:
            rs_map = {}
    _RS_CACHE["loaded_ts"] = now
    _RS_CACHE["map"] = rs_map
    return rs_map


def _merge_live_daily_bar(df: pd.DataFrame, quote: Optional[Dict[str, Any]]) -> pd.DataFrame:
    if df is None or df.empty or not quote:
        return df
    last = float(quote.get("last") or 0.0)
    if last <= 0:
        bid = float(quote.get("bid") or 0.0)
        ask = float(quote.get("ask") or 0.0)
        last = 0.5 * (bid + ask) if (bid > 0 and ask > 0) else 0.0
    if last <= 0:
        return df

    now_et = dt.datetime.now(ET_TZ).date()
    try:
        last_idx = df.index[-1]
        last_date = last_idx.date() if hasattr(last_idx, "date") else pd.Timestamp(last_idx).date()
    except Exception:
        return df

    o_px = float(quote.get("open") or last)
    h_px = max(float(quote.get("high") or last), last, o_px)
    l_px = min(float(quote.get("low") or last), last, o_px)
    vol = float(quote.get("volume") or 0.0)

    out = df.copy()
    if now_et == last_date:
        out.iloc[-1, out.columns.get_loc("high")] = max(float(out.iloc[-1]["high"]), h_px)
        out.iloc[-1, out.columns.get_loc("low")] = min(float(out.iloc[-1]["low"]), l_px)
        out.iloc[-1, out.columns.get_loc("close")] = last
        if vol > 0:
            out.iloc[-1, out.columns.get_loc("volume")] = max(float(out.iloc[-1]["volume"]), vol)
    elif now_et > last_date:
        new_ts = pd.Timestamp(now_et)
        row = pd.DataFrame(
            [{"open": o_px, "high": h_px, "low": l_px, "close": last, "volume": vol}],
            index=[new_ts],
        )
        out = pd.concat([out, row])
    return out


def _df_from_bars(bars: List[Dict[str, Any]]) -> pd.DataFrame:
    if not bars:
        return pd.DataFrame()
    rows = []
    idx = []
    for b in bars:
        ts = int(b.get("time") or 0)
        if ts <= 0:
            continue
        idx.append(dt.datetime.fromtimestamp(ts, tz=ET_TZ).replace(tzinfo=None))
        rows.append({
            "open": float(b.get("open") or 0.0),
            "high": float(b.get("high") or 0.0),
            "low": float(b.get("low") or 0.0),
            "close": float(b.get("close") or 0.0),
            "volume": float(b.get("volume") or 0.0),
        })
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows, index=pd.DatetimeIndex(idx))


def _resample_bars(bars: List[Dict[str, Any]], bucket_sec: int) -> List[Dict[str, Any]]:
    if not bars or bucket_sec <= 0:
        return []
    out: List[Dict[str, Any]] = []
    for b in bars:
        ts = int(b.get("time") or 0)
        if ts <= 0:
            continue
        bkt = (ts // bucket_sec) * bucket_sec
        o = float(b.get("open") or 0.0)
        h = float(b.get("high") or 0.0)
        l = float(b.get("low") or 0.0)
        c = float(b.get("close") or 0.0)
        v = float(b.get("volume") or 0.0)
        if out and out[-1]["time"] == bkt:
            cur = out[-1]
            cur["high"] = max(cur["high"], h)
            cur["low"] = min(cur["low"], l)
            cur["close"] = c
            cur["volume"] += v
        else:
            out.append({"time": bkt, "open": o, "high": h, "low": l, "close": c, "volume": v})
    return out


def _rsi_series_and_levels(closes: List[float], length: int = 14, os_lvl: float = 30.0, ob_lvl: float = 70.0) -> Dict[str, Any]:
    """Compute exact Wilder RSI(14) series plus inverse-RSI target prices pOS/pOB."""
    n = len(closes)
    if n < length + 2:
        return {"rsi_series": [None] * n, "pos_series": [None] * n, "pob_series": [None] * n, "rsi": None, "pos_px": None, "pob_px": None}

    gains = [0.0] * n
    losses = [0.0] * n
    for i in range(1, n):
        diff = float(closes[i]) - float(closes[i - 1])
        gains[i] = max(0.0, diff)
        losses[i] = max(0.0, -diff)

    avg_u = _wilder_rma(gains[1:], length)
    avg_d = _wilder_rma(losses[1:], length)
    # Shift back by 1 to align with closes index
    avg_u = [None] + avg_u
    avg_d = [None] + avg_d

    x_os = (100.0 - os_lvl) / os_lvl
    x_ob = ob_lvl / (100.0 - ob_lvl)

    rsi_ser: List[Optional[float]] = [None] * n
    pos_ser: List[Optional[float]] = [None] * n
    pob_ser: List[Optional[float]] = [None] * n
    for i in range(n):
        au = avg_u[i]
        ad = avg_d[i]
        if au is not None and ad is not None:
            if ad == 0.0:
                rsi_ser[i] = 100.0 if au > 0 else 50.0
            else:
                rs = au / ad
                rsi_ser[i] = 100.0 - 100.0 / (1.0 + rs)
        if i >= 1 and avg_u[i - 1] is not None and avg_d[i - 1] is not None:
            c_prev = float(closes[i - 1])
            au_p = float(avg_u[i - 1])
            ad_p = float(avg_d[i - 1])
            pos_ser[i] = c_prev - (length - 1.0) * (au_p * x_os - ad_p)
            pob_ser[i] = c_prev + (length - 1.0) * (ad_p * x_ob - au_p)

    return {
        "rsi_series": rsi_ser,
        "pos_series": pos_ser,
        "pob_series": pob_ser,
        "rsi": round(float(rsi_ser[-1]), 1) if rsi_ser[-1] is not None else None,
        "pos_px": round(float(pos_ser[-1]), 4) if pos_ser[-1] is not None else None,
        "pob_px": round(float(pob_ser[-1]), 4) if pob_ser[-1] is not None else None,
    }


def _dedupe_markers(markers: List[Dict[str, Any]], max_markers: int = 80) -> List[Dict[str, Any]]:
    if not markers:
        return []
    # Lightweight Charts 4.1 requires ascending time order
    valid = [m for m in markers if m.get("time") is not None]
    valid.sort(key=lambda m: (int(m["time"]), str(m.get("text", ""))))
    if len(valid) > max_markers:
        valid = valid[-max_markers:]
    return valid


def _date_to_unix_sec(date_str: str) -> Optional[int]:
    try:
        d = dt.date.fromisoformat(str(date_str)[:10])
        return int(dt.datetime(d.year, d.month, d.day, 0, 0, tzinfo=dt.timezone.utc).timestamp())
    except Exception:
        return None


def _map_date_to_bar_time(date_str: str, bars: List[Dict[str, Any]], tf: str) -> Optional[int]:
    if not bars:
        return None
    target_d = str(date_str)[:10]
    if tf in ("1D", "1W"):
        # Match by UTC/ET date string
        for b in bars:
            ts = int(b["time"])
            bd = dt.datetime.fromtimestamp(ts, tz=dt.timezone.utc).strftime("%Y-%m-%d")
            if bd == target_d:
                return ts
        if tf == "1W":
            for b in bars:
                ts = int(b["time"])
                bd = dt.datetime.fromtimestamp(ts, tz=dt.timezone.utc).strftime("%Y-%m-%d")
                if bd >= target_d:
                    return ts
        return None
    # Intraday: find first bar whose ET date matches target_d
    for b in bars:
        ts = int(b["time"])
        bd = dt.datetime.fromtimestamp(ts, tz=ET_TZ).strftime("%Y-%m-%d")
        if bd == target_d:
            return ts
    return None


# ─────────────────────────────────────────────────────────────────────────────
# 1. Gil Morales 620 Setup (`IB/pine/620.pine`)
# ─────────────────────────────────────────────────────────────────────────────
def compute_morales_620(
    bars: List[Dict[str, Any]],
    is_future: bool = False,
    tf: str = "5m",
) -> Dict[str, Any]:
    """Compute EMA(6), EMA(20), MACD(6,20,9) flip & VWAP cross signals."""
    if not bars or len(bars) < 22:
        return {
            "enabled": True,
            "lines": [],
            "markers": [],
            "latest": {
                "ema6": None,
                "ema20": None,
                "macd": None,
                "signal": None,
                "hist": None,
                "bull_trend": False,
                "macd_bull": False,
                "macd_bear": False,
                "ema_bull": False,
                "ema_bear": False,
                "vwap_bull": False,
                "vwap_bear": False,
                "above_vwap": False,
                "macd_stretch_bull": False,
                "last_signal": "Insufficient bars",
            },
        }

    times = [int(b["time"]) for b in bars]
    closes = [float(b["close"]) for b in bars]
    ema6 = _ema(closes, 6)
    ema20 = _ema(closes, 20)
    macd_line = [
        (float(ema6[i]) - float(ema20[i])) if (ema6[i] is not None and ema20[i] is not None) else 0.0
        for i in range(len(closes))
    ]
    sig_line = _ema(macd_line, 9)
    hist_line = [
        macd_line[i] - float(sig_line[i]) if sig_line[i] is not None else 0.0
        for i in range(len(closes))
    ]

    vwap_by_time: Dict[int, float] = {}
    if tf not in ("1D", "1W"):
        ov = compute_overlays(bars, is_future=is_future, tf=tf, ma_configs=[])
        for pt in ov.get("vwap", []):
            vwap_by_time[int(pt["time"])] = float(pt["value"])

    markers: List[Dict[str, Any]] = []
    start_idx = max(1, len(bars) - 80)
    last_signal = "Neutral"
    macd_bull_last = macd_bear_last = ema_bull_last = ema_bear_last = False
    vwap_bull_last = vwap_bear_last = False
    macd_stretch_bull_last = False
    above_vwap_last = False
    spread_arr = [abs(macd_line[i] - float(sig_line[i])) if sig_line[i] is not None else 0.0 for i in range(len(bars))]

    for i in range(start_idx, len(bars)):
        t = times[i]
        m_bull = hist_line[i - 1] <= 0.0 and hist_line[i] > 0.0
        m_bear = hist_line[i - 1] >= 0.0 and hist_line[i] < 0.0
        e_bull = ema6[i - 1] is not None and ema20[i - 1] is not None and ema6[i] is not None and ema20[i] is not None and ema6[i - 1] <= ema20[i - 1] and ema6[i] > ema20[i]
        e_bear = ema6[i - 1] is not None and ema20[i - 1] is not None and ema6[i] is not None and ema20[i] is not None and ema6[i - 1] >= ema20[i - 1] and ema6[i] < ema20[i]
        v_prev = vwap_by_time.get(times[i - 1])
        v_cur = vwap_by_time.get(t)
        v_bull = v_prev is not None and v_cur is not None and closes[i - 1] <= v_prev and closes[i] > v_cur
        v_bear = v_prev is not None and v_cur is not None and closes[i - 1] >= v_prev and closes[i] < v_cur
        # Downward MACD stretch hook: spread > 90th pctile of trailing <=78 bars & hist curling up
        m_stretch_bull = False
        if i >= 20 and hist_line[i] < 0.0 and hist_line[i] > hist_line[i - 1]:
            win = spread_arr[max(0, i - 78) : i]
            if len(win) >= 20:
                p90 = float(np.percentile(win, 90))
                if p90 > 0.0 and spread_arr[i] > p90:
                    m_stretch_bull = True

        if m_bull:
            markers.append({"time": t, "position": "belowBar", "color": "#22c55e", "shape": "arrowUp", "text": "620 M+"})
            last_signal = "MACD Bull"
        elif m_bear:
            markers.append({"time": t, "position": "aboveBar", "color": "#ef4444", "shape": "arrowDown", "text": "620 M-"})
            last_signal = "MACD Bear"
        elif m_stretch_bull:
            markers.append({"time": t, "position": "belowBar", "color": "#facc15", "shape": "circle", "text": "620 STR"})
            last_signal = "MACD Stretch+"
        if e_bull:
            markers.append({"time": t, "position": "belowBar", "color": "#38bdf8", "shape": "circle", "text": "6/20+"})
            last_signal = "EMA 6/20+"
        elif e_bear:
            markers.append({"time": t, "position": "aboveBar", "color": "#f97316", "shape": "circle", "text": "6/20-"})
            last_signal = "EMA 6/20-"

        if i == len(bars) - 1:
            macd_bull_last = m_bull
            macd_bear_last = m_bear
            ema_bull_last = e_bull
            ema_bear_last = e_bear
            vwap_bull_last = v_bull
            vwap_bear_last = v_bear
            macd_stretch_bull_last = m_stretch_bull
            above_vwap_last = bool(v_cur is not None and closes[i] > v_cur)

    pts_6 = [{"time": times[i], "value": round(float(ema6[i]), 4)} for i in range(len(bars)) if ema6[i] is not None]
    pts_20 = [{"time": times[i], "value": round(float(ema20[i]), 4)} for i in range(len(bars)) if ema20[i] is not None]

    return {
        "enabled": True,
        "lines": [
            {"id": "p620_ema6", "label": "620 EMA6", "color": "#22c55e", "points": pts_6},
            {"id": "p620_ema20", "label": "620 EMA20", "color": "#ef4444", "points": pts_20},
        ],
        "markers": _dedupe_markers(markers, max_markers=60),
        "latest": {
            "ema6": round(float(ema6[-1]), 4) if ema6[-1] is not None else None,
            "ema20": round(float(ema20[-1]), 4) if ema20[-1] is not None else None,
            "macd": round(float(macd_line[-1]), 4),
            "signal": round(float(sig_line[-1]), 4) if sig_line[-1] is not None else None,
            "hist": round(float(hist_line[-1]), 4),
            "bull_trend": bool(ema6[-1] is not None and ema20[-1] is not None and ema6[-1] > ema20[-1]),
            "macd_bull": macd_bull_last,
            "macd_bear": macd_bear_last,
            "ema_bull": ema_bull_last,
            "ema_bear": ema_bear_last,
            "vwap_bull": vwap_bull_last,
            "vwap_bear": vwap_bear_last,
            "above_vwap": above_vwap_last,
            "macd_stretch_bull": macd_stretch_bull_last,
            "last_signal": last_signal,
        },
    }


# ─────────────────────────────────────────────────────────────────────────────
# 2. Back Burner, EMA Cloud & MTF RSI Grid / Superstack (`IB/pine/BB_SS.pine`)
# ─────────────────────────────────────────────────────────────────────────────
def _tf_bars_for_grid(
    symbol: str,
    target_tf: str,
    active_tf: str,
    active_bars: List[Dict[str, Any]],
    series_lookup: Optional[Callable[[str, str], Optional[List[Dict[str, Any]]]]] = None,
    quote: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    if target_tf == active_tf and active_bars:
        return active_bars
    if series_lookup is not None:
        cached = series_lookup(symbol, target_tf)
        if cached and len(cached) >= 16:
            return cached
    if target_tf in ("1D", "1W"):
        ddf = _merge_live_daily_bar(_load_daily_df(symbol), quote)
        if ddf is not None and not ddf.empty:
            if target_tf == "1W":
                wk = ddf.resample("W-FRI").agg(
                    {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
                ).dropna(subset=["open", "high", "low", "close"])
                return [
                    {"time": int(ts.timestamp()), "open": float(r.open), "high": float(r.high), "low": float(r.low), "close": float(r.close), "volume": float(r.volume)}
                    for ts, r in wk.tail(160).iterrows()
                ]
            return [
                {"time": int(ts.timestamp()), "open": float(r.open), "high": float(r.high), "low": float(r.low), "close": float(r.close), "volume": float(r.volume)}
                for ts, r in ddf.tail(220).iterrows()
            ]
        return []
    # Resample intraday from 5m / active_bars if target_tf is coarser
    src = None
    if series_lookup is not None:
        for base_tf in ("5m", "1m", "2m"):
            cand = series_lookup(symbol, base_tf)
            if cand and len(cand) >= 20:
                src = (base_tf, cand)
                break
    if src is None and active_bars and active_tf in MTF_BUCKET_SEC:
        src = (active_tf, active_bars)
    if src is not None:
        base_tf, base_bars = src
        src_sec = MTF_BUCKET_SEC.get(base_tf, 300)
        tgt_sec = MTF_BUCKET_SEC.get(target_tf, 300)
        if tgt_sec > src_sec:
            return _resample_bars(base_bars, tgt_sec)
        if tgt_sec == src_sec:
            return base_bars
    return []


def compute_bb_ss(
    symbol: str,
    bars: List[Dict[str, Any]],
    tf: str = "5m",
    min_tick: float = 0.01,
    series_lookup: Optional[Callable[[str, str], Optional[List[Dict[str, Any]]]]] = None,
    quote: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compute Back Burner triggers, EMA 12/50 trend cloud, MTF RSI Grid & Superstack."""
    sym = _norm_sym(symbol)
    if not bars or len(bars) < 20:
        return {
            "enabled": True,
            "lines": [],
            "markers": [],
            "grid": [],
            "latest": {
                "trend": "NEUT",
                "armed": False,
                "ref_ath": None,
                "pos_px": None,
                "pob_px": None,
                "bb_fire": False,
                "os_depth": 0,
                "ob_depth": 0,
                "superstack_os": False,
                "superstack_ob": False,
                "ss_label": "",
            },
        }

    times = [int(b["time"]) for b in bars]
    highs = [float(b["high"]) for b in bars]
    lows = [float(b["low"]) for b in bars]
    closes = [float(b["close"]) for b in bars]

    ema12 = _ema(closes, 12)
    ema50 = _ema(closes, 50)
    rsi_info = _rsi_series_and_levels(closes, length=14, os_lvl=30.0, ob_lvl=70.0)
    pos_ser = rsi_info["pos_series"]

    # Back Burner state machine (armed after new ATH, fires on low <= pOS)
    running_ath = highs[0]
    ref_ath = highs[0]
    armed = False
    bb_markers: List[Dict[str, Any]] = []
    bb_fire_live = False
    min_emit = max(1, len(bars) - 120)
    for i in range(1, len(bars)):
        h_i = highs[i]
        l_i = lows[i]
        if h_i > ref_ath + min_tick:
            armed = True
        if h_i > running_ath:
            running_ath = h_i
        pos_i = pos_ser[i]
        if armed and pos_i is not None and l_i <= pos_i:
            armed = False
            ref_ath = running_ath
            if i >= min_emit:
                bb_markers.append({
                    "time": times[i],
                    "position": "belowBar",
                    "color": "#22d3ee",
                    "shape": "arrowUp",
                    "text": f"BB {tf}",
                })
            if i >= len(bars) - 2:
                bb_fire_live = True

    # MTF RSI Grid & Superstack
    grid: List[Dict[str, Any]] = []
    for gtf in MTF_GRID_TFS:
        gbars = _tf_bars_for_grid(sym, gtf, tf, bars, series_lookup=series_lookup, quote=quote)
        if len(gbars) >= 16:
            g_closes = [float(x["close"]) for x in gbars]
            g_rsi = _rsi_series_and_levels(g_closes, length=14, os_lvl=30.0, ob_lvl=70.0)
            rv = g_rsi["rsi"]
            state = "NEUT"
            if rv is not None:
                if rv <= 25.0:
                    state = "EX_OS"
                elif rv <= 30.0:
                    state = "OS"
                elif rv >= 75.0:
                    state = "EX_OB"
                elif rv >= 70.0:
                    state = "OB"
            grid.append({
                "tf": gtf,
                "rsi": rv,
                "pos_px": g_rsi["pos_px"],
                "pob_px": g_rsi["pob_px"],
                "state": state,
            })
        else:
            grid.append({"tf": gtf, "rsi": None, "pos_px": None, "pob_px": None, "state": "NA"})

    os_depth = 0
    for row in grid:
        if row["rsi"] is not None and row["rsi"] <= 25.0:
            os_depth += 1
        elif row["rsi"] is not None:
            break

    ob_depth = 0
    for row in grid:
        if row["rsi"] is not None and row["rsi"] >= 75.0:
            ob_depth += 1
        elif row["rsi"] is not None:
            break

    ss_os = os_depth >= 3
    ss_ob = ob_depth >= 3
    ss_label = ""
    if ss_os:
        top_tf = grid[os_depth - 1]["tf"].upper()
        ss_label = f"{top_tf} OS"
        bb_markers.append({
            "time": times[-1],
            "position": "belowBar",
            "color": "#fbbf24",
            "shape": "arrowUp",
            "text": ss_label,
        })
    elif ss_ob:
        top_tf = grid[ob_depth - 1]["tf"].upper()
        ss_label = f"{top_tf} OB"
        bb_markers.append({
            "time": times[-1],
            "position": "aboveBar",
            "color": "#f472b6",
            "shape": "arrowDown",
            "text": ss_label,
        })

    pts_12 = [{"time": times[i], "value": round(float(ema12[i]), 4)} for i in range(len(bars)) if ema12[i] is not None]
    pts_50 = [{"time": times[i], "value": round(float(ema50[i]), 4)} for i in range(len(bars)) if ema50[i] is not None]
    trend = "LONG" if (ema12[-1] is not None and ema50[-1] is not None and ema12[-1] > ema50[-1]) else "SHORT"

    return {
        "enabled": True,
        "lines": [
            {"id": "bb_ema12", "label": "BB EMA12", "color": "#00e676", "points": pts_12},
            {"id": "bb_ema50", "label": "BB EMA50", "color": "#ff5252", "points": pts_50},
        ],
        "markers": _dedupe_markers(bb_markers, max_markers=60),
        "grid": grid,
        "latest": {
            "trend": trend,
            "armed": armed,
            "ref_ath": round(float(ref_ath), 4),
            "pos_px": rsi_info["pos_px"],
            "pob_px": rsi_info["pob_px"],
            "bb_fire": bb_fire_live,
            "os_depth": os_depth,
            "ob_depth": ob_depth,
            "superstack_os": ss_os,
            "superstack_ob": ss_ob,
            "ss_label": ss_label,
        },
    }


# ─────────────────────────────────────────────────────────────────────────────
# 3. Undercut MA & Drendel Gaps (`IB/pine/UC_MA_GAP.pine`, 8796 Parity)
# ─────────────────────────────────────────────────────────────────────────────
def compute_uc_ma_gap(
    symbol: str,
    bars: List[Dict[str, Any]],
    tf: str = "5m",
    quote: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Reuse EPs `undercut_detectors` & `drendel_gaps` for 8796-parity zones & alerts."""
    sym = _norm_sym(symbol)
    work_df = _merge_live_daily_bar(_load_daily_df(sym), quote)
    if work_df is None or len(work_df) < 30:
        work_df = _df_from_bars(bars)
    if work_df is None or len(work_df) < 20:
        return {
            "enabled": True,
            "gap_boxes": [],
            "markers": [],
            "latest": {
                "atr14": None,
                "dist_50sma_atr": None,
                "ext_ok": True,
                "ma_triggered": [],
                "uc_ma_fire": False,
                "uc_gap_fire": False,
                "uc_any_fire": False,
                "ma_details": {},
                "active_support": 0,
                "active_untested": 0,
                "active_resistance": 0,
            },
        }

    import drendel_gaps
    import undercut_detectors

    ma_res = undercut_detectors.detect_ma_undercuts(
        work_df,
        threshold_atr=0.0,
        min_bars_above=5,
        atr_length=14,
        mas=("ema10", "ema20", "sma50"),
        lookback_bars=260,
    )
    gap_res = drendel_gaps.detect_gap_undercuts(
        work_df,
        threshold_atr=0.0,
        include_untested=True,
        atr_length=14,
        lookback_bars=260,
    )

    ma_state = ma_res.latest_state or {}
    gap_state = gap_res.latest_state or {}
    atr14 = ma_state.get("uc_ma_atr14") or gap_state.get("uc_gap_atr14")
    last_close = float(work_df["close"].iloc[-1])
    sma50_val = float(work_df["close"].rolling(50).mean().iloc[-1]) if len(work_df) >= 50 else None
    dist_50sma_atr = None
    ext_ok = True
    if atr14 and atr14 > 0 and sma50_val is not None and not math.isnan(sma50_val):
        dist_50sma_atr = round((last_close - sma50_val) / float(atr14), 2)
        ext_ok = abs(dist_50sma_atr) < 4.0

    # Active gap boxes (up to 8 most recent)
    active_sorted = sorted(gap_res.gaps_result.active_gaps, key=lambda g: g.day2_date, reverse=True)[:8]
    gap_boxes: List[Dict[str, Any]] = []
    for g in active_sorted:
        st_ts = _map_date_to_bar_time(g.day2_date, bars, tf) or _date_to_unix_sec(g.day2_date) or 0
        gap_boxes.append({
            "id": int(g.gap_id),
            "start_time": int(st_ts),
            "day2_date": g.day2_date,
            "bottom": round(float(g.bottom), 4),
            "top": round(float(g.top), 4),
            "state": g.state,
            "direction": g.direction,
            "gap_pct": round(float(g.gap_pct), 2),
        })

    # Recent markers mapped to active chart bars
    markers: List[Dict[str, Any]] = []
    short_map = undercut_detectors.MA_UNDERCUT_SHORT
    for ma_name, ev_list in ma_res.events_by_ma.items():
        for ev in ev_list[-12:]:
            mt = _map_date_to_bar_time(ev.date, bars, tf)
            if mt is not None:
                markers.append({
                    "time": mt,
                    "position": "belowBar",
                    "color": "#38bdf8",
                    "shape": "arrowUp",
                    "text": f"UC {short_map.get(ma_name, ma_name.upper())}",
                })
    for ev in gap_res.events[-15:]:
        mt = _map_date_to_bar_time(ev.date, bars, tf)
        if mt is not None:
            is_sup = ev.prev_gap_state == "support"
            markers.append({
                "time": mt,
                "position": "belowBar",
                "color": "#22c55e" if is_sup else "#a855f7",
                "shape": "arrowUp",
                "text": "UC SUP" if is_sup else "UC GAP",
            })

    ma_details_out: Dict[str, Any] = {}
    raw_details = ma_state.get("uc_ma_details", {})
    for m_key in ("ema10", "ema20", "sma50"):
        d = raw_details.get(m_key, {})
        ma_details_out[m_key] = {
            "price": round(float(d["ma_price"]), 4) if d.get("ma_price") is not None else None,
            "consec_above": int(d.get("consec_above") or 0),
            "eligible": bool(d.get("eligible", False)),
            "triggered": m_key in ma_res.triggered_mas,
        }

    uc_ma_fire = bool(ma_res.is_current_undercut)
    uc_gap_fire = bool(gap_res.is_current_undercut)

    return {
        "enabled": True,
        "gap_boxes": gap_boxes,
        "markers": _dedupe_markers(markers, max_markers=60),
        "latest": {
            "atr14": round(float(atr14), 4) if atr14 else None,
            "dist_50sma_atr": dist_50sma_atr,
            "ext_ok": ext_ok,
            "ma_triggered": list(ma_res.triggered_mas),
            "uc_ma_fire": uc_ma_fire,
            "uc_gap_fire": uc_gap_fire,
            "uc_any_fire": uc_ma_fire or uc_gap_fire,
            "ma_details": ma_details_out,
            "active_support": int(gap_state.get("active_support_count") or 0),
            "active_untested": int(gap_state.get("active_untested_count") or 0),
            "active_resistance": int(gap_state.get("active_resistance_count") or 0),
        },
    }


# ─────────────────────────────────────────────────────────────────────────────
# 4. Swing Data / Ticker Info Panel (`IB/pine/tickerInfo.pine`)
# ─────────────────────────────────────────────────────────────────────────────
def compute_ticker_info(
    symbol: str,
    quote: Optional[Dict[str, Any]] = None,
    rvol_info: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compute Swing Data metrics: ADR%, ATR, 50DMA dist, LoD, 52W, U/D Vol, RS & Sector."""
    sym = _norm_sym(symbol)
    df = _merge_live_daily_bar(_load_daily_df(sym), quote)

    sector_str = "—"
    industry_str = "—"
    try:
        import labels

        sec = labels.sector(sym)
        if sec:
            sector_str = str(sec)
        ths = labels.themes(sym)
        if ths:
            industry_str = str(ths[0])
    except Exception:
        pass

    rs_rating = _load_rs_map().get(sym)
    live_rvol = None
    if rvol_info and rvol_info.get("rvol"):
        live_rvol = float(rvol_info["rvol"])
    elif quote and quote.get("rvol"):
        live_rvol = float(quote["rvol"])

    if df is None or len(df) < 15:
        metrics: Dict[str, Any] = {
            "adr_pct": None,
            "atr14": None,
            "atr_pct": None,
            "dist_50sma_atr": None,
            "dist_50sma_pct": None,
            "lod_price": None,
            "lod_dist_pct": None,
            "lod_dist_adr": None,
            "off_52wh_pct": None,
            "off_52wl_pct": None,
            "avg_vol_50d": None,
            "avg_dvol_50d": None,
            "rvol": live_rvol,
            "ud_ratio_50d": None,
            "rs_rating": rs_rating,
            "sector": sector_str,
            "industry": industry_str,
        }
        return {
            "enabled": True,
            "symbol": sym,
            "metrics": metrics,
            "rows": [
                {"k": "RS Rating", "v": str(rs_rating) if rs_rating is not None else "—", "tone": "ok" if (rs_rating or 0) >= 80 else ""},
                {"k": "Sector", "v": sector_str, "tone": ""},
                {"k": "Theme", "v": industry_str, "tone": ""},
            ],
        }

    highs = df["high"].astype(float)
    lows = df["low"].astype(float)
    closes = df["close"].astype(float)
    vols = df["volume"].astype(float)

    close_now = float(closes.iloc[-1])
    prev_close = float(closes.iloc[-2]) if len(closes) >= 2 else close_now

    # ADR% (20d)
    safe_lows = lows.replace(0.0, np.nan)
    adr_pct = float(((highs / safe_lows) - 1.0).tail(20).mean() * 100.0)

    # Wilder ATR(14)
    import swing_pivots as sp

    atr_arr = sp.atr_wilder(highs.to_numpy(dtype=np.float64), lows.to_numpy(dtype=np.float64), closes.to_numpy(dtype=np.float64), length=14)
    atr14 = float(atr_arr[-1]) if len(atr_arr) and not math.isnan(atr_arr[-1]) else None
    atr_pct = (atr14 / close_now * 100.0) if (atr14 and close_now > 0) else None

    # 50 DMA distance
    sma50 = float(closes.rolling(50).mean().iloc[-1]) if len(closes) >= 50 else None
    dist_50sma_pct = ((close_now - sma50) / sma50 * 100.0) if (sma50 and sma50 > 0) else None
    dist_50sma_atr = ((close_now - sma50) / atr14) if (sma50 is not None and atr14 and atr14 > 0) else None

    # LoD distance
    lod_px = float(quote.get("low")) if (quote and quote.get("low") and float(quote["low"]) > 0) else float(lows.iloc[-1])
    lod_dist_pct = ((close_now - lod_px) / lod_px * 100.0) if lod_px > 0 else None
    lod_dist_adr = ((close_now - lod_px) / (close_now * adr_pct / 100.0)) if (adr_pct and close_now > 0) else None

    # 52W High / Low
    hi52 = float(highs.tail(252).max())
    lo52 = float(lows.tail(252).min())
    off_52wh = ((close_now - hi52) / hi52 * 100.0) if hi52 > 0 else None
    off_52wl = ((close_now - lo52) / lo52 * 100.0) if lo52 > 0 else None

    # 50d Avg Vol / $ Vol / RVOL
    avg_vol_50 = float(vols.tail(50).mean())
    avg_dvol_50 = float((closes.tail(50) * vols.tail(50)).mean())
    if live_rvol is None and avg_vol_50 > 0 and prev_close > 0:
        live_rvol = round(float(vols.iloc[-1]) / avg_vol_50, 2)

    # 50d Up/Down Volume Ratio
    c_tail = closes.tail(51).to_numpy(dtype=np.float64)
    v_tail = vols.tail(51).to_numpy(dtype=np.float64)
    up_vol = 0.0
    dn_vol = 0.0
    for i in range(1, len(c_tail)):
        if c_tail[i] > c_tail[i - 1]:
            up_vol += v_tail[i]
        elif c_tail[i] < c_tail[i - 1]:
            dn_vol += v_tail[i]
    ud_ratio = round(up_vol / dn_vol, 2) if dn_vol > 0 else (9.99 if up_vol > 0 else None)

    metrics = {
        "adr_pct": round(adr_pct, 2) if math.isfinite(adr_pct) else None,
        "atr14": round(atr14, 2) if atr14 is not None else None,
        "atr_pct": round(atr_pct, 2) if atr_pct is not None else None,
        "dist_50sma_atr": round(dist_50sma_atr, 2) if dist_50sma_atr is not None else None,
        "dist_50sma_pct": round(dist_50sma_pct, 2) if dist_50sma_pct is not None else None,
        "lod_price": round(lod_px, 2),
        "lod_dist_pct": round(lod_dist_pct, 2) if lod_dist_pct is not None else None,
        "lod_dist_adr": round(lod_dist_adr, 2) if lod_dist_adr is not None else None,
        "off_52wh_pct": round(off_52wh, 2) if off_52wh is not None else None,
        "off_52wl_pct": round(off_52wl, 2) if off_52wl is not None else None,
        "avg_vol_50d": avg_vol_50,
        "avg_dvol_50d": avg_dvol_50,
        "rvol": round(live_rvol, 2) if live_rvol is not None else None,
        "ud_ratio_50d": ud_ratio,
        "rs_rating": rs_rating,
        "sector": sector_str,
        "industry": industry_str,
    }

    dist_tone = "warn" if (dist_50sma_atr is not None and abs(dist_50sma_atr) >= 4.0) else ("ok" if (dist_50sma_atr is not None and -1.0 <= dist_50sma_atr <= 2.0) else "")
    ud_tone = "ok" if (ud_ratio is not None and ud_ratio >= 1.2) else ("err" if (ud_ratio is not None and ud_ratio < 0.85) else "")
    rvol_tone = "ok" if (live_rvol is not None and live_rvol >= 1.5) else ("warn" if (live_rvol is not None and live_rvol <= 0.65) else "")

    rows = [
        {"k": "ADR% (20d)", "v": f"{metrics['adr_pct']:.2f}%" if metrics["adr_pct"] is not None else "—", "tone": ""},
        {"k": "ATR (14)", "v": f"{metrics['atr14']:.2f} ({metrics['atr_pct']:.1f}%)" if metrics["atr14"] is not None else "—", "tone": ""},
        {"k": "50 DMA", "v": f"{dist_50sma_atr:+.2f} ATR ({dist_50sma_pct:+.1f}%)" if dist_50sma_atr is not None else "—", "tone": dist_tone},
        {"k": "LoD Dist", "v": f"{lod_dist_pct:.2f}% ({lod_dist_adr:.2f} ADR)" if lod_dist_pct is not None else "—", "tone": ""},
        {"k": "LoD Price", "v": f"{lod_px:.2f}", "tone": ""},
        {"k": "52W Hi / Lo", "v": f"{off_52wh:+.1f}% / {off_52wl:+.1f}%" if off_52wh is not None else "—", "tone": "ok" if (off_52wh is not None and off_52wh >= -5.0) else ""},
        {"k": "Avg Vol 50d", "v": _fmt_vol_compact(avg_vol_50), "tone": ""},
        {"k": "Avg $V 50d", "v": _fmt_dollar_compact(avg_dvol_50), "tone": ""},
        {"k": "RVOL", "v": f"{live_rvol:.2f}×" if live_rvol is not None else "—", "tone": rvol_tone},
        {"k": "U/D Vol 50d", "v": f"{ud_ratio:.2f}" if ud_ratio is not None else "—", "tone": ud_tone},
        {"k": "RS Rating", "v": str(rs_rating) if rs_rating is not None else "—", "tone": "ok" if (rs_rating or 0) >= 85 else ("err" if (rs_rating is not None and rs_rating < 40) else "")},
        {"k": "Sector", "v": sector_str, "tone": ""},
        {"k": "Theme", "v": industry_str, "tone": ""},
    ]

    return {
        "enabled": True,
        "symbol": sym,
        "metrics": metrics,
        "rows": rows,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Unified Entry Points
# ─────────────────────────────────────────────────────────────────────────────
def compute_tf_ma_value(
    symbol: str,
    ma_type: str,
    ma_len: int,
    tf: str,
    series_lookup: Optional[Callable[[str, str], Optional[List[Dict[str, Any]]]]] = None,
    quote: Optional[Dict[str, Any]] = None,
) -> Optional[float]:
    """Compute latest EMA/SMA value on ANY requested timeframe (`1m`..`1W`)."""
    sym = _norm_sym(symbol)
    per = max(2, min(500, int(ma_len)))
    mt = "sma" if str(ma_type).lower() == "sma" else "ema"
    bars = _tf_bars_for_grid(sym, tf, tf, [], series_lookup=series_lookup, quote=quote)
    if not bars:
        return None
    closes = [float(b["close"]) for b in bars]
    if quote and quote.get("last"):
        last_px = float(quote["last"])
        if last_px > 0:
            closes[-1] = last_px
    if mt == "sma":
        if len(closes) < per:
            return None
        return round(sum(closes[-per:]) / float(per), 4)
    if len(closes) < min(per, 5):
        return None
    ema_vals = _ema(closes, per)
    return round(float(ema_vals[-1]), 4) if ema_vals and ema_vals[-1] is not None else None


def compute_enabled_pine_indicators(
    symbol: str,
    bars: List[Dict[str, Any]],
    tf: str,
    min_tick: float,
    is_future: bool,
    pine_flags: Dict[str, bool],
    quote: Optional[Dict[str, Any]] = None,
    rvol_info: Optional[Dict[str, Any]] = None,
    series_lookup: Optional[Callable[[str, str], Optional[List[Dict[str, Any]]]]] = None,
    hide_past_labels: bool = False,
) -> Dict[str, Any]:
    """Compute only the Pine indicators enabled for `symbol` and aggregate overlays."""
    flags = pine_flags or {}
    out: Dict[str, Any] = {
        "lines": [],
        "markers": [],
        "gap_boxes": [],
        "hide_past_labels": bool(hide_past_labels),
    }
    all_markers: List[Dict[str, Any]] = []
    last_bar_ts = int(bars[-1]["time"]) if bars else None

    def _filter_markers(m_list: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not hide_past_labels:
            return m_list
        if last_bar_ts is None:
            return []
        return [m for m in m_list if int(m.get("time") or 0) == last_bar_ts]

    if flags.get("morales_620"):
        res620 = compute_morales_620(bars, is_future=is_future, tf=tf)
        res620["markers"] = _filter_markers(res620["markers"])
        out["morales_620"] = res620
        out["lines"].extend(res620["lines"])
        all_markers.extend(res620["markers"])

    if flags.get("bb_ss"):
        res_bb = compute_bb_ss(symbol, bars, tf=tf, min_tick=min_tick, series_lookup=series_lookup, quote=quote)
        res_bb["markers"] = _filter_markers(res_bb["markers"])
        out["bb_ss"] = res_bb
        out["lines"].extend(res_bb["lines"])
        all_markers.extend(res_bb["markers"])

    if flags.get("uc_ma_gap"):
        res_uc = compute_uc_ma_gap(symbol, bars, tf=tf, quote=quote)
        res_uc["markers"] = _filter_markers(res_uc["markers"])
        out["uc_ma_gap"] = res_uc
        out["gap_boxes"].extend(res_uc["gap_boxes"])
        all_markers.extend(res_uc["markers"])

    if flags.get("ticker_info"):
        out["ticker_info"] = compute_ticker_info(symbol, quote=quote, rvol_info=rvol_info)

    out["markers"] = _dedupe_markers(all_markers, max_markers=100)
    return out


def evaluate_pine_alert_signals(
    symbol: str,
    quote: Optional[Dict[str, Any]] = None,
    bars: Optional[List[Dict[str, Any]]] = None,
    tf: str = "5m",
    is_future: bool = False,
    min_tick: float = 0.01,
    series_lookup: Optional[Callable[[str, str], Optional[List[Dict[str, Any]]]]] = None,
    needed_groups: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    """Compute lightweight Pine indicator alert signals with short per-symbol+TF TTL caching."""
    sym = _norm_sym(symbol)
    groups = needed_groups or {"620", "bb", "uc", "info"}
    norm_tf = str(tf or "5m")
    cache_key = (sym, norm_tf, ",".join(sorted(groups)))
    now = time.monotonic()
    hit = _ALERT_CACHE.get(cache_key)
    if hit and (now - hit[0]) < _ALERT_TTL_SEC:
        return hit[1]

    eff_bars = bars
    if not eff_bars and ("620" in groups or "bb" in groups or "morales" in groups or "luk_intra" in groups):
        eff_bars = _tf_bars_for_grid(sym, norm_tf, norm_tf, [], series_lookup=series_lookup, quote=quote)

    sig: Dict[str, Any] = {}
    if "620" in groups and eff_bars:
        sig["620"] = compute_morales_620(eff_bars, is_future=is_future, tf=norm_tf)["latest"]
    if "bb" in groups and eff_bars:
        sig["bb"] = compute_bb_ss(sym, eff_bars, tf=norm_tf, min_tick=min_tick, series_lookup=series_lookup, quote=quote)["latest"]
    if "uc" in groups:
        sig["uc"] = compute_uc_ma_gap(sym, eff_bars or [], tf=norm_tf, quote=quote)["latest"]
    if "info" in groups:
        sig["info"] = compute_ticker_info(sym, quote=quote)["metrics"]
    if "morales" in groups:
        from .morales_context import compute_morales_setup_context

        ctx = compute_morales_setup_context(
            sym,
            intraday_bars=eff_bars or [],
            tf=norm_tf,
            quote=quote,
            is_future=is_future,
        )
        m620 = sig.get("620") or (compute_morales_620(eff_bars, is_future=is_future, tf=norm_tf)["latest"] if eff_bars else {})
        sig["morales"] = {**ctx, "m620": m620}
    if "luk_intra" in groups:
        # Prior completed bar high/low for Luk intraminute 1m-inside-5m/15m breakouts
        prev_hi: Optional[float] = None
        prev_lo: Optional[float] = None
        if eff_bars and len(eff_bars) >= 2:
            prev_b = eff_bars[-2]
            try:
                prev_hi = float(prev_b.get("high") or 0.0) or None
                prev_lo = float(prev_b.get("low") or 0.0) or None
            except Exception:
                prev_hi, prev_lo = None, None
        from .morales_context import compute_morales_setup_context

        ctx_l = sig.get("morales") or compute_morales_setup_context(
            sym,
            intraday_bars=eff_bars or [],
            tf=norm_tf,
            quote=quote,
            is_future=is_future,
        )
        lm = ctx_l.get("luk_metrics") or {}
        sig["luk_intra"] = {
            "tf": norm_tf,
            "prev_bar_high": prev_hi,
            "prev_bar_low": prev_lo,
            "dist_lod_adr": lm.get("dist_lod_adr"),
            "dist_hod_adr": lm.get("dist_hod_adr"),
            "adr14_pts": lm.get("adr14_pts"),
            "m620": sig.get("620") or {},
        }

    _ALERT_CACHE[cache_key] = (now, sig)
    return sig
