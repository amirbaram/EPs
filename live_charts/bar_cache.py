"""Local Parquet OHLCV bar cache, multi-TF tick roll-up, overlays & synthetic candles."""

from __future__ import annotations

import datetime as dt
import hashlib
import math
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import pandas as pd

from bookmap.config import InstrumentSpec, quantize_price

ET_TZ = ZoneInfo("America/New_York")

ROOT_DIR = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT_DIR / "data" / "live_charts_cache"

TIMEFRAMES: Tuple[str, ...] = ("1m", "2m", "5m", "15m", "1h", "4h", "1D", "1W")
TF_SECONDS: Dict[str, int] = {
    "1m": 60,
    "2m": 120,
    "5m": 300,
    "15m": 900,
    "1h": 3600,
    "4h": 14400,
    "1D": 86400,
    "1W": 604800,
}


def normalize_tf(tf: str) -> str:
    val = str(tf or "5m").strip()
    if val in TF_SECONDS:
        return val
    low = val.lower()
    mapping = {"1min": "1m", "2min": "2m", "5min": "5m", "15min": "15m", "1d": "1D", "d": "1D", "1w": "1W", "w": "1W", "60m": "1h", "240m": "4h"}
    return mapping.get(low, "5m")


def cache_path_for(symbol: str, tf: str) -> Path:
    safe_sym = str(symbol).upper().replace("/", "_")
    return CACHE_DIR / f"{safe_sym}_{normalize_tf(tf)}.parquet"


def save_bars_parquet(symbol: str, tf: str, bars: List[Dict[str, Any]], cache_dir: Optional[Path] = None) -> Optional[Path]:
    if not bars:
        return None
    base = cache_dir or CACHE_DIR
    base.mkdir(parents=True, exist_ok=True)
    safe_sym = str(symbol).upper().replace("/", "_")
    p = base / f"{safe_sym}_{normalize_tf(tf)}.parquet"
    df = pd.DataFrame(bars)
    for col in ("time", "open", "high", "low", "close", "volume"):
        if col not in df.columns:
            df[col] = 0.0
    df = df[["time", "open", "high", "low", "close", "volume"]].drop_duplicates(subset=["time"], keep="last").sort_values("time")
    df.to_parquet(p, index=False)
    return p


def load_bars_parquet(symbol: str, tf: str, cache_dir: Optional[Path] = None) -> List[Dict[str, Any]]:
    base = cache_dir or CACHE_DIR
    safe_sym = str(symbol).upper().replace("/", "_")
    p = base / f"{safe_sym}_{normalize_tf(tf)}.parquet"
    if not p.exists():
        return []
    try:
        df = pd.read_parquet(p)
        out: List[Dict[str, Any]] = []
        for row in df.itertuples(index=False):
            out.append({
                "time": int(row.time),
                "open": float(row.open),
                "high": float(row.high),
                "low": float(row.low),
                "close": float(row.close),
                "volume": float(row.volume),
            })
        return out
    except Exception:
        return []


class BarSeries:
    """In-memory OHLCV series with live tick candle roll-up."""

    def __init__(self, symbol: str, tf: str, min_tick: float = 0.01, bars: Optional[List[Dict[str, Any]]] = None) -> None:
        self.symbol = symbol.upper()
        self.tf = normalize_tf(tf)
        self.tf_sec = TF_SECONDS[self.tf]
        self.min_tick = min_tick if min_tick > 0 else 0.01
        self.bars: List[Dict[str, Any]] = list(bars or [])

    def update_live_tick(self, price: float, size: float = 0.0, ts_sec: Optional[float] = None) -> Dict[str, Any]:
        if price <= 0:
            return self.bars[-1] if self.bars else {}
        now_s = int(ts_sec if ts_sec is not None else time.time())
        bucket = (now_s // self.tf_sec) * self.tf_sec
        px = quantize_price(price, self.min_tick)
        vol = max(0.0, float(size))

        if not self.bars or bucket > int(self.bars[-1]["time"]):
            bar = {
                "time": bucket,
                "open": px,
                "high": px,
                "low": px,
                "close": px,
                "volume": round(vol, 2),
            }
            self.bars.append(bar)
            if len(self.bars) > 3000:
                self.bars = self.bars[-3000:]
            return bar

        cur = self.bars[-1]
        cur["high"] = max(float(cur["high"]), px)
        cur["low"] = min(float(cur["low"]), px)
        cur["close"] = px
        cur["volume"] = round(float(cur.get("volume", 0.0)) + vol, 2)
        return cur

    def prior_completed_bar(self) -> Optional[Dict[str, Any]]:
        if len(self.bars) >= 2:
            return self.bars[-2]
        return self.bars[-1] if self.bars else None


def _ema_series(closes: List[float], period: int) -> List[Optional[float]]:
    if not closes:
        return []
    k = 2.0 / (period + 1.0)
    out: List[Optional[float]] = []
    val = closes[0]
    for i, c in enumerate(closes):
        if i == 0:
            val = c
        else:
            val = c * k + val * (1.0 - k)
        out.append(round(val, 4) if i >= max(0, period // 3 - 1) else None)
    return out


def _sma_series(closes: List[float], period: int) -> List[Optional[float]]:
    out: List[Optional[float]] = []
    running = 0.0
    for i, c in enumerate(closes):
        running += c
        if i >= period:
            running -= closes[i - period]
        if i + 1 >= period:
            out.append(round(running / period, 4))
        else:
            out.append(None)
    return out


def _session_date_et(ts_sec: int, is_future: bool) -> dt.date:
    """Return ET trading session date for accurate VWAP & PDH/PDL resets.

    - CME futures (is_future=True): 18:00 ET starts next trading session (+6h shift).
    - US equities (is_future=False): 04:00 ET starts extended trading day (-4h shift).
    """
    d_et = dt.datetime.fromtimestamp(int(ts_sec), tz=ET_TZ)
    shifted = d_et + dt.timedelta(hours=6) if is_future else d_et - dt.timedelta(hours=4)
    return shifted.date()


def compute_bar_levels(bars: List[Dict[str, Any]], is_future: bool = False) -> Dict[str, float]:
    """Derive PDH/PDL/PDC (prior session) and HOD/LOD (current session) from loaded bars."""
    if not bars:
        return {}
    by_day: Dict[dt.date, List[Dict[str, Any]]] = {}
    for b in bars:
        try:
            sd = _session_date_et(int(b["time"]), is_future=is_future)
        except Exception:
            continue
        by_day.setdefault(sd, []).append(b)
    if not by_day:
        return {}
    days = sorted(by_day.keys())
    levels: Dict[str, float] = {}
    cur = by_day[days[-1]]
    levels["HOD"] = round(max(float(b["high"]) for b in cur), 4)
    levels["LOD"] = round(min(float(b["low"]) for b in cur), 4)
    if len(days) >= 2:
        prev = by_day[days[-2]]
        levels["PDH"] = round(max(float(b["high"]) for b in prev), 4)
        levels["PDL"] = round(min(float(b["low"]) for b in prev), 4)
        levels["PDC"] = round(float(prev[-1]["close"]), 4)
    return levels


def load_local_daily_bars(symbol: str, tf: str = "1D", limit: int = 1250) -> List[Dict[str, Any]]:
    """Load deep daily/weekly history from local EPs datastore (when available)."""
    sym = str(symbol or "").strip().upper().lstrip("/")
    norm_tf = normalize_tf(tf)
    if not sym or norm_tf not in ("1D", "1W"):
        return []
    try:
        import datastore

        df = datastore.load_bars(sym)
        if df is None or df.empty:
            return []
        df = df.sort_index()
        col_o = "Open" if "Open" in df.columns else "open"
        col_h = "High" if "High" in df.columns else "high"
        col_l = "Low" if "Low" in df.columns else "low"
        col_c = "Close" if "Close" in df.columns else "close"
        col_v = "Volume" if "Volume" in df.columns else "volume"
        work = pd.DataFrame({
            "open": df[col_o].astype(float),
            "high": df[col_h].astype(float),
            "low": df[col_l].astype(float),
            "close": df[col_c].astype(float),
            "volume": df[col_v].astype(float) if col_v in df.columns else 0.0,
        }, index=pd.to_datetime(df.index))
        work = work.dropna(subset=["open", "high", "low", "close"])
        if norm_tf == "1W":
            work = work.resample("W-FRI").agg({
                "open": "first",
                "high": "max",
                "low": "min",
                "close": "last",
                "volume": "sum",
            }).dropna(subset=["open", "high", "low", "close"])
        work = work.tail(max(10, int(limit)))
        out: List[Dict[str, Any]] = []
        for idx, row in work.iterrows():
            ts = int(dt.datetime(idx.year, idx.month, idx.day, tzinfo=dt.timezone.utc).timestamp())
            out.append({
                "time": ts,
                "open": round(float(row["open"]), 4),
                "high": round(float(row["high"]), 4),
                "low": round(float(row["low"]), 4),
                "close": round(float(row["close"]), 4),
                "volume": round(float(row["volume"] or 0.0), 2),
            })
        return out
    except Exception:
        return []


from .rvol_engine import classify_daily_volume_bars


def compute_avwap_series(bars: List[Dict[str, Any]], anchor_ts: int) -> List[Dict[str, Any]]:
    """Compute Anchored VWAP starting from the first bar with `time >= anchor_ts`."""
    out: List[Dict[str, Any]] = []
    pv = 0.0
    vv = 0.0
    started = False
    for b in bars:
        t = int(b["time"])
        if not started:
            if t < int(anchor_ts):
                continue
            started = True
        typ = (float(b["high"]) + float(b["low"]) + float(b["close"])) / 3.0
        vol = float(b.get("volume", 0.0) or 0.0)
        if vol > 0.0:
            pv += typ * vol
            vv += vol
        if vv > 0.0:
            out.append({"time": t, "value": round(pv / vv, 4)})
        else:
            out.append({"time": t, "value": round(typ, 4)})
    return out


def compute_overlays(
    bars: List[Dict[str, Any]],
    is_future: bool = False,
    tf: str = "5m",
    ma_configs: Optional[List[Dict[str, Any]]] = None,
    anchored_vwaps: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Compute dynamic EMAs/SMAs, ET session VWAP, Anchored VWAPs, and OWL 1D volume colors."""
    if not bars:
        return {
            "ema8": [],
            "ema21": [],
            "sma50": [],
            "sma200": [],
            "vwap": [],
            "mas": {},
            "avwaps": [],
            "owl_volume": [],
        }
    norm_tf = normalize_tf(tf)
    times = [int(b["time"]) for b in bars]
    closes = [float(b["close"]) for b in bars]

    def _pack(vals: List[Optional[float]]) -> List[Dict[str, Any]]:
        return [{"time": times[i], "value": v} for i, v in enumerate(vals) if v is not None]

    # Backward-compatible fixed keys
    ema8 = _ema_series(closes, 8)
    ema21 = _ema_series(closes, 21)
    sma50 = _sma_series(closes, 50)
    sma200 = _sma_series(closes, 200)

    # Dynamic user-configured MAs
    eff_mas = ma_configs if ma_configs is not None else [
        {"id": "ema_10", "type": "ema", "period": 10, "color": "#38bdf8", "enabled": True},
        {"id": "ema_20", "type": "ema", "period": 20, "color": "#facc15", "enabled": True},
        {"id": "sma_50", "type": "sma", "period": 50, "color": "#c084fc", "enabled": True},
        {"id": "sma_200", "type": "sma", "period": 200, "color": "#f97316", "enabled": True},
    ]
    mas_out: Dict[str, Dict[str, Any]] = {}
    for cfg in eff_mas:
        if not cfg.get("enabled", True):
            continue
        mtype = str(cfg.get("type", "ema")).lower()
        period = max(2, min(500, int(cfg.get("period", 21))))
        mid = str(cfg.get("id") or f"{mtype}_{period}")
        vals = _ema_series(closes, period) if mtype == "ema" else _sma_series(closes, period)
        mas_out[mid] = {
            "id": mid,
            "type": mtype,
            "period": period,
            "label": f"{mtype.upper()}{period}",
            "color": str(cfg.get("color") or "#38bdf8"),
            "points": _pack(vals),
        }

    # Intraday session VWAP only (skip on 1D/1W where session VWAP is meaningless)
    vwap_pts: List[Dict[str, Any]] = []
    is_daily_or_higher = norm_tf in ("1D", "1W") or (len(times) >= 2 and (times[-1] - times[-2]) >= 86400)
    if not is_daily_or_higher:
        pv = 0.0
        vv = 0.0
        last_day: Optional[dt.date] = None
        for b in bars:
            t = int(b["time"])
            d = _session_date_et(t, is_future=is_future)
            if d != last_day:
                pv = 0.0
                vv = 0.0
                last_day = d
            typ = (float(b["high"]) + float(b["low"]) + float(b["close"])) / 3.0
            vol = float(b.get("volume", 0.0) or 0.0)
            if vol <= 0.0:
                if vv > 0:
                    vwap_pts.append({"time": t, "value": round(pv / vv, 4)})
                else:
                    vwap_pts.append({"time": t, "value": round(typ, 4)})
                continue
            pv += typ * vol
            vv += vol
            vwap_pts.append({"time": t, "value": round(pv / vv, 4)})

    # Per-symbol Anchored VWAPs
    avwaps_out: List[Dict[str, Any]] = []
    for av in anchored_vwaps or []:
        ts = int(av.get("anchor_ts") or 0)
        if ts <= 0:
            continue
        pts = compute_avwap_series(bars, ts)
        avwaps_out.append({
            "id": str(av.get("id")),
            "label": str(av.get("label") or "AVWAP"),
            "color": str(av.get("color") or "#e879f9"),
            "anchor_ts": ts,
            "points": pts,
        })

    owl_vol = classify_daily_volume_bars(bars) if norm_tf == "1D" else []

    return {
        "ema8": _pack(ema8),
        "ema21": _pack(ema21),
        "sma50": _pack(sma50),
        "sma200": _pack(sma200),
        "vwap": vwap_pts,
        "mas": mas_out,
        "avwaps": avwaps_out,
        "owl_volume": owl_vol,
    }


def generate_synthetic_bars(
    spec: InstrumentSpec,
    tf: str = "5m",
    count: int = 220,
    seed: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Generate deterministic realistic OHLCV bars for offline Replay/Sim mode."""
    norm_tf = normalize_tf(tf)
    step_s = TF_SECONDS[norm_tf]
    if seed is None:
        digest = hashlib.md5(f"{spec.symbol}:{norm_tf}".encode("utf-8")).hexdigest()[:8]
        seed = int(digest, 16)
    rng = random.Random(seed)

    now_bucket = (int(time.time()) // step_s) * step_s
    start_ts = now_bucket - (count - 1) * step_s
    px = float(spec.base_price or 100.0)
    vol_pct = 0.0018 * math.sqrt(max(1.0, step_s / 300.0))
    bars: List[Dict[str, Any]] = []
    drift = 0.0

    for i in range(count):
        ts = start_ts + i * step_s
        if i % 18 == 0:
            drift = rng.uniform(-0.35, 0.35) * vol_pct
        o = px
        move = rng.gauss(drift, vol_pct)
        c = max(spec.min_tick * 5, o * (1.0 + move))
        wick_up = abs(rng.gauss(0.0, vol_pct * 0.55)) * o
        wick_dn = abs(rng.gauss(0.0, vol_pct * 0.55)) * o
        h = max(o, c) + wick_up
        l = max(spec.min_tick, min(o, c) - wick_dn)

        o_q = quantize_price(o, spec.min_tick)
        c_q = quantize_price(c, spec.min_tick)
        h_q = quantize_price(max(h, o_q, c_q), spec.min_tick)
        l_q = quantize_price(min(l, o_q, c_q), spec.min_tick)
        base_v = 800.0 if spec.is_future else 45000.0
        vol = round(base_v * rng.uniform(0.35, 2.4) * (1.0 + abs(move) / max(vol_pct, 1e-6) * 0.4), 1)
        bars.append({"time": ts, "open": o_q, "high": h_q, "low": l_q, "close": c_q, "volume": vol})
        px = c_q

    return bars
