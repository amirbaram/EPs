"""Per-ticker Custom Zones, Auto Daily/1H MA & Drendel Gap Zones, and Live Reaction Monitor."""

from __future__ import annotations

from collections import deque
import json
import math
from pathlib import Path
import time
from typing import Any, Deque, Dict, List, Optional, Tuple
import uuid

import pandas as pd

from .book_state import OrderBookState
from .config import DATA_DIR, InstrumentSpec, price_to_tick
from .protocol import DetectorEvent

ZONES_PATH = DATA_DIR / "bookmap_zones.json"
CACHE_DIR = DATA_DIR / "live_charts_cache"

DEFAULT_ZONE_SETTINGS: Dict[str, Any] = {
    "show_daily_mas": True,
    "show_hourly_mas": True,
    "show_4h_mas": True,
    "show_intraday_mas": True,
    "show_drendel_gaps": True,
    "show_trendlab_pivots": True,
    "zone_tol_ticks": 4,
}


def _norm_sym(symbol: str) -> str:
    return str(symbol or "").strip().upper().lstrip("/")


def _clean_settings(raw: Any, fallback: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    base = dict(DEFAULT_ZONE_SETTINGS if fallback is None else fallback)
    if not isinstance(raw, dict):
        return base
    for k in ("show_daily_mas", "show_hourly_mas", "show_4h_mas", "show_intraday_mas", "show_drendel_gaps", "show_trendlab_pivots"):
        if k in raw and raw[k] is not None:
            base[k] = bool(raw[k])
    if "zone_tol_ticks" in raw and raw["zone_tol_ticks"] is not None:
        try:
            base["zone_tol_ticks"] = max(1, min(40, int(raw["zone_tol_ticks"])))
        except Exception:
            pass
    return base


def _clean_color(raw: Any, default: str = "#38bdf8") -> str:
    s = str(raw or default).strip()
    if s.startswith("#") and len(s) in (4, 7):
        return s
    return default


class ZoneStore:
    """Persistent per-symbol custom zones and auto-zone preferences."""

    def __init__(self, path: Path = ZONES_PATH) -> None:
        self.path = path
        self.symbol_settings: Dict[str, Dict[str, Any]] = {}
        self.custom_zones: Dict[str, List[Dict[str, Any]]] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                return
            ss = raw.get("symbol_settings")
            if isinstance(ss, dict):
                for k, v in ss.items():
                    sym = _norm_sym(k)
                    if sym and isinstance(v, dict):
                        self.symbol_settings[sym] = _clean_settings(v)
            cz = raw.get("custom_zones")
            if isinstance(cz, dict):
                for k, v in cz.items():
                    sym = _norm_sym(k)
                    if sym and isinstance(v, list):
                        self.custom_zones[sym] = [dict(it) for it in v if isinstance(it, dict) and it.get("id")]
        except Exception:
            pass

    def _save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "symbol_settings": self.symbol_settings,
                "custom_zones": self.custom_zones,
            }
            self.path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except Exception:
            pass

    def get_settings(self, symbol: str) -> Dict[str, Any]:
        sym = _norm_sym(symbol)
        return _clean_settings(self.symbol_settings.get(sym))

    def update_settings(
        self,
        symbol: str,
        show_daily_mas: Optional[bool] = None,
        show_hourly_mas: Optional[bool] = None,
        show_4h_mas: Optional[bool] = None,
        show_intraday_mas: Optional[bool] = None,
        show_drendel_gaps: Optional[bool] = None,
        show_trendlab_pivots: Optional[bool] = None,
        zone_tol_ticks: Optional[int] = None,
    ) -> Dict[str, Any]:
        sym = _norm_sym(symbol)
        cur = self.get_settings(sym)
        upd: Dict[str, Any] = {}
        if show_daily_mas is not None:
            upd["show_daily_mas"] = bool(show_daily_mas)
        if show_hourly_mas is not None:
            upd["show_hourly_mas"] = bool(show_hourly_mas)
        if show_4h_mas is not None:
            upd["show_4h_mas"] = bool(show_4h_mas)
        if show_intraday_mas is not None:
            upd["show_intraday_mas"] = bool(show_intraday_mas)
        if show_drendel_gaps is not None:
            upd["show_drendel_gaps"] = bool(show_drendel_gaps)
        if show_trendlab_pivots is not None:
            upd["show_trendlab_pivots"] = bool(show_trendlab_pivots)
        if zone_tol_ticks is not None:
            upd["zone_tol_ticks"] = max(1, min(40, int(zone_tol_ticks)))
        cur = _clean_settings(upd, fallback=cur)
        self.symbol_settings[sym] = cur
        self._save()
        return dict(cur)

    def get_custom_zones(self, symbol: str) -> List[Dict[str, Any]]:
        sym = _norm_sym(symbol)
        return [dict(z) for z in self.custom_zones.get(sym, [])]

    def add_zone(
        self,
        symbol: str,
        label: str,
        low: float,
        high: Optional[float] = None,
        color: str = "#38bdf8",
        alert: bool = True,
        min_tick: float = 0.01,
        tol_ticks: Optional[int] = None,
    ) -> Dict[str, Any]:
        sym = _norm_sym(symbol)
        if not sym:
            raise ValueError("Symbol is required.")
        lo = float(low)
        hi = float(high) if (high is not None and float(high) > 0) else lo
        if lo <= 0:
            raise ValueError("Zone price must be positive.")
        if hi < lo:
            lo, hi = hi, lo
        # Single-price level -> expand by half tolerance ticks
        eff_tol = int(tol_ticks if tol_ticks is not None else self.get_settings(sym).get("zone_tol_ticks", 4))
        if abs(hi - lo) < 1e-12:
            half = max(1, eff_tol) * float(min_tick or 0.01)
            lo = max(float(min_tick or 0.01), lo - half)
            hi = hi + half
        lbl = str(label or f"Zone {lo:.2f}").strip()[:28]
        zone = {
            "id": f"zn_{uuid.uuid4().hex[:6]}",
            "symbol": sym,
            "label": lbl,
            "low": round(lo, 4),
            "high": round(hi, 4),
            "mid": round(0.5 * (lo + hi), 4),
            "color": _clean_color(color),
            "kind": "custom",
            "enabled": True,
            "alert": bool(alert),
            "tol_ticks": max(1, min(40, eff_tol)),
        }
        self.custom_zones.setdefault(sym, []).append(zone)
        if len(self.custom_zones[sym]) > 30:
            self.custom_zones[sym] = self.custom_zones[sym][-30:]
        self._save()
        return dict(zone)

    def update_zone(
        self,
        symbol: str,
        zone_id: str,
        enabled: Optional[bool] = None,
        alert: Optional[bool] = None,
    ) -> Optional[Dict[str, Any]]:
        sym = _norm_sym(symbol)
        for z in self.custom_zones.get(sym, []):
            if z.get("id") == zone_id:
                if enabled is not None:
                    z["enabled"] = bool(enabled)
                if alert is not None:
                    z["alert"] = bool(alert)
                self._save()
                return dict(z)
        return None

    def remove_zone(self, symbol: str, zone_id: str) -> bool:
        sym = _norm_sym(symbol)
        lst = self.custom_zones.get(sym)
        if not lst:
            return False
        before = len(lst)
        self.custom_zones[sym] = [z for z in lst if z.get("id") != zone_id]
        if not self.custom_zones[sym]:
            self.custom_zones.pop(sym, None)
        changed = len(self.custom_zones.get(sym, [])) != before
        if changed:
            self._save()
        return changed

    def clear_custom_zones(self, symbol: str) -> None:
        sym = _norm_sym(symbol)
        if self.custom_zones.pop(sym, None) is not None:
            self._save()


def _df_from_bar_dicts(bars: List[Dict[str, Any]]) -> pd.DataFrame:
    if not bars or len(bars) < 2:
        return pd.DataFrame()
    try:
        rows = []
        idx = []
        for b in bars:
            ts = int(b.get("time") or 0)
            if ts <= 0:
                continue
            idx.append(pd.to_datetime(ts, unit="s", utc=True).tz_convert(None))
            rows.append({
                "open": float(b.get("open") or 0.0),
                "high": float(b.get("high") or 0.0),
                "low": float(b.get("low") or 0.0),
                "close": float(b.get("close") or 0.0),
                "volume": float(b.get("volume") or 0.0),
            })
        if len(rows) < 2:
            return pd.DataFrame()
        return pd.DataFrame(rows, index=pd.DatetimeIndex(idx)).sort_index()
    except Exception:
        return pd.DataFrame()


def _load_daily_df_safe(symbol: str, bars_1d: Optional[List[Dict[str, Any]]] = None) -> pd.DataFrame:
    sym = _norm_sym(symbol)
    if bars_1d and len(bars_1d) >= 10:
        df = _df_from_bar_dicts(bars_1d)
        if not df.empty:
            return df
    try:
        import datastore

        raw = datastore.load_bars(sym)
        if raw is not None and len(raw) >= 10:
            work = raw.rename(columns={c: str(c).lower() for c in raw.columns}).sort_index()
            for col in ("open", "high", "low", "close", "volume"):
                if col not in work.columns:
                    work[col] = 0.0
                work[col] = pd.to_numeric(work[col], errors="coerce")
            return work.dropna(subset=["open", "high", "low", "close"])
    except Exception:
        pass
    # Fallback: cached IBKR 1D parquet (used for CME futures like NQ/MNQ/ES/MBT)
    p1d = CACHE_DIR / f"{sym.replace('/', '_')}_1D.parquet"
    if p1d.exists():
        try:
            df_p = pd.read_parquet(p1d)
            if "time" in df_p.columns and len(df_p) >= 10:
                idx = pd.DatetimeIndex(pd.to_datetime(pd.to_numeric(df_p["time"], errors="coerce"), unit="s", utc=True)).tz_convert(None)
                work = df_p[["open", "high", "low", "close", "volume"]].copy()
                work.index = idx
                return work.dropna(subset=["open", "high", "low", "close"]).sort_index()
        except Exception:
            pass
    return pd.DataFrame()


def _load_1h_closes(symbol: str, bars_1h: Optional[List[Dict[str, Any]]] = None) -> List[float]:
    if bars_1h:
        return [float(b["close"]) for b in bars_1h if b.get("close") and float(b["close"]) > 0]
    safe = _norm_sym(symbol).replace("/", "_")
    p1h = CACHE_DIR / f"{safe}_1h.parquet"
    if p1h.exists():
        try:
            df = pd.read_parquet(p1h)
            if "close" in df.columns and len(df) >= 8:
                return [float(x) for x in pd.to_numeric(df["close"], errors="coerce").dropna().tolist()]
        except Exception:
            pass
    p5m = CACHE_DIR / f"{safe}_5m.parquet"
    if p5m.exists():
        try:
            df = pd.read_parquet(p5m)
            if "time" in df.columns and "close" in df.columns and len(df) >= 24:
                df["bkt"] = (pd.to_numeric(df["time"], errors="coerce").fillna(0).astype(int) // 3600) * 3600
                agg = df.groupby("bkt")["close"].last().dropna()
                if len(agg) >= 8:
                    return [float(x) for x in agg.tolist()]
        except Exception:
            pass
    return []


def _load_1h_df_safe(symbol: str, bars_1h: Optional[List[Dict[str, Any]]] = None) -> pd.DataFrame:
    if bars_1h and len(bars_1h) >= 20:
        df = _df_from_bar_dicts(bars_1h)
        if not df.empty:
            return df
    try:
        from .pivot_zones import load_ohlcv_for_tf

        return load_ohlcv_for_tf(_norm_sym(symbol), "1h", cache_dir=CACHE_DIR)
    except Exception:
        return pd.DataFrame()


def _load_4h_df_safe(symbol: str, bars_1h: Optional[List[Dict[str, Any]]] = None) -> pd.DataFrame:
    try:
        from .pivot_zones import load_ohlcv_for_tf

        df = load_ohlcv_for_tf(_norm_sym(symbol), "4h", cache_dir=CACHE_DIR)
        if not df.empty:
            return df
    except Exception:
        pass
    if bars_1h and len(bars_1h) >= 20:
        df_1h = _df_from_bar_dicts(bars_1h)
        if not df_1h.empty:
            try:
                res = (
                    df_1h.resample("4h", label="left", closed="left")
                    .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
                    .dropna(subset=["open", "high", "low", "close"])
                )
                if not res.empty:
                    return res
            except Exception:
                pass
    return pd.DataFrame()


def _load_5m_df_safe(symbol: str, bars_5m: Optional[List[Dict[str, Any]]] = None) -> pd.DataFrame:
    if bars_5m and len(bars_5m) >= 20:
        df = _df_from_bar_dicts(bars_5m)
        if not df.empty:
            return df
    safe = _norm_sym(symbol).replace("/", "_")
    p5m = CACHE_DIR / f"{safe}_5m.parquet"
    if p5m.exists():
        try:
            df_p = pd.read_parquet(p5m)
            if "time" in df_p.columns and "close" in df_p.columns and len(df_p) >= 20:
                idx = pd.DatetimeIndex(pd.to_datetime(pd.to_numeric(df_p["time"], errors="coerce"), unit="s", utc=True)).tz_convert(None)
                cols = [c for c in ("open", "high", "low", "close", "volume") if c in df_p.columns]
                work = df_p[cols].copy()
                work.index = idx
                return work.dropna(subset=["close"]).sort_index()
        except Exception:
            pass
    return pd.DataFrame()


def _load_15m_df_safe(symbol: str) -> pd.DataFrame:
    safe = _norm_sym(symbol).replace("/", "_")
    p15m = CACHE_DIR / f"{safe}_15m.parquet"
    if p15m.exists():
        try:
            df_p = pd.read_parquet(p15m)
            if "time" in df_p.columns and "close" in df_p.columns and len(df_p) >= 20:
                idx = pd.DatetimeIndex(pd.to_datetime(pd.to_numeric(df_p["time"], errors="coerce"), unit="s", utc=True)).tz_convert(None)
                cols = [c for c in ("open", "high", "low", "close", "volume") if c in df_p.columns]
                work = df_p[cols].copy()
                work.index = idx
                return work.dropna(subset=["close"]).sort_index()
        except Exception:
            pass
    return pd.DataFrame()


def _ema_last(closes: List[float], span: int) -> Optional[float]:
    if len(closes) < min(span, 5):
        return None
    alpha = 2.0 / (span + 1.0)
    prev = float(closes[0])
    for v in closes[1:]:
        prev = alpha * float(v) + (1.0 - alpha) * prev
    return prev


def build_auto_zones(
    symbol: str,
    spec: InstrumentSpec,
    settings: Dict[str, Any],
    bars_1h: Optional[List[Dict[str, Any]]] = None,
    bars_1d: Optional[List[Dict[str, Any]]] = None,
    bars_5m: Optional[List[Dict[str, Any]]] = None,
    ref_price: float = 0.0,
) -> List[Dict[str, Any]]:
    """Build Daily MA, 4H/1H MA, Intraday 5m/15m EMA20, TrendLab pivots & Drendel Gap auto-zones."""
    sym = _norm_sym(symbol)
    zones: List[Dict[str, Any]] = []
    tol_ticks = max(1, int(settings.get("zone_tol_ticks", 4)))
    half = tol_ticks * float(spec.min_tick)
    dec = spec.price_decimals

    # 1. Daily Moving Average Zones, Drendel Gaps & Higher-TF TrendLab Pivots
    daily_df = pd.DataFrame()
    if (
        settings.get("show_daily_mas", True)
        or settings.get("show_drendel_gaps", True)
        or settings.get("show_trendlab_pivots", True)
    ):
        daily_df = _load_daily_df_safe(sym, bars_1d=bars_1d)

    if settings.get("show_daily_mas", True) and not daily_df.empty:
        closes = daily_df["close"].astype(float)
        ma_specs = [
            ("d1_ema10", "D1 EMA10", closes.ewm(span=10, adjust=False).mean().iloc[-1] if len(closes) >= 10 else None, "#38bdf8"),
            ("d1_ema20", "D1 EMA20", closes.ewm(span=20, adjust=False).mean().iloc[-1] if len(closes) >= 20 else None, "#facc15"),
            ("d1_sma50", "D1 SMA50", closes.rolling(50).mean().iloc[-1] if len(closes) >= 50 else None, "#c084fc"),
            ("d1_sma200", "D1 SMA200", closes.rolling(200).mean().iloc[-1] if len(closes) >= 200 else None, "#f97316"),
        ]
        for zid, lbl, val, col in ma_specs:
            if val is None or not math.isfinite(float(val)) or float(val) <= 0:
                continue
            v = float(val)
            zones.append({
                "id": f"auto_{zid}",
                "symbol": sym,
                "label": lbl,
                "low": round(max(spec.min_tick, v - half), dec),
                "high": round(v + half, dec),
                "mid": round(v, dec),
                "color": col,
                "kind": "daily_ma",
                "enabled": True,
                "alert": True,
                "tol_ticks": tol_ticks,
            })

    # 2. Hourly (1H) Moving Average Zones
    if settings.get("show_hourly_mas", True):
        h_closes = _load_1h_closes(sym, bars_1h=bars_1h)
        if len(h_closes) >= 10:
            h_specs = [
                ("h1_ema10", "1H EMA10", _ema_last(h_closes, 10), "#22d3ee"),
                ("h1_ema20", "1H EMA20", _ema_last(h_closes, 20), "#34d399"),
                ("h1_sma50", "1H SMA50", (sum(h_closes[-50:]) / 50.0) if len(h_closes) >= 50 else None, "#a78bfa"),
            ]
            for zid, lbl, val, col in h_specs:
                if val is None or not math.isfinite(float(val)) or float(val) <= 0:
                    continue
                v = float(val)
                zones.append({
                    "id": f"auto_{zid}",
                    "symbol": sym,
                    "label": lbl,
                    "low": round(max(spec.min_tick, v - half), dec),
                    "high": round(v + half, dec),
                    "mid": round(v, dec),
                    "color": col,
                    "kind": "hourly_ma",
                    "enabled": True,
                    "alert": True,
                    "tol_ticks": tol_ticks,
                })

    # 2b. 4-Hour (4H) Moving Average Zones
    if settings.get("show_4h_mas", True):
        df_4h = _load_4h_df_safe(sym, bars_1h=bars_1h)
        if not df_4h.empty and "close" in df_4h.columns:
            c4 = pd.to_numeric(df_4h["close"], errors="coerce").dropna()
            h4_specs = [
                ("h4_ema10", "4H EMA10", c4.ewm(span=10, adjust=False).mean().iloc[-1] if len(c4) >= 10 else None, "#0ea5e9"),
                ("h4_ema20", "4H EMA20", c4.ewm(span=20, adjust=False).mean().iloc[-1] if len(c4) >= 20 else None, "#f59e0b"),
                ("h4_sma50", "4H SMA50", c4.rolling(50).mean().iloc[-1] if len(c4) >= 50 else None, "#d946ef"),
            ]
            for zid, lbl, val, col in h4_specs:
                if val is None or not math.isfinite(float(val)) or float(val) <= 0:
                    continue
                v = float(val)
                zones.append({
                    "id": f"auto_{zid}",
                    "symbol": sym,
                    "label": lbl,
                    "low": round(max(spec.min_tick, v - half), dec),
                    "high": round(v + half, dec),
                    "mid": round(v, dec),
                    "color": col,
                    "kind": "h4_ma",
                    "enabled": True,
                    "alert": True,
                    "tol_ticks": tol_ticks,
                })

    # 2c. Intraday (5m / 15m) EMA20 Zones
    if settings.get("show_intraday_mas", True):
        df_5m = _load_5m_df_safe(sym, bars_5m=bars_5m)
        intraday_specs: List[Tuple[str, str, Optional[float], str]] = []
        if not df_5m.empty and "close" in df_5m.columns:
            c5 = pd.to_numeric(df_5m["close"], errors="coerce").dropna()
            if len(c5) >= 20:
                intraday_specs.append(("m5_ema20", "5m EMA20", float(c5.ewm(span=20, adjust=False).mean().iloc[-1]), "#fbbf24"))
            try:
                res15 = df_5m["close"].astype(float).resample("15min", label="left", closed="left").last().dropna()
                if len(res15) >= 20:
                    intraday_specs.append(("m15_ema20", "15m EMA20", float(res15.ewm(span=20, adjust=False).mean().iloc[-1]), "#fb923c"))
            except Exception:
                pass
        if not any(x[0] == "m15_ema20" for x in intraday_specs):
            df_15m = _load_15m_df_safe(sym)
            if not df_15m.empty and "close" in df_15m.columns:
                c15 = pd.to_numeric(df_15m["close"], errors="coerce").dropna()
                if len(c15) >= 20:
                    intraday_specs.append(("m15_ema20", "15m EMA20", float(c15.ewm(span=20, adjust=False).mean().iloc[-1]), "#fb923c"))
        for zid, lbl, val, col in intraday_specs:
            if val is None or not math.isfinite(float(val)) or float(val) <= 0:
                continue
            v = float(val)
            zones.append({
                "id": f"auto_{zid}",
                "symbol": sym,
                "label": lbl,
                "low": round(max(spec.min_tick, v - half), dec),
                "high": round(v + half, dec),
                "mid": round(v, dec),
                "color": col,
                "kind": "intraday_ma",
                "enabled": True,
                "alert": True,
                "tol_ticks": tol_ticks,
            })

    # 3. Drendel 3-State Gap Zones
    if settings.get("show_drendel_gaps", True) and not daily_df.empty and len(daily_df) >= 20:
        try:
            import drendel_gaps

            gr = drendel_gaps.detect_drendel_gaps(daily_df, lookback_bars=260)
            active = list(gr.active_gaps)
            if ref_price > 0:
                active.sort(key=lambda g: abs(0.5 * (g.bottom + g.top) - ref_price))
            else:
                active.sort(key=lambda g: g.day2_date, reverse=True)
            for g in active[:5]:
                col = "#22c55e" if g.state == "support" else ("#ef4444" if g.state == "resistance" else "#94a3b8")
                tag = "SUP" if g.state == "support" else ("RES" if g.state == "resistance" else "UNT")
                sign = "+" if g.direction == "up" else "-"
                zones.append({
                    "id": f"auto_gap_{g.gap_id}",
                    "symbol": sym,
                    "label": f"{tag} GAP {sign}{g.gap_pct:.1f}%",
                    "low": round(float(g.bottom), dec),
                    "high": round(float(g.top), dec),
                    "mid": round(0.5 * (float(g.bottom) + float(g.top)), dec),
                    "color": col,
                    "kind": "drendel_gap",
                    "gap_state": g.state,
                    "enabled": True,
                    "alert": True,
                    "tol_ticks": tol_ticks,
                })
        except Exception:
            pass

    # 4. Higher-TF Causal TrendLab Swing Pivots (1H & 1D only — explicitly skips noisy 5m pivots)
    if settings.get("show_trendlab_pivots", True):
        try:
            from .pivot_zones import build_causal_trendlab_pivot_zones

            dfs_by_tf: Dict[str, pd.DataFrame] = {}
            if not daily_df.empty:
                dfs_by_tf["1D"] = daily_df
            df_1h = _load_1h_df_safe(sym, bars_1h=bars_1h)
            if not df_1h.empty:
                dfs_by_tf["1h"] = df_1h

            now_ns = time.time_ns()
            pre_active, _, _ = build_causal_trendlab_pivot_zones(
                sym,
                spec,
                session_start_ns=now_ns,
                session_end_ns=now_ns,
                pivot_tfs=("1h", "1D"),
                tol_mult=max(0.5, tol_ticks / 4.0),
                dfs_by_tf=dfs_by_tf or None,
            )
            for tf in ("1h", "1D"):
                tf_zones = [
                    z for z in pre_active
                    if z.get("pivot_tf") == tf and int(z.get("prior_touches", 0)) <= 2
                ]
                if not tf_zones:
                    continue
                if tf == "1D":
                    tf_zones = sorted(tf_zones, key=lambda z: int(z.get("pivot_bar", 0)), reverse=True)[:12]
                if ref_price > 0:
                    above = sorted(
                        (z for z in tf_zones if float(z["mid"]) >= ref_price),
                        key=lambda z: float(z["mid"]) - ref_price,
                    )
                    below = sorted(
                        (z for z in tf_zones if float(z["mid"]) < ref_price),
                        key=lambda z: ref_price - float(z["mid"]),
                    )
                    picked: List[Dict[str, Any]] = above[:3] + below[:3]
                    picked_ids = {z["id"] for z in picked}
                    if len(picked) < 6:
                        rem = sorted(
                            (z for z in tf_zones if z["id"] not in picked_ids),
                            key=lambda z: abs(float(z["mid"]) - ref_price),
                        )
                        picked.extend(rem[: 6 - len(picked)])
                else:
                    picked = sorted(tf_zones, key=lambda z: int(z.get("available_ts_ns", 0)), reverse=True)[:6]
                zones.extend(picked)
        except Exception:
            pass

    return zones


class ZoneReactionTracker:
    """Monitors live order-flow, L2 book defense & signals inside active price zones."""

    def __init__(
        self,
        window_sec: float = 45.0,
        cooldown_sec: float = 20.0,
        entry_cooldown_sec: float = 30.0,
    ) -> None:
        self.window_ns = int(window_sec * 1e9)
        self.cooldown_ns = int(cooldown_sec * 1e9)
        self.entry_cooldown_ns = int(entry_cooldown_sec * 1e9)
        self._trades: Dict[str, Deque[Tuple[int, float, str, float]]] = {}
        self._cooldowns: Dict[Tuple[str, str], int] = {}
        self._inside_state: Dict[Tuple[str, str], bool] = {}
        self._entry_cooldowns: Dict[Tuple[str, str], int] = {}
        self._approach_dir: Dict[Tuple[str, str], int] = {}
        self.alert_history: Dict[str, Deque[DetectorEvent]] = {}

    def get_alert_history(self, symbol: str, limit: int = 100) -> List[DetectorEvent]:
        sym = _norm_sym(symbol)
        dq = self.alert_history.get(sym)
        if not dq:
            return []
        return list(dq)[-max(1, int(limit)):]

    def clear_alert_history(self, symbol: str) -> None:
        sym = _norm_sym(symbol)
        self.alert_history.pop(sym, None)

    def record_trade(self, symbol: str, price: float, side: str, size: float, ts_ns: int) -> None:
        sym = _norm_sym(symbol)
        dq = self._trades.setdefault(sym, deque(maxlen=4000))
        dq.append((int(ts_ns), float(price), str(side), float(size)))
        cutoff = int(ts_ns) - self.window_ns
        while dq and dq[0][0] < cutoff:
            dq.popleft()

    def reset_symbol(self, symbol: str) -> None:
        sym = _norm_sym(symbol)
        self._trades.pop(sym, None)
        self.alert_history.pop(sym, None)
        for k in [k for k in self._cooldowns if k[0] == sym]:
            self._cooldowns.pop(k, None)
        for k in [k for k in self._inside_state if k[0] == sym]:
            self._inside_state.pop(k, None)
        for k in [k for k in self._entry_cooldowns if k[0] == sym]:
            self._entry_cooldowns.pop(k, None)
        for k in [k for k in self._approach_dir if k[0] == sym]:
            self._approach_dir.pop(k, None)

    def evaluate(
        self,
        book: OrderBookState,
        zones: List[Dict[str, Any]],
        ofi: Dict[str, float],
        recent_events: List[DetectorEvent],
        now_ns: int,
    ) -> Tuple[List[Dict[str, Any]], List[DetectorEvent]]:
        sym = book.spec.symbol
        px = book.last_price or book.mid_price
        if px <= 0 or not zones:
            return [], []

        mt = book.min_tick
        trades_dq = self._trades.get(sym, deque())
        cutoff_tr = int(now_ns) - self.window_ns
        cutoff_ev = int(now_ns) - 30_000_000_000

        # Top-3 resting L2 imbalance (positive = thicker bids, negative = thicker asks)
        top3_bid = sum(sz for _, sz in sorted(book.bids.items(), key=lambda kv: kv[0], reverse=True)[:3])
        top3_ask = sum(sz for _, sz in sorted(book.asks.items(), key=lambda kv: kv[0])[:3])
        tot3 = top3_bid + top3_ask
        imb3 = (top3_bid - top3_ask) / tot3 if tot3 > 0 else 0.0

        reactions: List[Dict[str, Any]] = []
        emitted: List[DetectorEvent] = []

        for z in zones:
            if not z.get("enabled", True):
                continue
            zlo = float(z["low"])
            zhi = float(z["high"])
            tol = max(1, int(z.get("tol_ticks", 4))) * mt
            eff_lo = zlo - tol
            eff_hi = zhi + tol
            cd_key = (sym, z["id"])

            # Track approach side before entering zone: +1 from above (support), -1 from below (resistance)
            if px > eff_hi:
                self._approach_dir[cd_key] = 1
            elif px < eff_lo:
                self._approach_dir[cd_key] = -1

            was_inside = self._inside_state.get(cd_key, False)
            if eff_lo <= px <= eff_hi:
                status = "INSIDE"
                dist_ticks = 0.0
                self._inside_state[cd_key] = True
            else:
                if px < eff_lo - 0.5 * tol or px > eff_hi + 0.5 * tol:
                    self._inside_state[cd_key] = False
                if zlo - 3.0 * tol <= px <= zhi + 3.0 * tol:
                    status = "NEAR"
                    dist_px = min(abs(px - zlo), abs(px - zhi))
                    dist_ticks = round(dist_px / mt, 1)
                else:
                    continue

            # 1. Rolling 45s trade flow inside zone
            buy_vol = 0.0
            sell_vol = 0.0
            for ts, tpx, side, sz in trades_dq:
                if ts < cutoff_tr:
                    continue
                if eff_lo <= tpx <= eff_hi:
                    if side == "buy":
                        buy_vol += sz
                    elif side == "sell":
                        sell_vol += sz
            delta = buy_vol - sell_vol

            # 2. Resting L2 liquidity & pull/stack defense inside zone
            lo_tk = price_to_tick(eff_lo, mt)
            hi_tk = price_to_tick(eff_hi, mt)
            ps_bid = sum(v for tk, v in book._ps_bid_sum.items() if lo_tk <= tk <= hi_tk)
            ps_ask = sum(v for tk, v in book._ps_ask_sum.items() if lo_tk <= tk <= hi_tk)
            book_defense = ps_bid - ps_ask
            rest_bid = sum(v for tk, v in book.bids.items() if lo_tk <= tk <= hi_tk)
            rest_ask = sum(v for tk, v in book.asks.items() if lo_tk <= tk <= hi_tk)

            # Emit rate-limited ZONE_ENTRY alert on transition from outside -> inside
            if status == "INSIDE" and not was_inside and z.get("alert", True):
                last_entry_ts = self._entry_cooldowns.get(cd_key, 0)
                if (now_ns - last_entry_ts) >= self.entry_cooldown_ns:
                    self._entry_cooldowns[cd_key] = int(now_ns)
                    px_r = round(float(px), book.decimals)
                    entry_ev = DetectorEvent(
                        id=uuid.uuid4().hex[:10],
                        ts_ns=int(now_ns),
                        symbol=sym,
                        event_type="ZONE_ENTRY",
                        price=px_r,
                        score=75,
                        bias="neutral",
                        level_context=z["label"],
                        summary=f"Entered zone {z['label']} @ {px_r} ({zlo}–{zhi})",
                        metrics={
                            "zone_id": z["id"],
                            "zone_low": zlo,
                            "zone_high": zhi,
                            "zone_kind": z.get("kind", "custom"),
                            "verdict": "ENTERED",
                            "delta": round(delta, 1),
                            "book_defense": round(book_defense, 1),
                            **(
                                {
                                    "pivot_tf": z["pivot_tf"],
                                    "pivot_side": z.get("pivot_side", ""),
                                    "pivot_tag": z.get("pivot_tag", ""),
                                    "pivot_freshness": z.get("pivot_freshness", ""),
                                }
                                if "pivot_tf" in z
                                else {}
                            ),
                        },
                    )
                    emitted.append(entry_ev)
                    self.alert_history.setdefault(sym, deque(maxlen=200)).append(entry_ev)

            # 3. Matching microstructure signals inside zone (last 30s)
            z_sigs: List[DetectorEvent] = [
                ev for ev in recent_events
                if ev.event_type not in ("ZONE_REACTION", "ZONE_ENTRY")
                and ev.ts_ns >= cutoff_ev
                and eff_lo <= ev.price <= eff_hi
            ]
            bull_def = any(
                e.event_type in ("ABSORPTION", "ICEBERG", "TRAPPED_TRADERS", "DELTA_EXTREME", "CLIMAX_REVERSAL")
                and e.bias == "bull"
                for e in z_sigs
            )
            bear_def = any(
                e.event_type in ("ABSORPTION", "ICEBERG", "TRAPPED_TRADERS", "DELTA_EXTREME", "CLIMAX_REVERSAL")
                and e.bias == "bear"
                for e in z_sigs
            )
            bull_brk = any(e.event_type in ("SWEEP", "IMBALANCE") and e.bias == "bull" for e in z_sigs)
            bear_brk = any(e.event_type in ("SWEEP", "IMBALANCE") and e.bias == "bear" for e in z_sigs)

            fade_dir = self._approach_dir.get(cd_key, 0)
            if fade_dir == 0:
                if z.get("pivot_side") == "low":
                    fade_dir = 1
                elif z.get("pivot_side") == "high":
                    fade_dir = -1
            defending_imb3 = fade_dir * imb3 if fade_dir != 0 else 0.0
            book_thin = bool(status == "INSIDE" and fade_dir != 0 and tot3 > 0 and defending_imb3 <= -0.15)

            zone_vol = buy_vol + sell_vol
            min_passive_vol = 10.0 if book.spec.is_future else 200.0
            min_bk_def = 15.0 if book.spec.is_future else 300.0

            verdict = "TESTING" if status == "INSIDE" else "APPROACHING"
            bias = "neutral"
            score = 50
            if status == "INSIDE":
                if bull_brk and px >= zhi - mt:
                    verdict, bias, score = "BREAKING UP", "bull", 84
                elif bear_brk and px <= zlo + mt:
                    verdict, bias, score = "BREAKING DOWN", "bear", 84
                elif book_thin:
                    verdict, bias, score = "BOOK THIN · DON'T FADE", "neutral", 72
                elif bull_def or (zone_vol >= min_passive_vol and book_defense >= min_bk_def and rest_bid > rest_ask * 1.35 and px >= zlo):
                    verdict, bias, score = "DEFENDED (BULL)", "bull", 88 if bull_def else 78
                elif bear_def or (zone_vol >= min_passive_vol and book_defense <= -min_bk_def and rest_ask > rest_bid * 1.35 and px <= zhi):
                    verdict, bias, score = "REJECTED (BEAR)", "bear", 88 if bear_def else 78

            rec = {
                "id": z["id"],
                "label": z["label"],
                "kind": z.get("kind", "custom"),
                "color": z.get("color", "#38bdf8"),
                "low": zlo,
                "high": zhi,
                "status": status,
                "dist_ticks": dist_ticks,
                "buy_vol": round(buy_vol, 1),
                "sell_vol": round(sell_vol, 1),
                "delta": round(delta, 1),
                "book_defense": round(book_defense, 1),
                "resting_bid": round(rest_bid, 1),
                "resting_ask": round(rest_ask, 1),
                "book_thin": book_thin,
                "defending_imb3": round(defending_imb3, 3),
                "approach_dir": fade_dir,
                "signals": [e.event_type for e in z_sigs[-4:]],
                "verdict": verdict,
                "bias": bias,
                "score": score,
            }
            reactions.append(rec)

            # Emit rate-limited ZONE_REACTION alert event when decisive reaction occurs inside zone
            if (
                status == "INSIDE"
                and z.get("alert", True)
                and verdict in ("DEFENDED (BULL)", "REJECTED (BEAR)", "BREAKING UP", "BREAKING DOWN")
            ):
                last_ts = self._cooldowns.get(cd_key, 0)
                if (now_ns - last_ts) >= self.cooldown_ns:
                    self._cooldowns[cd_key] = int(now_ns)
                    ev = DetectorEvent(
                        id=uuid.uuid4().hex[:10],
                        ts_ns=int(now_ns),
                        symbol=sym,
                        event_type="ZONE_REACTION",
                        price=round(float(px), book.decimals),
                        score=score,
                        bias=bias,
                        level_context=z["label"],
                        summary=f"Zone {z['label']}: {verdict} (Δ{delta:+.0f}, Book {book_defense:+.0f})",
                        metrics={
                            "zone_id": z["id"],
                            "zone_low": zlo,
                            "zone_high": zhi,
                            "zone_kind": z.get("kind", "custom"),
                            "verdict": verdict,
                            "delta": round(delta, 1),
                            "book_defense": round(book_defense, 1),
                            "book_thin": book_thin,
                            "defending_imb3": round(defending_imb3, 3),
                            "ofi_z": float(ofi.get("ofi_z", 0.0)),
                            "signals": rec["signals"],
                            **(
                                {
                                    "pivot_tf": z["pivot_tf"],
                                    "pivot_side": z.get("pivot_side", ""),
                                    "pivot_tag": z.get("pivot_tag", ""),
                                    "pivot_freshness": z.get("pivot_freshness", ""),
                                }
                                if "pivot_tf" in z
                                else {}
                            ),
                        },
                    )
                    emitted.append(ev)
                    self.alert_history.setdefault(sym, deque(maxlen=200)).append(ev)

        reactions.sort(key=lambda r: (0 if r["status"] == "INSIDE" else 1, -r["score"], r["dist_ticks"]))
        return reactions, emitted
