"""Real-time Watchlist Alerts Engine (Time-Matched RVOL, Custom MAs, VWAP/AVWAP & OWL signals).

Runs zero extra IBKR API calls — evaluates live L1 quotes already streaming in `serve_live_charts.py`
against lazily cached daily reference statistics from EPs `datastore.load_bars(symbol)` and
Amir's TradingView-matched `TimeMatchedRvolEngine`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import datetime as dt
import json
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Optional, Set, Tuple
import uuid
from zoneinfo import ZoneInfo

from bookmap.config import resolve_instrument
from .bar_cache import normalize_tf
from .rvol_engine import (
    BO_FRACS,
    CURVE_MINS,
    GAP_FRACS,
    TimeMatchedRvolEngine,
    interp_curve,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
ALERTS_PATH = ROOT_DIR / "data" / "live_charts_alerts.json"
ET_TZ = ZoneInfo("America/New_York")

VALID_CONDITIONS = {
    "rvol_above",
    "rvol_tod_above",
    "pullback_below_ma",
    "pullback_below_ema",  # legacy alias
    "reclaim_above_ma",
    "reclaim_above_ema",  # legacy alias
    "cross_above_vwap",
    "cross_below_vwap",
    "cross_above_avwap",
    "cross_below_avwap",
    "pocket_pivot_10",
    "pocket_pivot_5",
    "vdu",
    "hv_milestone",
    "cross_above_pdh",
    "cross_below_pdl",
    "cross_above_52wh",
    "pct_move_above",
    "pct_move_below",
    "price_above",
    "price_below",
    # Pine Script indicator alert conditions (IB/pine)
    "pine_620_macd_bull",
    "pine_620_macd_bear",
    "pine_620_ema_bull",
    "pine_620_ema_bear",
    "pine_bb_fire",
    "pine_bb_superstack_os",
    "pine_bb_superstack_ob",
    "pine_uc_ma",
    "pine_uc_gap",
    "pine_uc_any",
    "pine_ud_ratio_above",
    "pine_dist_50sma_below",
    # Morales Daily Undercut + 5m 620 combo alerts
    "morales_uc_620_macd",
    "morales_uc_620_vwap",
    "morales_uc_620_stretch",
    # Martin Luk intraminute prior-bar breakout triggers (shorts explicitly allowed ABOVE VWAP)
    "luk_intraminute_5m_hi",
    "luk_intraminute_15m_hi",
    "luk_intraminute_5m_lo",
    "luk_intraminute_15m_lo",
    # Morales 360° short & flip alerts
    "morales_dtss_short",
    "morales_ma_res_short",
    "morales_bgu_flip_short",
    "morales_century_short",
}

PINE_GROUP_BY_CONDITION = {
    "pine_620_macd_bull": "620",
    "pine_620_macd_bear": "620",
    "pine_620_ema_bull": "620",
    "pine_620_ema_bear": "620",
    "pine_bb_fire": "bb",
    "pine_bb_superstack_os": "bb",
    "pine_bb_superstack_ob": "bb",
    "pine_uc_ma": "uc",
    "pine_uc_gap": "uc",
    "pine_uc_any": "uc",
    "pine_ud_ratio_above": "info",
    "pine_dist_50sma_below": "info",
    "morales_uc_620_macd": "morales",
    "morales_uc_620_vwap": "morales",
    "morales_uc_620_stretch": "morales",
    "luk_intraminute_5m_hi": "luk_intra",
    "luk_intraminute_15m_hi": "luk_intra",
    "luk_intraminute_5m_lo": "luk_intra",
    "luk_intraminute_15m_lo": "luk_intra",
    "morales_dtss_short": "morales",
    "morales_ma_res_short": "morales",
    "morales_bgu_flip_short": "morales",
    "morales_century_short": "morales",
}

ALERT_TIMEFRAMES: Tuple[str, ...] = ("1m", "2m", "5m", "15m", "1h", "4h", "1D", "1W")
TF_CONFIGURABLE_CONDITIONS: Set[str] = {
    "pullback_below_ma",
    "pullback_below_ema",
    "reclaim_above_ma",
    "reclaim_above_ema",
    "pine_620_macd_bull",
    "pine_620_macd_bear",
    "pine_620_ema_bull",
    "pine_620_ema_bear",
    "pine_bb_fire",
    "morales_uc_620_macd",
    "morales_uc_620_vwap",
    "morales_uc_620_stretch",
    "morales_dtss_short",
    "morales_ma_res_short",
    "morales_bgu_flip_short",
    "morales_century_short",
}


def default_tf_for_condition(cond: str) -> str:
    c = str(cond or "").strip()
    if c in ("luk_intraminute_15m_hi", "luk_intraminute_15m_lo"):
        return "15m"
    if c in ("luk_intraminute_5m_hi", "luk_intraminute_5m_lo"):
        return "5m"
    if (
        c.startswith("pine_620_")
        or c.startswith("morales_uc_620_")
        or c in ("morales_dtss_short", "morales_ma_res_short", "morales_bgu_flip_short", "morales_century_short")
        or c == "pine_bb_fire"
    ):
        return "5m"
    if c in ("pine_bb_superstack_os", "pine_bb_superstack_ob"):
        return "MTF"
    if c in ("cross_above_vwap", "cross_below_vwap", "cross_above_avwap", "cross_below_avwap"):
        return "Session"
    if c in ("price_above", "price_below", "pct_move_above", "pct_move_below"):
        return "Tick"
    return "1D"


def normalize_alert_tf(raw_tf: Optional[str], cond: str) -> str:
    if cond in TF_CONFIGURABLE_CONDITIONS:
        if raw_tf and str(raw_tf).strip():
            ntf = normalize_tf(str(raw_tf))
            if ntf in ALERT_TIMEFRAMES:
                return ntf
        return default_tf_for_condition(cond)
    return default_tf_for_condition(cond)


def normalize_scope(raw_scope: str) -> str:
    """Normalize rule scope into 'active', 'list:<Watchlist Name>', or '<TICKER>'."""
    s = str(raw_scope or "active").strip()
    if not s or s.lower() in ("active", "watchlist", "all", "*"):
        return "active"
    if s.lower().startswith("list:"):
        wl_name = s[5:].strip()
        return f"list:{wl_name}" if wl_name else "active"
    return s.upper().lstrip("/")


def _parse_ma_spec(ma_type: Optional[str], ma_len: Optional[int], legacy_period: Optional[str]) -> Tuple[str, int, str]:
    mt = str(ma_type or "").strip().lower()
    ml = int(ma_len) if ma_len else 0
    if (mt not in ("ema", "sma") or ml < 2) and legacy_period:
        lp = str(legacy_period).strip().lower()
        if lp.startswith("sma"):
            mt = "sma"
            ml = int(lp[3:]) if lp[3:].isdigit() else 50
        elif lp.startswith("ema"):
            mt = "ema"
            ml = int(lp[3:]) if lp[3:].isdigit() else 21
    if mt not in ("ema", "sma"):
        mt = "ema"
    ml = max(2, min(500, ml if ml >= 2 else 21))
    return mt, ml, f"{mt}{ml}"


@dataclass
class AlertRule:
    id: str
    name: str
    enabled: bool = True
    scope: str = "active"  # "active" | "list:<Watchlist Name>" | "<TICKER>"
    condition: str = "rvol_above"
    ma_period: str = "ema21"
    ma_type: str = "ema"
    ma_len: int = 21
    threshold: float = 2.5
    cooldown_sec: int = 300
    sound: bool = True
    tf: str = "1D"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def default_rules() -> List[AlertRule]:
    return [
        AlertRule(
            id="r_rvol_25",
            name="High Relative Volume (RVOL ≥ 2.5×)",
            enabled=True,
            scope="active",
            condition="rvol_above",
            threshold=2.5,
            cooldown_sec=300,
            sound=True,
        ),
        AlertRule(
            id="r_pb_ema21",
            name="Pullback Under Daily 21 EMA",
            enabled=True,
            scope="list:US Leaders",
            condition="pullback_below_ema",
            ma_period="ema21",
            ma_type="ema",
            ma_len=21,
            threshold=0.0,
            cooldown_sec=300,
            sound=True,
        ),
        AlertRule(
            id="r_brk_pdh",
            name="Breakout Above Prior Day High (PDH)",
            enabled=True,
            scope="active",
            condition="cross_above_pdh",
            threshold=0.0,
            cooldown_sec=300,
            sound=True,
        ),
    ]


def expected_day_fraction(now_et: Optional[dt.datetime] = None) -> Tuple[float, bool]:
    """Calibrated BO_FRACS curve fraction matching Amir's TradingView OWL script (09:30–16:00 ET)."""
    cur = now_et or dt.datetime.now(ET_TZ)
    if cur.weekday() >= 5:
        return 1.0, False
    mins = cur.hour * 60.0 + cur.minute + cur.second / 60.0
    if mins <= 570.0 or mins >= 960.0:
        return 1.0, False
    return max(0.05, interp_curve(mins - 570.0, BO_FRACS)), True


def compute_rvol(live_vol: float, avg_vol: float, now_et: Optional[dt.datetime] = None) -> float:
    """Quick calibrated U-curve RVOL helper (used by legacy callers & unit tests)."""
    if live_vol <= 0 or avg_vol <= 0:
        return 0.0
    frac, is_rth = expected_day_fraction(now_et)
    if not is_rth:
        return round(float(live_vol) / float(avg_vol), 2)
    return round(float(live_vol) / max(1.0, float(avg_vol) * frac), 2)


class SymbolRefStats:
    """Lazily cached daily OWL/MA stats loaded from local EPs `datastore.load_bars`."""

    def __init__(self, ttl_sec: float = 3600.0) -> None:
        self.ttl_sec = ttl_sec
        self._cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}
        self._close_series: Dict[str, Any] = {}
        self._ma_cache: Dict[Tuple[str, str, int], Optional[float]] = {}

    def set_stats(self, symbol: str, stats: Dict[str, Any]) -> None:
        sym = symbol.upper()
        self._cache[sym] = (time.time(), dict(stats))
        for k in ("ema8", "ema21", "sma50", "sma200"):
            if k in stats:
                mt = "ema" if k.startswith("ema") else "sma"
                per = int(k[3:])
                self._ma_cache[(sym, mt, per)] = float(stats[k])

    def get(self, symbol: str) -> Dict[str, Any]:
        sym = str(symbol or "").strip().upper().lstrip("/")
        if not sym:
            return {}
        now = time.time()
        hit = self._cache.get(sym)
        if hit and (now - hit[0]) < self.ttl_sec:
            return hit[1]
        stats: Dict[str, Any] = {}
        try:
            import datastore

            df = datastore.load_bars(sym)
            if df is not None and len(df) >= 2:
                df = df.sort_index()
                col_h = "High" if "High" in df.columns else "high"
                col_l = "Low" if "Low" in df.columns else "low"
                col_c = "Close" if "Close" in df.columns else "close"
                col_v = "Volume" if "Volume" in df.columns else "volume"
                closes = df[col_c].astype(float)
                vols = df[col_v].astype(float) if col_v in df.columns else None
                self._close_series[sym] = closes.tail(520)

                stats["pdh"] = round(float(df[col_h].iloc[-1]), 4)
                stats["pdl"] = round(float(df[col_l].iloc[-1]), 4)
                stats["pdc"] = round(float(closes.iloc[-1]), 4)
                stats["bar_count"] = len(df)
                if len(closes) >= 8:
                    stats["ema8"] = round(float(closes.ewm(span=8, adjust=False).mean().iloc[-1]), 4)
                if len(closes) >= 21:
                    stats["ema21"] = round(float(closes.ewm(span=21, adjust=False).mean().iloc[-1]), 4)
                if len(closes) >= 50:
                    stats["sma50"] = round(float(closes.rolling(50).mean().iloc[-1]), 4)
                if len(closes) >= 200:
                    stats["sma200"] = round(float(closes.rolling(200).mean().iloc[-1]), 4)
                if len(df) >= 20:
                    stats["high_52w"] = round(float(df[col_h].astype(float).tail(252).max()), 4)

                if vols is not None and len(vols) >= 5:
                    tail50_v = vols.tail(50)
                    stats["vol_avg_50d"] = float(tail50_v.mean())
                    stats["avg_vol_20d"] = float(vols.tail(20).mean())
                    stats["avg_dollar_vol_50d"] = float((closes.tail(50) * tail50_v).mean())
                    stats["prev_qtr_max"] = float(vols.tail(63).max())
                    stats["prev_year_max"] = float(vols.tail(252).max())
                    stats["prev_all_max"] = float(vols.max())

                    # Max down-day volume in last 10 / 5 settled trading days
                    c_arr = closes.tail(14).tolist()
                    v_arr = vols.tail(14).tolist()
                    dn10 = 0.0
                    dn5 = 0.0
                    n = len(c_arr)
                    for i in range(1, n):
                        if c_arr[i] < c_arr[i - 1]:
                            if n - i <= 10:
                                dn10 = max(dn10, v_arr[i])
                            if n - i <= 5:
                                dn5 = max(dn5, v_arr[i])
                    stats["max_down_10"] = dn10
                    stats["max_down_5"] = dn5

                    # Historical 1D volume lookup by date for Time-Matched 5m projection
                    dv_map: Dict[dt.date, float] = {}
                    tail_idx = df.tail(60).index
                    tail_vv = vols.tail(60).tolist()
                    for idx, vv in zip(tail_idx, tail_vv):
                        try:
                            dv_map[idx.date()] = float(vv)
                        except Exception:
                            pass
                    stats["daily_vol_map"] = dv_map
        except Exception:
            stats = {}
        self._cache[sym] = (now, stats)
        # Invalidate custom MA cache for refreshed symbol
        for k in [k for k in self._ma_cache if k[0] == sym]:
            self._ma_cache.pop(k, None)
        return stats

    def get_ma(self, symbol: str, ma_type: str, period: int) -> Optional[float]:
        """Compute & cache ANY daily EMA or SMA period (2..500)."""
        sym = str(symbol or "").strip().upper().lstrip("/")
        mt = "sma" if str(ma_type).lower() == "sma" else "ema"
        per = max(2, min(500, int(period)))
        key = (sym, mt, per)
        stats = self.get(sym)
        if key in self._ma_cache:
            return self._ma_cache[key]
        # Check injected stat shortcut
        legacy_k = f"{mt}{per}"
        if legacy_k in stats:
            val = float(stats[legacy_k])
            self._ma_cache[key] = val
            return val
        closes = self._close_series.get(sym)
        val: Optional[float] = None
        if closes is not None and len(closes) >= max(2, per if mt == "sma" else min(per, 5)):
            try:
                if mt == "ema":
                    val = round(float(closes.ewm(span=per, adjust=False).mean().iloc[-1]), 4)
                else:
                    if len(closes) >= per:
                        val = round(float(closes.rolling(per).mean().iloc[-1]), 4)
            except Exception:
                val = None
        self._ma_cache[key] = val
        return val


class AlertsEngine:
    """Evaluates live watchlist quotes against persistent alert rules with cooldowns."""

    def __init__(
        self,
        path: Path = ALERTS_PATH,
        ref_stats: Optional[SymbolRefStats] = None,
        rvol_engine: Optional[TimeMatchedRvolEngine] = None,
    ) -> None:
        self.path = path
        self.ref_stats = ref_stats or SymbolRefStats()
        self.rvol_engine = rvol_engine or TimeMatchedRvolEngine()
        self.rules: List[AlertRule] = []
        self.events: List[Dict[str, Any]] = []
        self._prev_price: Dict[str, float] = {}
        self._prev_vwap: Dict[str, float] = {}
        self._prev_avwaps: Dict[Tuple[str, str], float] = {}
        self._cooldowns: Dict[Tuple[str, str], float] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            self.rules = default_rules()
            self._save()
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            loaded: List[AlertRule] = []
            if isinstance(raw, list):
                for item in raw:
                    if not isinstance(item, dict):
                        continue
                    cond = str(item.get("condition", "rvol_above"))
                    if cond not in VALID_CONDITIONS:
                        continue
                    mt, ml, mp = _parse_ma_spec(item.get("ma_type"), item.get("ma_len"), item.get("ma_period"))
                    loaded.append(
                        AlertRule(
                            id=str(item.get("id") or f"r_{uuid.uuid4().hex[:6]}"),
                            name=str(item.get("name") or cond)[:80],
                            enabled=bool(item.get("enabled", True)),
                            scope=normalize_scope(str(item.get("scope") or "active")),
                            condition=cond,
                            ma_period=mp,
                            ma_type=mt,
                            ma_len=ml,
                            threshold=float(item.get("threshold") or 0.0),
                            cooldown_sec=max(5, int(item.get("cooldown_sec") or 300)),
                            sound=bool(item.get("sound", True)),
                            tf=normalize_alert_tf(item.get("tf"), cond),
                        )
                    )
            self.rules = loaded if loaded else default_rules()
        except Exception:
            self.rules = default_rules()

    def _save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps([r.to_dict() for r in self.rules], indent=2), encoding="utf-8")
        except Exception:
            pass

    def list_rules(self) -> List[Dict[str, Any]]:
        return [r.to_dict() for r in self.rules]

    def list_events(self, limit: int = 100) -> List[Dict[str, Any]]:
        return list(self.events[-max(1, int(limit)):])

    def clear_events(self) -> None:
        self.events.clear()

    def add_rule(self, payload: Dict[str, Any]) -> AlertRule:
        cond = str(payload.get("condition", "")).strip()
        if cond not in VALID_CONDITIONS:
            raise ValueError(f"Unsupported condition '{cond}'.")
        mt, ml, mp = _parse_ma_spec(payload.get("ma_type"), payload.get("ma_len"), payload.get("ma_period"))
        scope = normalize_scope(str(payload.get("scope") or "active"))
        name = str(payload.get("name") or f"{scope}: {cond}").strip()[:80]
        rule_id = str(payload.get("id") or f"r_{uuid.uuid4().hex[:6]}")
        rule = AlertRule(
            id=rule_id,
            name=name,
            enabled=bool(payload.get("enabled", True)),
            scope=scope,
            condition=cond,
            ma_period=mp,
            ma_type=mt,
            ma_len=ml,
            threshold=float(payload.get("threshold") or 0.0),
            cooldown_sec=max(5, int(payload.get("cooldown_sec") or 300)),
            sound=bool(payload.get("sound", True)),
            tf=normalize_alert_tf(payload.get("tf"), cond),
        )
        idx = next((i for i, r in enumerate(self.rules) if r.id == rule_id), None)
        if idx is not None:
            self.rules[idx] = rule
        else:
            self.rules.append(rule)
        self._save()
        return rule

    def toggle_rule(self, rule_id: str, enabled: Optional[bool] = None) -> Optional[AlertRule]:
        for r in self.rules:
            if r.id == rule_id:
                r.enabled = (not r.enabled) if enabled is None else bool(enabled)
                self._save()
                return r
        return None

    def delete_rule(self, rule_id: str) -> bool:
        before = len(self.rules)
        self.rules = [r for r in self.rules if r.id != rule_id]
        if len(self.rules) != before:
            self._save()
            return True
        return False

    def apply_focus_default_rules(
        self,
        watchlist_name: str = "Focus",
        focus_board: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Idempotently install plain-English Focus watchlist alert rules tailored to QQQ regime."""
        wl = str(watchlist_name or "Focus").strip() or "Focus"
        scope = normalize_scope(f"list:{wl}")
        qqq_state = str(((focus_board or {}).get("qqq_regime") or {}).get("state") or "CHOP").upper()

        specs: List[Dict[str, Any]] = [
            {
                "id": "r_focus_buy_dip_5m",
                "name": f"{wl} · Buy Dip & Turn Up (5m)",
                "condition": "morales_uc_620_macd",
                "tf": "5m",
                "threshold": 0.0,
                "cooldown_sec": 300,
                "sound": True,
            },
            {
                "id": "r_focus_long_5m_hi",
                "name": f"{wl} · Long Breakout (Prior 5m High)",
                "condition": "luk_intraminute_5m_hi",
                "tf": "5m",
                "threshold": 0.0,
                "cooldown_sec": 300,
                "sound": True,
            },
            {
                "id": "r_focus_short_dtss",
                "name": f"{wl} · Short Rejection at Prior High",
                "condition": "morales_dtss_short",
                "tf": "5m",
                "threshold": 0.0,
                "cooldown_sec": 300,
                "sound": True,
            },
            {
                "id": "r_focus_short_ma_res",
                "name": f"{wl} · Short Rejection at Daily MA Resistance",
                "condition": "morales_ma_res_short",
                "tf": "5m",
                "threshold": 0.0,
                "cooldown_sec": 300,
                "sound": True,
            },
            {
                "id": "r_focus_short_bgu_brk",
                "name": f"{wl} · Short Breakdown Below Gap-Up Low",
                "condition": "morales_bgu_flip_short",
                "tf": "5m",
                "threshold": 0.0,
                "cooldown_sec": 300,
                "sound": True,
            },
            {
                "id": "r_focus_short_century",
                "name": f"{wl} · Short Reversal Below $100 Round Level",
                "condition": "morales_century_short",
                "tf": "5m",
                "threshold": 0.0,
                "cooldown_sec": 300,
                "sound": True,
            },
        ]
        # Adapt to today's QQQ regime: add fast intraminute short rule in CHOP / BEAR tapes
        if qqq_state in ("CHOP", "BEAR"):
            specs.append({
                "id": "r_focus_short_5m_lo",
                "name": f"{wl} · Fast Short (Prior 5m Low, Above VWAP OK)",
                "condition": "luk_intraminute_5m_lo",
                "tf": "5m",
                "threshold": 0.0,
                "cooldown_sec": 300,
                "sound": True,
            })

        applied_ids: List[str] = []
        for sp in specs:
            rule = AlertRule(
                id=sp["id"],
                name=sp["name"],
                enabled=True,
                scope=scope,
                condition=sp["condition"],
                ma_period="ema21",
                ma_type="ema",
                ma_len=21,
                threshold=float(sp["threshold"]),
                cooldown_sec=int(sp["cooldown_sec"]),
                sound=bool(sp["sound"]),
                tf=normalize_alert_tf(sp["tf"], sp["condition"]),
            )
            idx = next((i for i, r in enumerate(self.rules) if r.id == rule.id), None)
            if idx is not None:
                self.rules[idx] = rule
            else:
                self.rules.append(rule)
            applied_ids.append(rule.id)

        # Clean up fast-short rule only if regime flipped back to pure BULL / PULLBACK
        if qqq_state not in ("CHOP", "BEAR"):
            self.rules = [r for r in self.rules if r.id != "r_focus_short_5m_lo"]

        self._save()
        regime_note = " (includes fast 5m short for CHOP/BEAR market)" if qqq_state in ("CHOP", "BEAR") else ""
        return {
            "count": len(applied_ids),
            "ids": applied_ids,
            "qqq_state": qqq_state,
            "summary": f"Armed {len(applied_ids)} daily Focus alerts{regime_note}",
        }

    def _record_event(
        self,
        rule: AlertRule,
        symbol: str,
        price: float,
        rvol: float,
        message: str,
        severity: str = "warn",
    ) -> Dict[str, Any]:
        now_et = dt.datetime.now(ET_TZ)
        wl_name = rule.scope[5:] if rule.scope.startswith("list:") else ""
        ev = {
            "id": f"ev_{uuid.uuid4().hex[:8]}",
            "ts_ns": time.time_ns(),
            "time_str": now_et.strftime("%H:%M:%S"),
            "rule_id": rule.id,
            "rule_name": rule.name,
            "scope": rule.scope,
            "watchlist": wl_name,
            "symbol": symbol,
            "tf": rule.tf,
            "price": round(float(price), 4),
            "rvol": round(float(rvol), 2),
            "message": message,
            "severity": severity,
            "sound": bool(rule.sound),
        }
        self.events.append(ev)
        if len(self.events) > 100:
            self.events = self.events[-100:]
        return ev

    def trigger_test_alert(self, symbol: str = "NVDA", price: float = 0.0) -> Dict[str, Any]:
        sym = str(symbol or "NVDA").upper()
        dummy = AlertRule(id="r_test", name="Test Alert", condition="rvol_above", sound=True)
        return self._record_event(
            dummy,
            sym,
            price,
            3.25,
            f"Test alert fired for {sym} (RVOL 3.25×, sound/toast check)",
            severity="ok",
        )

    def evaluate_quote(
        self,
        quote: Dict[str, Any],
        now_et: Optional[dt.datetime] = None,
        active_watchlist_syms: Optional[Set[str]] = None,
        watchlist_map: Optional[Dict[str, Set[str]]] = None,
        live_vwap: Optional[float] = None,
        live_avwaps: Optional[List[Tuple[str, float]]] = None,
        pine_signals: Optional[Dict[str, Any]] = None,
        series_lookup: Optional[Callable[[str, str], Optional[List[Dict[str, Any]]]]] = None,
        pine_signals_by_tf: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> List[Dict[str, Any]]:
        sym = str(quote.get("symbol", "")).upper()
        if not sym:
            return []
        bid = float(quote.get("bid", 0.0) or 0.0)
        ask = float(quote.get("ask", 0.0) or 0.0)
        last = float(quote.get("last", 0.0) or 0.0)
        price = last if last > 0 else (0.5 * (bid + ask) if (bid > 0 and ask > 0) else 0.0)
        if price <= 0:
            return []

        spec = resolve_instrument(sym)
        stats = dict(self.ref_stats.get(sym))
        stats["live_high"] = float(quote.get("high") or price)
        stats["live_low"] = float(quote.get("low") or price)
        live_vol = float(quote.get("volume", 0.0) or 0.0)
        prev_close = float(stats.get("pdc", 0.0) or quote.get("close", 0.0) or 0.0)
        open_px = float(quote.get("open", 0.0) or 0.0)

        rv = self.rvol_engine.compute(
            symbol=sym,
            live_vol=live_vol,
            last_price=price,
            open_price=open_px,
            prev_close=prev_close,
            daily_stats=stats,
            is_future=spec.is_future,
            now_et=now_et,
        )
        rvol = float(rv["rvol"])
        rvol_tod = rv["rvol_tod"]
        quote["rvol"] = rvol
        quote["rvol_tod"] = rvol_tod
        quote["rvol_mode"] = rv["mode"]
        quote["rvol_frac"] = rv["sess_frac"]
        quote["avg_dollar_vol_str"] = rv["avg_dollar_vol_str"]
        quote["owl_signal"] = rv["owl_signal"]
        quote["owl_color"] = rv["owl_color"]
        quote["hv_tag"] = rv["hv_tag"]

        pct_chg = float(quote.get("pct_chg", 0.0) or 0.0)
        prev_px = self._prev_price.get(sym)
        baseline_px = prev_px if prev_px is not None else (prev_close if prev_close > 0 else None)
        self._prev_price[sym] = price

        prev_vwap = self._prev_vwap.get(sym)
        if live_vwap and live_vwap > 0:
            self._prev_vwap[sym] = float(live_vwap)

        avwap_prevs: Dict[str, float] = {}
        if live_avwaps:
            for lbl, aval in live_avwaps:
                if aval and aval > 0:
                    prev_a = self._prev_avwaps.get((sym, lbl))
                    if prev_a is not None:
                        avwap_prevs[lbl] = prev_a
                    self._prev_avwaps[(sym, lbl)] = float(aval)

        if not self.rules:
            return []

        def _get_pine_sig(cond_name: str, rule_tf: str) -> Dict[str, Any]:
            nonlocal pine_signals
            grp = PINE_GROUP_BY_CONDITION.get(cond_name)
            if not grp:
                return {}
            eff_tf = rule_tf if rule_tf in ALERT_TIMEFRAMES else "1D"
            if pine_signals_by_tf and eff_tf in pine_signals_by_tf and grp in pine_signals_by_tf[eff_tf]:
                return pine_signals_by_tf[eff_tf].get(grp) or {}
            if pine_signals is not None and grp in pine_signals:
                return pine_signals.get(grp) or {}
            try:
                from .pine_indicators import evaluate_pine_alert_signals

                extra = evaluate_pine_alert_signals(
                    sym,
                    quote=quote,
                    tf=eff_tf,
                    series_lookup=series_lookup,
                    needed_groups={grp},
                )
                return extra.get(grp) or {}
            except Exception:
                return {}

        now_s = time.monotonic()
        triggered: List[Dict[str, Any]] = []
        for rule in self.rules:
            if not rule.enabled:
                continue
            sc = normalize_scope(rule.scope)
            if sc == "active":
                if active_watchlist_syms is not None and sym not in active_watchlist_syms:
                    continue
            elif sc.startswith("list:"):
                wl_name = sc[5:]
                if watchlist_map is None or sym not in watchlist_map.get(wl_name, set()):
                    continue
            else:
                if sc != sym:
                    continue

            cd_key = (rule.id, sym)
            if (now_s - self._cooldowns.get(cd_key, -1e9)) < rule.cooldown_sec:
                continue

            msg: Optional[str] = None
            severity = "warn"
            cond = rule.condition

            if cond == "rvol_above":
                thr = rule.threshold if rule.threshold > 0 else 2.0
                if rvol >= thr:
                    msg = f"{sym} RVOL {rvol:.2f}× ({rv['mode']}) ≥ {thr:.2f}× @ {price:.2f}"
                    severity = "ok"
            elif cond == "rvol_tod_above":
                thr = rule.threshold if rule.threshold > 0 else 2.0
                eff_tod = float(rvol_tod) if rvol_tod is not None else rvol
                if eff_tod >= thr:
                    tag = "9:30→Now" if rvol_tod is not None else rv["mode"]
                    msg = f"{sym} {tag} RVOL {eff_tod:.2f}× ≥ {thr:.2f}× @ {price:.2f}"
                    severity = "ok"
            elif cond in ("pullback_below_ema", "pullback_below_ma"):
                if rule.tf == "1D":
                    ma_val = self.ref_stats.get_ma(sym, rule.ma_type, rule.ma_len)
                else:
                    from .pine_indicators import compute_tf_ma_value

                    ma_val = compute_tf_ma_value(sym, rule.ma_type, rule.ma_len, rule.tf, series_lookup=series_lookup, quote=quote)
                if ma_val and baseline_px is not None and baseline_px >= ma_val > price:
                    msg = f"{sym} [{rule.tf}] pulled back under {rule.ma_type.upper()}{rule.ma_len} ({ma_val:.2f}) → {price:.2f}"
                    severity = "warn"
            elif cond in ("reclaim_above_ema", "reclaim_above_ma"):
                if rule.tf == "1D":
                    ma_val = self.ref_stats.get_ma(sym, rule.ma_type, rule.ma_len)
                else:
                    from .pine_indicators import compute_tf_ma_value

                    ma_val = compute_tf_ma_value(sym, rule.ma_type, rule.ma_len, rule.tf, series_lookup=series_lookup, quote=quote)
                if ma_val and baseline_px is not None and baseline_px <= ma_val < price:
                    msg = f"{sym} [{rule.tf}] reclaimed {rule.ma_type.upper()}{rule.ma_len} ({ma_val:.2f}) → {price:.2f}"
                    severity = "ok"
            elif cond == "cross_above_vwap":
                if live_vwap and live_vwap > 0 and prev_px is not None and prev_vwap is not None:
                    if prev_px <= prev_vwap and price > live_vwap:
                        msg = f"{sym} crossed above VWAP ({live_vwap:.2f}) → {price:.2f}"
                        severity = "ok"
            elif cond == "cross_below_vwap":
                if live_vwap and live_vwap > 0 and prev_px is not None and prev_vwap is not None:
                    if prev_px >= prev_vwap and price < live_vwap:
                        msg = f"{sym} crossed below VWAP ({live_vwap:.2f}) → {price:.2f}"
                        severity = "warn"
            elif cond == "cross_above_avwap" and live_avwaps and prev_px is not None:
                for lbl, aval in live_avwaps:
                    pa = avwap_prevs.get(lbl)
                    if pa is not None and prev_px <= pa and price > aval:
                        msg = f"{sym} crossed above {lbl} ({aval:.2f}) → {price:.2f}"
                        severity = "ok"
                        break
            elif cond == "cross_below_avwap" and live_avwaps and prev_px is not None:
                for lbl, aval in live_avwaps:
                    pa = avwap_prevs.get(lbl)
                    if pa is not None and prev_px >= pa and price < aval:
                        msg = f"{sym} crossed below {lbl} ({aval:.2f}) → {price:.2f}"
                        severity = "warn"
                        break
            elif cond == "pocket_pivot_10":
                if rv["is_pp10"]:
                    msg = f"{sym} 10-Day Pocket Pivot (RVOL {rvol:.2f}×) @ {price:.2f}"
                    severity = "ok"
            elif cond == "pocket_pivot_5":
                if rv["is_pp5"] or rv["is_pp10"]:
                    msg = f"{sym} {rv['owl_signal']} (RVOL {rvol:.2f}×) @ {price:.2f}"
                    severity = "ok"
            elif cond == "vdu":
                if rv["is_vdu"] and live_vol > 0:
                    msg = f"{sym} VDU Dry-Up (RVOL {rvol:.2f}×) @ {price:.2f}"
                    severity = "warn"
            elif cond == "hv_milestone":
                if rv["hv_tag"]:
                    msg = f"{sym} ~{rv['hv_tag']} High Volume Milestone (RVOL {rvol:.2f}×) @ {price:.2f}"
                    severity = "ok"
            elif cond == "cross_above_pdh":
                pdh = stats.get("pdh")
                if pdh and baseline_px is not None and baseline_px <= pdh < price:
                    msg = f"{sym} broke above PDH ({pdh:.2f}) → {price:.2f}"
                    severity = "ok"
            elif cond == "cross_below_pdl":
                pdl = stats.get("pdl")
                if pdl and baseline_px is not None and baseline_px >= pdl > price:
                    msg = f"{sym} broke below PDL ({pdl:.2f}) → {price:.2f}"
                    severity = "err"
            elif cond == "cross_above_52wh":
                h52 = stats.get("high_52w")
                if h52 and baseline_px is not None and baseline_px <= h52 < price:
                    msg = f"{sym} broke above 52W High ({h52:.2f}) → {price:.2f}"
                    severity = "ok"
            elif cond == "pct_move_above":
                if pct_chg >= rule.threshold:
                    msg = f"{sym} +{pct_chg:.2f}% ≥ +{rule.threshold:.2f}% @ {price:.2f}"
                    severity = "ok"
            elif cond == "pct_move_below":
                thr = -abs(rule.threshold)
                if pct_chg <= thr:
                    msg = f"{sym} {pct_chg:.2f}% ≤ {thr:.2f}% @ {price:.2f}"
                    severity = "err"
            elif cond == "price_above":
                if rule.threshold > 0 and baseline_px is not None and baseline_px <= rule.threshold < price:
                    msg = f"{sym} crossed above {rule.threshold:.2f} → {price:.2f}"
                    severity = "ok"
            elif cond == "price_below":
                if rule.threshold > 0 and baseline_px is not None and baseline_px >= rule.threshold > price:
                    msg = f"{sym} crossed below {rule.threshold:.2f} → {price:.2f}"
                    severity = "err"
            elif cond == "pine_620_macd_bull":
                p620 = _get_pine_sig(cond, rule.tf)
                if p620.get("macd_bull"):
                    msg = f"{sym} [{rule.tf}] 620 MACD Bull Flip @ {price:.2f}"
                    severity = "ok"
            elif cond == "pine_620_macd_bear":
                p620 = _get_pine_sig(cond, rule.tf)
                if p620.get("macd_bear"):
                    msg = f"{sym} [{rule.tf}] 620 MACD Bear Flip @ {price:.2f}"
                    severity = "warn"
            elif cond == "pine_620_ema_bull":
                p620 = _get_pine_sig(cond, rule.tf)
                if p620.get("ema_bull"):
                    msg = f"{sym} [{rule.tf}] 620 EMA 6/20 Bull Cross @ {price:.2f}"
                    severity = "ok"
            elif cond == "pine_620_ema_bear":
                p620 = _get_pine_sig(cond, rule.tf)
                if p620.get("ema_bear"):
                    msg = f"{sym} [{rule.tf}] 620 EMA 6/20 Bear Cross @ {price:.2f}"
                    severity = "warn"
            elif cond == "pine_bb_fire":
                pbb = _get_pine_sig(cond, rule.tf)
                if pbb.get("bb_fire"):
                    msg = f"{sym} [{rule.tf}] Back Burner (BB) OS trigger @ {price:.2f}"
                    severity = "ok"
            elif cond == "pine_bb_superstack_os":
                pbb = _get_pine_sig(cond, rule.tf)
                if pbb.get("superstack_os"):
                    msg = f"{sym} BB-MTF Superstack {pbb.get('ss_label', 'OS')} (depth {pbb.get('os_depth', 3)}) @ {price:.2f}"
                    severity = "ok"
            elif cond == "pine_bb_superstack_ob":
                pbb = _get_pine_sig(cond, rule.tf)
                if pbb.get("superstack_ob"):
                    msg = f"{sym} BB-MTF Superstack {pbb.get('ss_label', 'OB')} (depth {pbb.get('ob_depth', 3)}) @ {price:.2f}"
                    severity = "warn"
            elif cond == "pine_uc_ma":
                puc = _get_pine_sig(cond, rule.tf)
                if puc.get("uc_ma_fire"):
                    mas = ", ".join(m.upper() for m in (puc.get("ma_triggered") or [])) or "MA"
                    msg = f"{sym} [1D] UC MA Undercut ({mas}) @ {price:.2f}"
                    severity = "ok"
            elif cond == "pine_uc_gap":
                puc = _get_pine_sig(cond, rule.tf)
                if puc.get("uc_gap_fire"):
                    msg = f"{sym} [1D] UC Drendel Gap Undercut @ {price:.2f}"
                    severity = "ok"
            elif cond == "pine_uc_any":
                puc = _get_pine_sig(cond, rule.tf)
                if puc.get("uc_any_fire"):
                    src_tag = "MA+Gap" if (puc.get("uc_ma_fire") and puc.get("uc_gap_fire")) else ("MA" if puc.get("uc_ma_fire") else "Gap")
                    msg = f"{sym} [1D] UC {src_tag} Undercut @ {price:.2f}"
                    severity = "ok"
            elif cond == "pine_ud_ratio_above":
                pinfo = _get_pine_sig(cond, rule.tf)
                ud = pinfo.get("ud_ratio_50d")
                thr = rule.threshold if rule.threshold > 0 else 1.2
                if ud is not None and float(ud) >= thr:
                    msg = f"{sym} [1D] 50d U/D Vol Ratio {float(ud):.2f} ≥ {thr:.2f} @ {price:.2f}"
                    severity = "ok"
            elif cond == "pine_dist_50sma_below":
                pinfo = _get_pine_sig(cond, rule.tf)
                dist = pinfo.get("dist_50sma_atr")
                thr = abs(rule.threshold) if rule.threshold > 0 else 1.0
                if dist is not None and abs(float(dist)) <= thr:
                    msg = f"{sym} [1D] within {abs(float(dist)):.2f} ATR of 50 SMA (≤ {thr:.2f}) @ {price:.2f}"
                    severity = "ok"
            elif cond in ("morales_uc_620_macd", "morales_uc_620_vwap", "morales_uc_620_stretch"):
                pm = _get_pine_sig(cond, rule.tf)
                if pm.get("enabled") and pm.get("undercut_any"):
                    m620 = pm.get("m620") or {}
                    hits = "/".join(pm.get("undercut_hits") or ["support"])
                    clean_or_slice = "⚠ slicing multiple levels — caution" if pm.get("multi_slice_warn") else "clean single-level dip"
                    rs_v = pm.get("rs_rating")
                    rs_plain = f", RS {rs_v}" if rs_v is not None else ""
                    pm_plain = " · Afternoon window" if pm.get("afternoon_window") else ""
                    if cond == "morales_uc_620_macd" and m620.get("macd_bull"):
                        msg = f"{sym} BUY SIGNAL: Dipped under Daily {hits} & turned up on {rule.tf} @ {price:.2f} ({clean_or_slice}{rs_plain}){pm_plain}"
                        severity = "warn" if pm.get("multi_slice_warn") else "ok"
                    elif cond == "morales_uc_620_vwap" and (m620.get("vwap_bull") or m620.get("above_vwap")):
                        msg = f"{sym} BUY SIGNAL: Dipped under Daily {hits} & reclaimed VWAP @ {price:.2f} ({clean_or_slice}{rs_plain}){pm_plain}"
                        severity = "warn" if pm.get("multi_slice_warn") else "ok"
                    elif cond == "morales_uc_620_stretch" and m620.get("macd_stretch_bull"):
                        msg = f"{sym} BUY SIGNAL: Stretched dip under Daily {hits} hooking up @ {price:.2f} ({clean_or_slice}{rs_plain}){pm_plain}"
                        severity = "warn" if pm.get("multi_slice_warn") else "ok"
            elif cond in ("luk_intraminute_5m_hi", "luk_intraminute_15m_hi"):
                target_tf = "15m" if cond.endswith("15m_hi") else "5m"
                li = _get_pine_sig(cond, target_tf)
                phi = li.get("prev_bar_high")
                if phi and phi > 0 and baseline_px is not None and baseline_px <= phi < price:
                    lod_adr = li.get("dist_lod_adr")
                    adr_plain = f"{lod_adr:.2f} ADR from low" if lod_adr is not None else "near entry"
                    vw_plain = ", below VWAP re-entry" if (live_vwap and live_vwap > 0 and price < live_vwap) else ""
                    msg = f"{sym} LONG TRIGGER: Broke prior {target_tf} high {phi:.2f} → {price:.2f} ({adr_plain}{vw_plain})"
                    severity = "ok"
            elif cond in ("luk_intraminute_5m_lo", "luk_intraminute_15m_lo"):
                # Explicitly ALLOWED ABOVE session VWAP (Luk: 62% shorts / 82% re-entries entered above VWAP)
                target_tf = "15m" if cond.endswith("15m_lo") else "5m"
                li = _get_pine_sig(cond, target_tf)
                plo = li.get("prev_bar_low")
                if plo and plo > 0 and baseline_px is not None and baseline_px >= plo > price:
                    hod_adr = li.get("dist_hod_adr")
                    adr_plain = f"{hod_adr:.2f} ADR from high" if hod_adr is not None else "near high"
                    vw_plain = ", above VWAP — tight stop over high" if (live_vwap and live_vwap > 0 and price > live_vwap) else ""
                    msg = f"{sym} SHORT TRIGGER: Broke prior {target_tf} low {plo:.2f} → {price:.2f} ({adr_plain}{vw_plain})"
                    severity = "warn"
            elif cond == "morales_dtss_short":
                pm = _get_pine_sig(cond, rule.tf)
                if pm.get("enabled"):
                    m620 = pm.get("m620") or {}
                    pk = (pm.get("dtss_peak") or {}).get("price")
                    if pm.get("dtss_active") or (pm.get("dtss_watch") and m620.get("macd_bear")):
                        pk_s = f"{float(pk):.2f}" if pk else "prior high"
                        msg = f"{sym} SHORT SIGNAL: Rejected prior high {pk_s} @ {price:.2f}"
                        severity = "warn"
            elif cond == "morales_ma_res_short":
                pm = _get_pine_sig(cond, rule.tf)
                if pm.get("enabled") and pm.get("short_res_hits"):
                    m620 = pm.get("m620") or {}
                    li = _get_pine_sig("luk_intraminute_5m_lo", rule.tf)
                    plo = li.get("prev_bar_low")
                    lo_brk = bool(plo and baseline_px is not None and baseline_px >= plo > price)
                    if m620.get("macd_bear") or lo_brk:
                        res_s = "/".join(pm.get("short_res_hits") or [])
                        inv_plain = f" — or buy {pm['inverse_proxy']}" if pm.get("inverse_proxy") else ""
                        msg = f"{sym} SHORT SIGNAL: Rejected at Daily {res_s} resistance @ {price:.2f}{inv_plain}"
                        severity = "warn"
            elif cond == "morales_bgu_flip_short":
                pm = _get_pine_sig(cond, rule.tf)
                if pm.get("enabled") and pm.get("bgu_flip_short"):
                    bl = pm.get("bgu_low")
                    inv_plain = f" — or buy {pm['inverse_proxy']}" if pm.get("inverse_proxy") else ""
                    msg = f"{sym} SHORT BREAKDOWN: Broke gap-up low {bl:.2f} @ {price:.2f}{inv_plain}"
                    severity = "err"
            elif cond == "morales_century_short":
                pm = _get_pine_sig(cond, rule.tf)
                if pm.get("enabled") and pm.get("century_short"):
                    cm = pm.get("century_mark")
                    msg = f"{sym} SHORT SIGNAL: Reversed below ${int(cm)} round number @ {price:.2f}"
                    severity = "warn"

            if msg:
                self._cooldowns[cd_key] = now_s
                triggered.append(self._record_event(rule, sym, price, rvol, msg, severity=severity))

        return triggered
