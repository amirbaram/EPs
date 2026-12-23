"""Persistent store for per-ticker EMAs/SMAs, indicator toggles, Pine overlays & Anchored VWAPs."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import uuid
from zoneinfo import ZoneInfo

ROOT_DIR = Path(__file__).resolve().parent.parent
INDICATORS_PATH = ROOT_DIR / "data" / "live_charts_indicators.json"
ET_TZ = ZoneInfo("America/New_York")

DEFAULT_MA_CONFIGS: List[Dict[str, Any]] = [
    {"id": "ema_10", "type": "ema", "period": 10, "color": "#38bdf8", "enabled": True},
    {"id": "ema_20", "type": "ema", "period": 20, "color": "#facc15", "enabled": True},
    {"id": "sma_50", "type": "sma", "period": 50, "color": "#c084fc", "enabled": True},
    {"id": "sma_200", "type": "sma", "period": 200, "color": "#f97316", "enabled": True},
]

DEFAULT_PINE_INDICATORS: Dict[str, bool] = {
    "morales_620": False,
    "bb_ss": False,
    "uc_ma_gap": False,
    "ticker_info": False,
}

AVWAP_COLORS: Tuple[str, ...] = ("#e879f9", "#2dd4bf", "#fbbf24", "#fb7185", "#60a5fa", "#a3e635")


def _norm_symbol(symbol: Optional[str]) -> str:
    return str(symbol or "").strip().upper().lstrip("/")


def _clean_ma_list(raw: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    seen = set()
    for item in raw:
        if not isinstance(item, dict):
            continue
        mtype = str(item.get("type", "ema")).strip().lower()
        if mtype not in ("ema", "sma"):
            mtype = "ema"
        try:
            period = max(2, min(500, int(item.get("period", 21))))
        except Exception:
            continue
        mid = str(item.get("id") or f"{mtype}_{period}")
        if mid in seen:
            mid = f"{mtype}_{period}_{uuid.uuid4().hex[:4]}"
        seen.add(mid)
        color = str(item.get("color") or "#38bdf8").strip()
        if not color.startswith("#") or len(color) not in (4, 7):
            color = "#38bdf8"
        out.append({
            "id": mid,
            "type": mtype,
            "period": period,
            "color": color,
            "enabled": bool(item.get("enabled", True)),
        })
    return out


def _clean_pine_flags(raw: Any, base: Optional[Dict[str, bool]] = None) -> Dict[str, bool]:
    out = dict(DEFAULT_PINE_INDICATORS if base is None else base)
    for k in DEFAULT_PINE_INDICATORS:
        if isinstance(raw, dict) and k in raw:
            out[k] = bool(raw[k])
        else:
            out[k] = bool(out.get(k, False))
    return out


def _default_config_dict() -> Dict[str, Any]:
    return {
        "ma_configs": [dict(x) for x in DEFAULT_MA_CONFIGS],
        "show_vwap": True,
        "show_levels": True,
        "show_owl_volume": True,
        "show_bid_ask": True,
        "hide_past_labels": True,
        "pine_indicators": dict(DEFAULT_PINE_INDICATORS),
    }


def _clean_config_dict(raw: Any, fallback: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    base = _default_config_dict() if fallback is None else _copy_config(fallback)
    if not isinstance(raw, dict):
        return base
    if isinstance(raw.get("ma_configs"), list):
        base["ma_configs"] = _clean_ma_list(raw["ma_configs"])
    if "show_vwap" in raw and raw["show_vwap"] is not None:
        base["show_vwap"] = bool(raw["show_vwap"])
    if "show_levels" in raw and raw["show_levels"] is not None:
        base["show_levels"] = bool(raw["show_levels"])
    if "show_owl_volume" in raw and raw["show_owl_volume"] is not None:
        base["show_owl_volume"] = bool(raw["show_owl_volume"])
    if "show_bid_ask" in raw and raw["show_bid_ask"] is not None:
        base["show_bid_ask"] = bool(raw["show_bid_ask"])
    if "hide_past_labels" in raw and raw["hide_past_labels"] is not None:
        base["hide_past_labels"] = bool(raw["hide_past_labels"])
    if isinstance(raw.get("pine_indicators"), dict):
        base["pine_indicators"] = _clean_pine_flags(raw["pine_indicators"], base["pine_indicators"])
    return base


def _copy_config(cfg: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "ma_configs": [dict(x) for x in cfg.get("ma_configs", [])],
        "show_vwap": bool(cfg.get("show_vwap", True)),
        "show_levels": bool(cfg.get("show_levels", True)),
        "show_owl_volume": bool(cfg.get("show_owl_volume", True)),
        "show_bid_ask": bool(cfg.get("show_bid_ask", True)),
        "hide_past_labels": bool(cfg.get("hide_past_labels", True)),
        "pine_indicators": _clean_pine_flags(cfg.get("pine_indicators")),
    }


class IndicatorStore:
    """Manages per-ticker moving averages, toggles, Pine overlays, and per-symbol Anchored VWAPs."""

    def __init__(self, path: Path = INDICATORS_PATH) -> None:
        self.path = path
        self.default_config: Dict[str, Any] = _default_config_dict()
        self.symbol_configs: Dict[str, Dict[str, Any]] = {}
        self.anchored_vwaps: Dict[str, List[Dict[str, Any]]] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                return
            if isinstance(raw.get("default_config"), dict):
                self.default_config = _clean_config_dict(raw["default_config"])
            else:
                # Backward-compatible migration from legacy flat schema
                self.default_config = _clean_config_dict(raw)

            sym_cfgs = raw.get("symbol_configs")
            if isinstance(sym_cfgs, dict):
                loaded: Dict[str, Dict[str, Any]] = {}
                for k, v in sym_cfgs.items():
                    sym = _norm_symbol(k)
                    if sym and isinstance(v, dict):
                        loaded[sym] = _clean_config_dict(v, fallback=self.default_config)
                self.symbol_configs = loaded

            av = raw.get("anchored_vwaps")
            if isinstance(av, dict):
                self.anchored_vwaps = {
                    _norm_symbol(k): [dict(it) for it in v if isinstance(it, dict) and it.get("anchor_ts")]
                    for k, v in av.items()
                    if _norm_symbol(k) and isinstance(v, list)
                }
        except Exception:
            pass

    def _save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "default_config": _copy_config(self.default_config),
                "symbol_configs": {k: _copy_config(v) for k, v in self.symbol_configs.items()},
                "anchored_vwaps": self.anchored_vwaps,
            }
            self.path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except Exception:
            pass

    def get_config(self, symbol: Optional[str] = None) -> Dict[str, Any]:
        sym = _norm_symbol(symbol)
        if sym and sym in self.symbol_configs:
            out = _copy_config(self.symbol_configs[sym])
            out["is_custom"] = True
            out["symbol"] = sym
            return out
        out = _copy_config(self.default_config)
        out["is_custom"] = False
        out["symbol"] = sym
        return out

    def update_config(
        self,
        symbol: Optional[str] = None,
        ma_configs: Optional[List[Dict[str, Any]]] = None,
        show_vwap: Optional[bool] = None,
        show_levels: Optional[bool] = None,
        show_owl_volume: Optional[bool] = None,
        show_bid_ask: Optional[bool] = None,
        hide_past_labels: Optional[bool] = None,
        pine_indicators: Optional[Dict[str, bool]] = None,
        apply_as_default: bool = False,
    ) -> Dict[str, Any]:
        sym = _norm_symbol(symbol)
        has_updates = any(
            x is not None
            for x in (ma_configs, show_vwap, show_levels, show_owl_volume, show_bid_ask, hide_past_labels, pine_indicators)
        )

        def _apply_fields(cfg: Dict[str, Any]) -> Dict[str, Any]:
            if ma_configs is not None:
                cfg["ma_configs"] = _clean_ma_list(ma_configs)
            if show_vwap is not None:
                cfg["show_vwap"] = bool(show_vwap)
            if show_levels is not None:
                cfg["show_levels"] = bool(show_levels)
            if show_owl_volume is not None:
                cfg["show_owl_volume"] = bool(show_owl_volume)
            if show_bid_ask is not None:
                cfg["show_bid_ask"] = bool(show_bid_ask)
            if hide_past_labels is not None:
                cfg["hide_past_labels"] = bool(hide_past_labels)
            if pine_indicators is not None:
                cfg["pine_indicators"] = _clean_pine_flags(pine_indicators, cfg["pine_indicators"])
            return cfg

        if apply_as_default or not sym:
            base = _copy_config(self.symbol_configs[sym]) if (sym and sym in self.symbol_configs and not has_updates) else _copy_config(self.default_config)
            self.default_config = _apply_fields(base)
            if sym and sym in self.symbol_configs and not has_updates:
                # Symbol now matches default
                self.symbol_configs.pop(sym, None)
            self._save()
            return self.get_config(sym)

        current = _copy_config(self.symbol_configs[sym] if sym in self.symbol_configs else self.default_config)
        self.symbol_configs[sym] = _apply_fields(current)
        self._save()
        return self.get_config(sym)

    def reset_symbol_config(self, symbol: str) -> Dict[str, Any]:
        sym = _norm_symbol(symbol)
        if sym and sym in self.symbol_configs:
            self.symbol_configs.pop(sym, None)
            self._save()
        return self.get_config(sym)

    def get_avwaps(self, symbol: str) -> List[Dict[str, Any]]:
        sym = _norm_symbol(symbol)
        return [dict(x) for x in self.anchored_vwaps.get(sym, [])]

    def add_avwap(
        self,
        symbol: str,
        anchor_ts: int,
        label: str = "",
        color: Optional[str] = None,
    ) -> Dict[str, Any]:
        sym = _norm_symbol(symbol)
        if not sym:
            raise ValueError("Symbol is required for Anchored VWAP.")
        ts = int(anchor_ts)
        if ts <= 0:
            raise ValueError("Valid anchor timestamp is required.")
        existing = self.anchored_vwaps.setdefault(sym, [])
        d_et = dt.datetime.fromtimestamp(ts, tz=ET_TZ)
        eff_label = (label or f"AVWAP {d_et.strftime('%m/%d %H:%M')}").strip()[:28]
        eff_color = color if (color and color.startswith("#")) else AVWAP_COLORS[len(existing) % len(AVWAP_COLORS)]
        item = {
            "id": f"av_{uuid.uuid4().hex[:6]}",
            "anchor_ts": ts,
            "label": eff_label,
            "color": eff_color,
        }
        existing.append(item)
        if len(existing) > 12:
            self.anchored_vwaps[sym] = existing[-12:]
        self._save()
        return item

    def remove_avwap(self, symbol: str, avwap_id: str) -> bool:
        sym = _norm_symbol(symbol)
        if sym not in self.anchored_vwaps:
            return False
        before = len(self.anchored_vwaps[sym])
        self.anchored_vwaps[sym] = [x for x in self.anchored_vwaps[sym] if x.get("id") != avwap_id]
        if not self.anchored_vwaps[sym]:
            self.anchored_vwaps.pop(sym, None)
        changed = len(self.anchored_vwaps.get(sym, [])) != before
        if changed:
            self._save()
        return changed

    def clear_avwaps(self, symbol: str) -> None:
        sym = _norm_symbol(symbol)
        if self.anchored_vwaps.pop(sym, None) is not None:
            self._save()
