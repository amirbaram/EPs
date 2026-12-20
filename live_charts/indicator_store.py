"""Persistent store for customizable EMAs/SMAs, indicator toggles & per-symbol Anchored VWAPs."""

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
    {"id": "ema_8", "type": "ema", "period": 8, "color": "#38bdf8", "enabled": True},
    {"id": "ema_21", "type": "ema", "period": 21, "color": "#facc15", "enabled": True},
    {"id": "sma_50", "type": "sma", "period": 50, "color": "#c084fc", "enabled": True},
    {"id": "sma_200", "type": "sma", "period": 200, "color": "#f97316", "enabled": True},
]

AVWAP_COLORS: Tuple[str, ...] = ("#e879f9", "#2dd4bf", "#fbbf24", "#fb7185", "#60a5fa", "#a3e635")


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


class IndicatorStore:
    """Manages user-configured moving averages, toggles, and per-symbol Anchored VWAPs."""

    def __init__(self, path: Path = INDICATORS_PATH) -> None:
        self.path = path
        self.ma_configs: List[Dict[str, Any]] = [dict(x) for x in DEFAULT_MA_CONFIGS]
        self.show_vwap: bool = True
        self.show_levels: bool = True
        self.show_owl_volume: bool = True
        self.show_bid_ask: bool = True
        self.anchored_vwaps: Dict[str, List[Dict[str, Any]]] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                if isinstance(raw.get("ma_configs"), list):
                    cleaned = _clean_ma_list(raw["ma_configs"])
                    if cleaned:
                        self.ma_configs = cleaned
                if "show_vwap" in raw:
                    self.show_vwap = bool(raw["show_vwap"])
                if "show_levels" in raw:
                    self.show_levels = bool(raw["show_levels"])
                if "show_owl_volume" in raw:
                    self.show_owl_volume = bool(raw["show_owl_volume"])
                if "show_bid_ask" in raw:
                    self.show_bid_ask = bool(raw["show_bid_ask"])
                av = raw.get("anchored_vwaps")
                if isinstance(av, dict):
                    self.anchored_vwaps = {
                        str(k).upper(): [dict(it) for it in v if isinstance(it, dict) and it.get("anchor_ts")]
                        for k, v in av.items()
                        if isinstance(v, list)
                    }
        except Exception:
            pass

    def _save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "ma_configs": self.ma_configs,
                "show_vwap": self.show_vwap,
                "show_levels": self.show_levels,
                "show_owl_volume": self.show_owl_volume,
                "show_bid_ask": self.show_bid_ask,
                "anchored_vwaps": self.anchored_vwaps,
            }
            self.path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except Exception:
            pass

    def get_config(self) -> Dict[str, Any]:
        return {
            "ma_configs": [dict(x) for x in self.ma_configs],
            "show_vwap": self.show_vwap,
            "show_levels": self.show_levels,
            "show_owl_volume": self.show_owl_volume,
            "show_bid_ask": self.show_bid_ask,
        }

    def update_config(
        self,
        ma_configs: Optional[List[Dict[str, Any]]] = None,
        show_vwap: Optional[bool] = None,
        show_levels: Optional[bool] = None,
        show_owl_volume: Optional[bool] = None,
        show_bid_ask: Optional[bool] = None,
    ) -> Dict[str, Any]:
        if ma_configs is not None:
            self.ma_configs = _clean_ma_list(ma_configs)
        if show_vwap is not None:
            self.show_vwap = bool(show_vwap)
        if show_levels is not None:
            self.show_levels = bool(show_levels)
        if show_owl_volume is not None:
            self.show_owl_volume = bool(show_owl_volume)
        if show_bid_ask is not None:
            self.show_bid_ask = bool(show_bid_ask)
        self._save()
        return self.get_config()

    def get_avwaps(self, symbol: str) -> List[Dict[str, Any]]:
        sym = str(symbol or "").strip().upper().lstrip("/")
        return [dict(x) for x in self.anchored_vwaps.get(sym, [])]

    def add_avwap(
        self,
        symbol: str,
        anchor_ts: int,
        label: str = "",
        color: Optional[str] = None,
    ) -> Dict[str, Any]:
        sym = str(symbol or "").strip().upper().lstrip("/")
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
        sym = str(symbol or "").strip().upper().lstrip("/")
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
        sym = str(symbol or "").strip().upper().lstrip("/")
        if self.anchored_vwaps.pop(sym, None) is not None:
            self._save()
