"""Persistent named watchlist manager with built-in presets and read-only EPs imports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from bookmap.eps_levels import load_watchlists as load_eps_watchlists

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
WATCHLISTS_PATH = DATA_DIR / "live_charts_watchlists.json"
STREAM_CONFIG_PATH = DATA_DIR / "live_charts_stream_config.json"
MAX_WATCHLIST_SIZE = 100
DEFAULT_STREAMED_WATCHLISTS = ["Weekend / Overnight", "Futures Core", "US Leaders"]
DEFAULT_MAX_L1_LINES = 60

BUILTIN_PRESETS: Dict[str, List[str]] = {
    "Weekend / Overnight": ["MBT", "MET", "SPY", "NVDA", "AAPL", "TSLA", "QQQ", "AMD", "META", "MSFT"],
    "Futures Core": ["MNQ", "NQ", "NNQ", "MES", "ES", "NES", "MGC", "GC", "1OZ", "SI", "SIL", "SIC", "CL", "MBT", "MET"],
    "US Leaders": [
        "NVDA", "AAPL", "MSFT", "META", "AMZN", "GOOGL", "TSLA",
        "AVGO", "AMD", "PLTR", "SPY", "QQQ", "SMH", "IWM",
    ],
}

LUK_FILES = {
    "Luk Leading": DATA_DIR / "watchlists" / "luk_leading.txt",
    "Luk Potent": DATA_DIR / "watchlists" / "luk_potent.txt",
    "Luk Weekly Leaders": DATA_DIR / "watchlists" / "luk_weekly_leaders.txt",
}


from .ib_watchlist_client import normalize_ibkr_symbol


def _clean_symbol(sym: str) -> str:
    norm = normalize_ibkr_symbol(sym)
    return norm or ""


def _dedupe(symbols: List[str], limit: int = MAX_WATCHLIST_SIZE) -> List[str]:
    out: List[str] = []
    seen = set()
    for raw in symbols:
        s = _clean_symbol(raw)
        if not s or s in seen:
            continue
        seen.add(s)
        out.append(s)
        if len(out) >= limit:
            break
    return out


def _read_txt_watchlist(path: Path) -> List[str]:
    if not path.exists():
        return []
    syms: List[str] = []
    try:
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("###"):
                continue
            for token in line.split(","):
                t = _clean_symbol(token)
                if t and len(t) <= 10 and t.isalnum():
                    syms.append(t)
    except Exception:
        return []
    return _dedupe(syms)


class WatchlistStore:
    """Manages persistent custom watchlists, read-only EPs presets, and multi-watchlist stream pool."""

    def __init__(self, path: Path = WATCHLISTS_PATH, stream_config_path: Optional[Path] = None) -> None:
        self.path = path
        self.stream_config_path = stream_config_path or (path.parent / STREAM_CONFIG_PATH.name)
        self.custom: Dict[str, List[str]] = {}
        self.streamed_watchlists: List[str] = list(DEFAULT_STREAMED_WATCHLISTS)
        self.max_l1_lines: int = DEFAULT_MAX_L1_LINES
        self._last_mtime_ns: int = 0
        self._load()
        self._load_stream_config()

    def _load_stream_config(self) -> None:
        if not self.stream_config_path.exists():
            return
        try:
            raw = json.loads(self.stream_config_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                wls = raw.get("streamed_watchlists")
                if isinstance(wls, list):
                    self.streamed_watchlists = [str(n) for n in wls if str(n).strip()]
                ml = raw.get("max_l1_lines")
                if ml is not None:
                    self.max_l1_lines = max(1, min(MAX_WATCHLIST_SIZE, int(ml)))
        except Exception:
            pass

    def _save_stream_config(self) -> None:
        try:
            self.stream_config_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "streamed_watchlists": list(self.streamed_watchlists),
                "max_l1_lines": int(self.max_l1_lines),
            }
            self.stream_config_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except Exception:
            pass

    def get_stream_config(self) -> Dict[str, Any]:
        return {
            "streamed_watchlists": list(self.streamed_watchlists),
            "max_l1_lines": int(self.max_l1_lines),
        }

    def set_stream_config(
        self,
        streamed_watchlists: Optional[List[str]] = None,
        max_l1_lines: Optional[int] = None,
    ) -> Dict[str, Any]:
        all_wl = self.list_watchlists()
        if streamed_watchlists is not None:
            cleaned: List[str] = []
            seen = set()
            for n in streamed_watchlists:
                s = str(n).strip()
                if s and s in all_wl and s not in seen:
                    seen.add(s)
                    cleaned.append(s)
            self.streamed_watchlists = cleaned
        if max_l1_lines is not None:
            self.max_l1_lines = max(1, min(MAX_WATCHLIST_SIZE, int(max_l1_lines)))
        self._save_stream_config()
        return self.get_stream_config()

    def ensure_watchlist_streamed(self, name: str) -> bool:
        all_wl = self.list_watchlists()
        if name not in all_wl:
            return False
        if name not in self.streamed_watchlists:
            self.streamed_watchlists.append(name)
            self._save_stream_config()
            return True
        return False

    def watchlist_symbol_sets(self) -> Dict[str, Set[str]]:
        return {name: set(meta["symbols"]) for name, meta in self.list_watchlists().items()}

    def compute_stream_plan(self, active_watchlist: str, active_symbol: str) -> Dict[str, Any]:
        """Compute deduplicated priority-ordered ticker pool across all streamed watchlists."""
        all_wl = self.list_watchlists()
        valid_pool = [n for n in self.streamed_watchlists if n in all_wl]
        cap = max(1, min(MAX_WATCHLIST_SIZE, int(self.max_l1_lines or DEFAULT_MAX_L1_LINES)))

        ordered: List[str] = []
        seen: Set[str] = set()
        act_sym = _clean_symbol(active_symbol)
        if act_sym:
            ordered.append(act_sym)
            seen.add(act_sym)

        # Priority 1: all pinned streamed watchlists (order preserved)
        for name in valid_pool:
            for s in all_wl[name]["symbols"]:
                if s not in seen:
                    seen.add(s)
                    ordered.append(s)

        # Priority 2: remaining headroom for currently viewed watchlist if not pinned
        if active_watchlist in all_wl and active_watchlist not in valid_pool:
            for s in all_wl[active_watchlist]["symbols"]:
                if len(ordered) >= cap:
                    break
                if s not in seen:
                    seen.add(s)
                    ordered.append(s)

        active_symbols = ordered[:cap]
        overflow_symbols = ordered[cap:]
        active_set = set(active_symbols)

        summary: List[Dict[str, Any]] = []
        for name, meta in all_wl.items():
            syms = meta["symbols"]
            in_cnt = sum(1 for s in syms if s in active_set)
            ov_cnt = len(syms) - in_cnt if name in valid_pool else 0
            summary.append({
                "name": name,
                "count": len(syms),
                "source": meta["source"],
                "streamed": name in valid_pool,
                "subscribed_count": in_cnt,
                "overflow_count": ov_cnt,
            })

        return {
            "streamed_watchlists": valid_pool,
            "max_l1_lines": cap,
            "active_symbols": active_symbols,
            "overflow_symbols": overflow_symbols,
            "total_unique": len(ordered),
            "streamed_count": len(active_symbols),
            "watchlist_summary": summary,
        }

    def _reload_if_changed(self) -> None:
        try:
            if self.path.exists():
                mtime = self.path.stat().st_mtime_ns
                if mtime != self._last_mtime_ns:
                    self._load()
            elif self._last_mtime_ns != 0:
                self.custom = {}
                self._last_mtime_ns = 0
        except Exception:
            pass

    def _load(self) -> None:
        if not self.path.exists():
            self.custom = {}
            self._last_mtime_ns = 0
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                self.custom = {str(k): _dedupe(list(v)) for k, v in raw.items() if isinstance(v, list)}
            self._last_mtime_ns = self.path.stat().st_mtime_ns
        except Exception:
            self.custom = {}

    def _save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.custom, indent=2), encoding="utf-8")
            self._last_mtime_ns = self.path.stat().st_mtime_ns
        except Exception:
            pass

    def _eps_imports(self) -> Dict[str, List[str]]:
        out: Dict[str, List[str]] = {}
        try:
            wl = load_eps_watchlists()
            ep_items = wl.get("eps_watchlist") or []
            if ep_items:
                syms = [str(it.get("symbol", "")) for it in ep_items if isinstance(it, dict)]
                cleaned = _dedupe(syms)
                if cleaned:
                    out["EP Tier 1"] = cleaned
        except Exception:
            pass
        for name, p in LUK_FILES.items():
            syms = _read_txt_watchlist(p)
            if syms:
                out[name] = syms
        return out

    def list_watchlists(self) -> Dict[str, Dict]:
        self._reload_if_changed()
        result: Dict[str, Dict] = {}
        for name, syms in BUILTIN_PRESETS.items():
            if name in self.custom:
                result[name] = {
                    "symbols": list(self.custom[name]),
                    "source": "preset",
                    "editable": True,
                    "customized": True,
                }
            else:
                result[name] = {
                    "symbols": list(syms),
                    "source": "preset",
                    "editable": True,
                    "customized": False,
                }
        for name, syms in self._eps_imports().items():
            result[name] = {"symbols": syms, "source": "eps", "editable": False}
        for name, syms in self.custom.items():
            if name in BUILTIN_PRESETS:
                continue
            result[name] = {"symbols": list(syms), "source": "custom", "editable": True}
        return result

    def get_symbols(self, name: str) -> List[str]:
        all_wl = self.list_watchlists()
        entry = all_wl.get(name)
        if entry:
            return list(entry["symbols"])
        return list(BUILTIN_PRESETS["Weekend / Overnight"])

    def create_watchlist(self, name: str, symbols: List[str] | None = None) -> List[str]:
        self._reload_if_changed()
        clean_name = str(name or "").strip()[:48]
        if not clean_name:
            raise ValueError("Watchlist name is required.")
        if clean_name in BUILTIN_PRESETS:
            raise ValueError(f"Cannot overwrite built-in preset '{clean_name}'.")
        syms = _dedupe(symbols or [])
        self.custom[clean_name] = syms
        self._save()
        return syms

    def delete_watchlist(self, name: str) -> bool:
        self._reload_if_changed()
        if name in BUILTIN_PRESETS:
            if name in self.custom:
                self.custom.pop(name, None)
                self._save()
                return True
            return False
        if name in self.custom:
            self.custom.pop(name, None)
            self._save()
            if name in self.streamed_watchlists:
                self.streamed_watchlists = [n for n in self.streamed_watchlists if n != name]
                self._save_stream_config()
            return True
        return False

    def _ensure_editable_copy(self, name: str) -> List[str]:
        if name not in self.custom:
            if name in BUILTIN_PRESETS:
                self.custom[name] = list(BUILTIN_PRESETS[name])
            else:
                all_wl = self.list_watchlists()
                if name in all_wl:
                    raise ValueError(f"'{name}' is read-only. Create a custom watchlist to edit tickers.")
                self.custom[name] = []
        return self.custom[name]

    def add_symbol(self, name: str, symbol: str) -> List[str]:
        self._reload_if_changed()
        sym = _clean_symbol(symbol)
        if not sym:
            raise ValueError("Valid symbol is required.")
        syms = self._ensure_editable_copy(name)
        if sym not in syms:
            if len(syms) >= MAX_WATCHLIST_SIZE:
                raise ValueError(f"Watchlist '{name}' reached max {MAX_WATCHLIST_SIZE} tickers.")
            syms.append(sym)
            self._save()
        return list(syms)

    def remove_symbol(self, name: str, symbol: str) -> List[str]:
        self._reload_if_changed()
        sym = _clean_symbol(symbol)
        syms = self._ensure_editable_copy(name)
        self.custom[name] = [s for s in syms if s != sym]
        self._save()
        return list(self.custom[name])
