"""Dedicated read-only IBKR watchlist client (up to 100 concurrent L1 lines + multi-TF bars)."""

from __future__ import annotations

import asyncio
import datetime as dt
import logging
import math
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

from bookmap.config import IBKRConfig, InstrumentSpec, canonical_symbol_from_ib_contract, resolve_instrument
from .bar_cache import normalize_tf, save_bars_parquet

ET_TZ = ZoneInfo("America/New_York")


def is_overnight_session_et(now_et: Optional[dt.datetime] = None) -> bool:
    """True only during Blue Ocean ATS Overnight window (Sun–Thu 20:00–23:59 & Mon–Fri 00:00–03:49 ET)."""
    now = now_et.astimezone(ET_TZ) if (now_et is not None and now_et.tzinfo is not None) else (now_et or dt.datetime.now(ET_TZ))
    wd = now.weekday()  # Mon=0 .. Sun=6
    hhmm = now.hour * 100 + now.minute
    if wd in (0, 1, 2, 3, 4) and hhmm < 350:
        return True
    if wd in (6, 0, 1, 2, 3) and hhmm >= 2000:
        return True
    return False


def resolve_equity_exchange(use_overnight: bool, now_et: Optional[dt.datetime] = None) -> str:
    """Route equities to OVERNIGHT only during Blue Ocean ATS hours; SMART for Pre-Market/RTH/After-Hours."""
    return "OVERNIGHT" if (use_overnight and is_overnight_session_et(now_et)) else "SMART"

logger = logging.getLogger("live_charts.ib_data")

MAX_IBKR_L1_LINES = 100
DEFAULT_L1_LINES = 60

YAHOO_TO_IBKR_FUT: Dict[str, str] = {
    "BTC=F": "MBT",
    "MBT=F": "MBT",
    "ETH=F": "MET",
    "MET=F": "MET",
    "CL=F": "CL",
    "GC=F": "GC",
    "SI=F": "SI",
    "ES=F": "ES",
    "NQ=F": "NQ",
    "NNQ=F": "NNQ",
    "MES=F": "MES",
    "MNQ=F": "MNQ",
    "NES=F": "NES",
    "RTY=F": "RTY",
    "YM=F": "YM",
    "NG=F": "NG",
    "HG=F": "HG",
}


def normalize_ibkr_symbol(raw: str) -> Optional[str]:
    """Map Yahoo-style futures suffixes to IBKR symbols; skip unsupported indices/FX."""
    s = str(raw or "").strip().upper().lstrip("/").split(":")[-1]
    if not s:
        return None
    if s in YAHOO_TO_IBKR_FUT:
        return YAHOO_TO_IBKR_FUT[s]
    if s.startswith("^") or s.endswith("=X") or s.endswith("=F"):
        return None
    return s


TF_TO_IBKR: Dict[str, Tuple[str, str]] = {
    "1m": ("5 D", "1 min"),
    "2m": ("10 D", "2 mins"),
    "5m": ("20 D", "5 mins"),
    "15m": ("1 M", "15 mins"),
    "1h": ("6 M", "1 hour"),
    "4h": ("1 Y", "4 hours"),
    "1D": ("5 Y", "1 day"),
    "1W": ("10 Y", "1 week"),
}


def _safe_float(v: Any, default: float = 0.0) -> float:
    try:
        fv = float(v)
        return default if (math.isnan(fv) or math.isinf(fv) or fv < 0) else fv
    except Exception:
        return default


class IBWatchlistClient:
    """Streams up to 100 live L1 quotes (with OVERNIGHT weekend support) & multi-TF historical bars."""

    def __init__(
        self,
        config: IBKRConfig,
        on_quote: Optional[Callable[[Dict[str, Any]], None]] = None,
        on_diagnostic: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> None:
        self.config = config
        self.on_quote = on_quote
        self.on_diagnostic = on_diagnostic

        self.ib: Any = None
        self.connected: bool = False
        self.last_error: str = ""
        self.diagnostics: List[Dict[str, Any]] = []

        self._contract_cache: Dict[str, Any] = {}
        self._failed_cache: Dict[str, float] = {}
        self._tickers: Dict[str, Any] = {}
        self._handlers: Dict[str, Callable] = {}
        self._venues: Dict[str, str] = {}
        self._last_vol: Dict[str, float] = {}
        self._sub_lock: asyncio.Lock = asyncio.Lock()
        self.use_overnight: bool = False
        self.max_lines: int = DEFAULT_L1_LINES

    def _push_diag(self, level: str, code: int, message: str, symbol: str = "") -> None:
        rec = {
            "ts_ns": time.time_ns(),
            "level": level,
            "code": int(code),
            "symbol": symbol,
            "message": str(message),
        }
        self.diagnostics.append(rec)
        if len(self.diagnostics) > 80:
            self.diagnostics = self.diagnostics[-80:]
        if self.on_diagnostic:
            self.on_diagnostic(rec)

    async def connect(self) -> Tuple[bool, str]:
        if self.connected and self.ib and self.ib.isConnected():
            return True, "already_connected"
        try:
            from ib_async import IB
        except ImportError as exc:
            self.last_error = str(exc)
            return False, f"ib_async unavailable: {exc}"

        port = self.config.resolve_port()
        self.ib = IB()
        self.ib.errorEvent += self._on_ib_error
        self.ib.disconnectedEvent += self._on_disconnected
        try:
            await self.ib.connectAsync(
                self.config.host,
                port,
                clientId=self.config.data_client_id,
                timeout=self.config.connect_timeout_sec,
                readonly=True,
            )
            self.connected = bool(self.ib.isConnected())
            if self.connected:
                self.last_error = ""
                self._push_diag("info", 0, f"DATA connected (readonly) {self.config.host}:{port} cid={self.config.data_client_id}")
                return True, f"connected:{port}"
            return False, "connect_failed"
        except Exception as exc:
            self.connected = False
            self.last_error = str(exc)
            self._push_diag("error", -1, f"DATA connect error on port {port}: {exc}")
            return False, str(exc)

    def _on_ib_error(self, reqId: int, errorCode: int, errorString: str, contract: Any = None) -> None:
        if 2100 <= errorCode < 2200:
            return
        sym = canonical_symbol_from_ib_contract(contract) if contract else ""
        level = "warn" if errorCode in (162, 200, 354, 10090, 10167, 10197) else "error"
        self._push_diag(level, errorCode, errorString, sym)

    def _on_disconnected(self) -> None:
        self.connected = False
        self._contract_cache.clear()
        self._failed_cache.clear()
        self._tickers.clear()
        self._handlers.clear()
        self._venues.clear()
        self._last_vol.clear()
        self._push_diag("warn", 0, "DATA client disconnected")

    async def disconnect(self) -> None:
        if not self.ib:
            return
        try:
            for sym in list(self._tickers.keys()):
                self._cancel_symbol(sym)
            if self.ib.isConnected():
                self.ib.disconnect()
        except Exception:
            pass
        self._on_disconnected()

    def _cancel_symbol(self, symbol: str) -> None:
        tkr = self._tickers.pop(symbol, None)
        h = self._handlers.pop(symbol, None)
        self._venues.pop(symbol, None)
        self._last_vol.pop(symbol, None)
        if tkr is not None:
            if h is not None:
                try:
                    tkr.updateEvent -= h
                except Exception:
                    pass
            try:
                if self.ib and self.ib.isConnected():
                    self.ib.cancelMktData(tkr.contract)
            except Exception:
                pass

    async def qualify_contract(self, spec: InstrumentSpec, use_overnight: bool = False) -> Any:
        eff_exch = resolve_equity_exchange(use_overnight) if not spec.is_future else spec.exchange
        key = f"{spec.symbol}:{spec.sec_type}:{eff_exch}"
        if key in self._contract_cache:
            return self._contract_cache[key]

        from ib_async import Future, Stock

        if spec.is_future:
            kwargs: Dict[str, Any] = {
                "symbol": spec.ib_query_symbol,
                "exchange": spec.exchange,
                "currency": spec.currency,
            }
            if spec.trading_class:
                kwargs["tradingClass"] = spec.trading_class
            probe = Future(**kwargs)
            details = await self.ib.reqContractDetailsAsync(probe)
            if not details:
                raise RuntimeError(f"No IBKR contract for future {spec.symbol}")
            tol = max(1e-6, spec.multiplier * 0.01)
            mult_matches = [
                d for d in details
                if getattr(d.contract, "multiplier", None) not in (None, "")
                and abs(float(d.contract.multiplier) - spec.multiplier) <= tol
            ]
            if mult_matches:
                details = mult_matches
            today_str = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d")
            active = sorted(
                [d for d in details if getattr(d.contract, "lastTradeDateOrContractMonth", "99999999") >= today_str],
                key=lambda d: getattr(d.contract, "lastTradeDateOrContractMonth", "99999999"),
            )
            contract = (active[0] if active else details[0]).contract
        else:
            contract = Stock(spec.symbol, eff_exch, spec.currency)
            raw_q = await self.ib.qualifyContractsAsync(contract)
            qualified = [c for c in (raw_q or []) if c is not None and getattr(c, "conId", 0) > 0]
            if not qualified:
                raise RuntimeError(f"Could not qualify equity {spec.symbol}@{eff_exch}")
            contract = qualified[0]

        self._contract_cache[key] = contract
        return contract

    def _attach_mkt_data(self, sym: str, contract: Any, eff_venue: str) -> None:
        tkr = self.ib.reqMktData(contract, "", False, False)

        def _emit(t: Any, _sym: str = sym, _venue: str = eff_venue) -> None:
            bid = _safe_float(getattr(t, "bid", 0.0))
            ask = _safe_float(getattr(t, "ask", 0.0))
            last = _safe_float(getattr(t, "last", 0.0))
            close = _safe_float(getattr(t, "close", 0.0))
            vol = _safe_float(getattr(t, "volume", 0.0))
            prev_v = self._last_vol.get(_sym)
            vol_delta = max(0.0, vol - prev_v) if (prev_v is not None and vol >= prev_v) else 0.0
            if vol > 0:
                self._last_vol[_sym] = vol
            ref = last if last > 0 else (0.5 * (bid + ask) if (bid > 0 and ask > 0) else 0.0)
            pct_ref = ref if ref > 0 else close
            pct_chg = ((pct_ref - close) / close * 100.0) if (close > 0 and pct_ref > 0) else 0.0
            q = {
                "symbol": _sym,
                "bid": bid,
                "ask": ask,
                "bid_size": _safe_float(getattr(t, "bidSize", 0.0)),
                "ask_size": _safe_float(getattr(t, "askSize", 0.0)),
                "last": round(ref, 4) if ref > 0 else 0.0,
                "has_trade": bool(last > 0),
                "close": close,
                "high": _safe_float(getattr(t, "high", 0.0)),
                "low": _safe_float(getattr(t, "low", 0.0)),
                "volume": vol,
                "vol_delta": vol_delta,
                "pct_chg": round(pct_chg, 2),
                "venue": _venue,
                "ts_ns": time.time_ns(),
            }
            if self.on_quote:
                self.on_quote(q)

        tkr.updateEvent += _emit
        self._tickers[sym] = tkr
        self._handlers[sym] = _emit
        self._venues[sym] = eff_venue
        _emit(tkr)

    async def subscribe_watchlist(self, symbols: List[str], use_overnight: bool = False) -> List[str]:
        if not self.connected or not self.ib or not self.ib.isConnected():
            return []
        async with self._sub_lock:
            cap = max(1, min(MAX_IBKR_L1_LINES, int(self.max_lines or DEFAULT_L1_LINES)))
            clean: List[str] = []
            seen = set()
            for raw_s in symbols:
                ns = normalize_ibkr_symbol(raw_s)
                if not ns or ns in seen:
                    continue
                seen.add(ns)
                clean.append(ns)
                if len(clean) >= cap:
                    break
            target_set = set(clean)
            venue_tag = resolve_equity_exchange(use_overnight)

            # Cancel removed symbols OR symbols whose equity venue toggled
            for old_sym in list(self._tickers.keys()):
                spec = resolve_instrument(old_sym)
                want_venue = spec.exchange if spec.is_future else venue_tag
                if old_sym not in target_set or self._venues.get(old_sym) != want_venue:
                    self._cancel_symbol(old_sym)

            self.use_overnight = bool(use_overnight)
            now_s = time.monotonic()
            subscribed: List[str] = []
            uncached_eq: List[Tuple[str, InstrumentSpec, str, str]] = []
            uncached_fut: List[Tuple[str, InstrumentSpec, str, str]] = []

            for sym in clean:
                if sym in self._tickers:
                    subscribed.append(sym)
                    continue
                spec = resolve_instrument(sym)
                eff_exch = resolve_equity_exchange(use_overnight) if not spec.is_future else spec.exchange
                key = f"{spec.symbol}:{spec.sec_type}:{eff_exch}"
                if key in self._contract_cache:
                    self._attach_mkt_data(sym, self._contract_cache[key], eff_exch)
                    subscribed.append(sym)
                    continue
                if (now_s - self._failed_cache.get(key, -1e9)) < 300.0:
                    continue
                if spec.is_future:
                    uncached_fut.append((sym, spec, eff_exch, key))
                else:
                    uncached_eq.append((sym, spec, eff_exch, key))

            # Batch-qualify equities in chunks of 25 (single round-trip per chunk!)
            from ib_async import Stock
            for i in range(0, len(uncached_eq), 25):
                chunk = uncached_eq[i:i + 25]
                req_contracts = [Stock(spec.symbol, eff_exch, spec.currency) for _, spec, eff_exch, _ in chunk]
                try:
                    raw_q = await self.ib.qualifyContractsAsync(*req_contracts)
                except Exception as exc:
                    self._push_diag("warn", -1, f"Batch qualify warning ({len(chunk)}): {exc}")
                    raw_q = []
                by_sym: Dict[str, Any] = {}
                for c in (raw_q or []):
                    if c is not None and getattr(c, "conId", 0) > 0:
                        by_sym[str(getattr(c, "symbol", "")).upper()] = c
                for sym, spec, eff_exch, key in chunk:
                    c = by_sym.get(spec.symbol.upper())
                    if c is not None:
                        self._contract_cache[key] = c
                        self._attach_mkt_data(sym, c, eff_exch)
                        subscribed.append(sym)
                    else:
                        self._failed_cache[key] = time.monotonic()
                        self._push_diag("warn", -1, f"Could not qualify equity {spec.symbol}@{eff_exch}", sym)

            # Qualify uncached futures concurrently
            if uncached_fut:
                results = await asyncio.gather(
                    *(self.qualify_contract(spec, use_overnight=False) for _, spec, _, _ in uncached_fut),
                    return_exceptions=True,
                )
                for (sym, spec, eff_exch, key), res in zip(uncached_fut, results):
                    if isinstance(res, Exception) or res is None:
                        self._failed_cache[key] = time.monotonic()
                        self._push_diag("warn", -1, f"Subscribe failed for {sym}: {res}", sym)
                    else:
                        self._attach_mkt_data(sym, res, eff_exch)
                        subscribed.append(sym)

            return subscribed

    def subscribed_symbols(self) -> List[str]:
        return list(self._tickers.keys())

    async def fetch_bars(
        self,
        symbol: str,
        tf: str,
        use_rth: bool = False,
        use_overnight: bool = False,
    ) -> List[Dict[str, Any]]:
        if not self.connected or not self.ib or not self.ib.isConnected():
            return []
        norm_tf = normalize_tf(tf)
        duration, bar_size = TF_TO_IBKR[norm_tf]
        spec = resolve_instrument(symbol)
        # Historical bars always use SMART for equities (OVERNIGHT has sparse hist)
        contract = await self.qualify_contract(spec, use_overnight=False)
        eff_rth = bool(use_rth) if norm_tf not in ("1D", "1W") else True
        if spec.is_future:
            eff_rth = False
        try:
            bars = await self.ib.reqHistoricalDataAsync(
                contract,
                endDateTime="",
                durationStr=duration,
                barSizeSetting=bar_size,
                whatToShow="TRADES",
                useRTH=eff_rth,
                formatDate=2,
            )
            out: List[Dict[str, Any]] = []
            for b in bars or []:
                raw_d = b.date
                if isinstance(raw_d, dt.datetime):
                    ts = int(raw_d.timestamp())
                elif isinstance(raw_d, dt.date):
                    ts = int(dt.datetime(raw_d.year, raw_d.month, raw_d.day, tzinfo=dt.timezone.utc).timestamp())
                else:
                    ts = int(time.time())
                out.append({
                    "time": ts,
                    "open": float(b.open),
                    "high": float(b.high),
                    "low": float(b.low),
                    "close": float(b.close),
                    "volume": float(getattr(b, "volume", 0.0) or 0.0),
                })
            if out:
                save_bars_parquet(symbol, norm_tf, out)
            return out
        except Exception as exc:
            self._push_diag("warn", -1, f"Hist bars warning for {symbol} {norm_tf}: {exc}", symbol)
            return []

    def status(self) -> Dict[str, Any]:
        return {
            "connected": self.connected,
            "host": self.config.host,
            "port": self.config.resolve_port(),
            "target": self.config.target,
            "client_id": self.config.data_client_id,
            "subscribed_count": len(self._tickers),
            "subscribed_symbols": list(self._tickers.keys()),
            "max_lines": max(1, min(MAX_IBKR_L1_LINES, int(self.max_lines or DEFAULT_L1_LINES))),
            "use_overnight": self.use_overnight,
            "last_error": self.last_error,
            "diagnostics": self.diagnostics[-15:],
        }
