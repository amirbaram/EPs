"""Optional TOS / Charles Schwab Streamer WebSocket adapter (data-only, zero executions).

Uses `aiohttp` + `websockets` (already in `.venv`, zero new pip dependencies).
In Hybrid Mode, Schwab pulls US Equity L2 (`NASDAQ_BOOK`, `NYSE_BOOK`), Time & Sales
(`TIMESALE_EQUITY`), and passive L1 watchlists (`LEVELONE_EQUITIES`), freeing IBKR's
scarce 3-slot L2 / 5-slot Tick-by-Tick limits for CME Futures while ALL order execution
continues exclusively through IBKR (`clientId=301`).
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import urllib.parse

from .config import InstrumentSpec, SchwabConfig
from .protocol import BookLevel, TradeTick

logger = logging.getLogger("bookmap.schwab_data")

SCHWAB_AUTH_URL = "https://api.schwabapi.com/v1/oauth/authorize"
SCHWAB_TOKEN_URL = "https://api.schwabapi.com/v1/oauth/token"
SCHWAB_USER_PREF_URL = "https://api.schwabapi.com/trader/v1/userPreference"


def _parse_book_levels(raw_levels: Any, venue: str) -> List[BookLevel]:
    levels: List[BookLevel] = []
    if not isinstance(raw_levels, list):
        return levels
    for entry in raw_levels:
        if not isinstance(entry, dict):
            continue
        # Schwab BOOK fields: "0": price, "1": aggregate size, "2": market maker count
        px = float(entry.get("0", entry.get("price", 0.0)) or 0.0)
        sz = float(entry.get("1", entry.get("size", 0.0)) or 0.0)
        cnt = int(entry.get("2", entry.get("count", 0)) or 0)
        if px > 0 and sz > 0:
            levels.append(BookLevel(price=px, size=sz, count=cnt, venue=venue))
    return levels


def parse_book_message(msg: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Parse Schwab `NASDAQ_BOOK` or `NYSE_BOOK` WebSocket data message into normalized dicts."""
    service = str(msg.get("service", "")).upper()
    venue = "NASDAQ" if "NASDAQ" in service else ("NYSE" if "NYSE" in service else service)
    out: List[Dict[str, Any]] = []
    for item in msg.get("content", []) or []:
        if not isinstance(item, dict):
            continue
        sym = str(item.get("key", "")).strip().upper().lstrip("/")
        if not sym:
            continue
        raw_ts = item.get("1", msg.get("timestamp", 0)) or 0
        ts_ns = int(float(raw_ts) * 1e6) if float(raw_ts) > 1e11 else time.time_ns()
        bids = _parse_book_levels(item.get("2", []), venue)
        asks = _parse_book_levels(item.get("3", []), venue)
        bids.sort(key=lambda l: l.price, reverse=True)
        asks.sort(key=lambda l: l.price)
        out.append(
            {
                "symbol": sym,
                "service": service,
                "venue": venue,
                "ts_ns": ts_ns,
                "bids": bids,
                "asks": asks,
            }
        )
    return out


def parse_timesale_message(msg: Dict[str, Any]) -> List[TradeTick]:
    """Parse Schwab `TIMESALE_EQUITY` or `TIMESALE_FUTURES` into normalized TradeTick objects."""
    service = str(msg.get("service", "")).upper()
    out: List[TradeTick] = []
    for item in msg.get("content", []) or []:
        if not isinstance(item, dict):
            continue
        sym = str(item.get("key", "")).strip().upper().lstrip("/")
        if not sym:
            continue
        # Schwab TIMESALE fields: 1=Trade Time (ms), 2=Last Price, 3=Last Size, 4=Last Sequence
        raw_ts = item.get("1", msg.get("timestamp", 0)) or 0
        ts_ns = int(float(raw_ts) * 1e6) if float(raw_ts) > 1e11 else time.time_ns()
        px = float(item.get("2", 0.0) or 0.0)
        sz = float(item.get("3", 0.0) or 0.0)
        if px <= 0 or sz <= 0:
            continue
        out.append(
            TradeTick(
                ts_ns=ts_ns,
                symbol=sym,
                source="schwab",
                price=px,
                size=sz,
                side="unknown",  # Classified against live L2 BBO in OrderBookState
                unreported=False,
                exchange=service,
            )
        )
    return out


def parse_levelone_message(msg: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Parse Schwab `LEVELONE_EQUITIES` or `LEVELONE_FUTURES` into watchlist quote dicts."""
    service = str(msg.get("service", "")).upper()
    out: List[Dict[str, Any]] = []
    for item in msg.get("content", []) or []:
        if not isinstance(item, dict):
            continue
        sym = str(item.get("key", "")).strip().upper().lstrip("/")
        if not sym:
            continue
        quote: Dict[str, Any] = {"symbol": sym, "source": "schwab", "service": service}
        if "1" in item:
            quote["bid"] = float(item["1"] or 0.0)
        if "2" in item:
            quote["ask"] = float(item["2"] or 0.0)
        if "3" in item:
            quote["last"] = float(item["3"] or 0.0)
        if "8" in item:
            quote["volume"] = float(item["8"] or 0.0)
        out.append(quote)
    return out


class SchwabDataClient:
    """Async data-only Charles Schwab / TOS Streamer WebSocket client."""

    def __init__(
        self,
        config: SchwabConfig,
        on_l2: Optional[Callable[[str, List[BookLevel], List[BookLevel], int, str], None]] = None,
        on_trade: Optional[Callable[[TradeTick], None]] = None,
        on_quote: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> None:
        self.config = config
        self.on_l2 = on_l2
        self.on_trade = on_trade
        self.on_quote = on_quote

        self.connected: bool = False
        self.last_error: str = ""
        self._ws: Any = None
        self._listen_task: Optional[asyncio.Task] = None
        self._req_id: int = 1
        self._customer_id: str = ""
        self._correl_id: str = ""
        self._subscribed_books: set[str] = set()
        self._subscribed_l1: set[str] = set()

    def build_auth_url(self) -> str:
        params = urllib.parse.urlencode(
            {
                "response_type": "code",
                "client_id": self.config.app_key or "<SCHWAB_APP_KEY>",
                "redirect_uri": self.config.callback_url,
            }
        )
        return f"{SCHWAB_AUTH_URL}?{params}"

    def _load_tokens(self) -> Optional[Dict[str, Any]]:
        p = Path(self.config.token_path)
        if not p.exists():
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None

    def _save_tokens(self, tokens: Dict[str, Any]) -> None:
        p = Path(self.config.token_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tokens["saved_at"] = time.time()
        p.write_text(json.dumps(tokens, indent=2), encoding="utf-8")

    async def _ensure_access_token(self) -> Tuple[Optional[str], str]:
        if not self.config.is_configured:
            return None, "SCHWAB_APP_KEY / SCHWAB_APP_SECRET not set in .env or environment."
        tokens = self._load_tokens()
        if not tokens:
            return None, f"Schwab token file not found at {self.config.token_path}. Complete OAuth login first."
        access_tok = tokens.get("access_token")
        refresh_tok = tokens.get("refresh_token")
        saved_at = float(tokens.get("saved_at", 0.0) or 0.0)
        expires_in = float(tokens.get("expires_in", 1800) or 1800)
        if access_tok and (time.time() - saved_at) < max(60.0, expires_in - 120.0):
            return access_tok, "ok"
        if not refresh_tok:
            return None, "No refresh_token available in schwab_tokens.json."

        import aiohttp

        basic = base64.b64encode(f"{self.config.app_key}:{self.config.app_secret}".encode()).decode()
        headers = {"Authorization": f"Basic {basic}", "Content-Type": "application/x-www-form-urlencoded"}
        data = {"grant_type": "refresh_token", "refresh_token": refresh_tok}
        async with aiohttp.ClientSession() as session:
            async with session.post(SCHWAB_TOKEN_URL, headers=headers, data=data, timeout=15) as resp:
                if resp.status != 200:
                    body = await resp.text()
                    return None, f"Schwab token refresh failed ({resp.status}): {body[:200]}"
                new_toks = await resp.json()
                self._save_tokens(new_toks)
                return new_toks.get("access_token"), "refreshed"

    async def connect(self) -> Tuple[bool, str]:
        if self.connected:
            return True, "already_connected"
        token, msg = await self._ensure_access_token()
        if not token:
            self.last_error = msg
            return False, msg

        import aiohttp
        import websockets

        try:
            headers = {"Authorization": f"Bearer {token}"}
            async with aiohttp.ClientSession() as session:
                async with session.get(SCHWAB_USER_PREF_URL, headers=headers, timeout=15) as resp:
                    if resp.status != 200:
                        body = await resp.text()
                        self.last_error = f"userPreference failed ({resp.status}): {body[:200]}"
                        return False, self.last_error
                    prefs = await resp.json()
            streamer_info = (prefs.get("streamerInfo") or [{}])[0]
            ws_url = streamer_info.get("streamerSocketUrl")
            self._customer_id = streamer_info.get("schwabClientCustomerId", "")
            self._correl_id = streamer_info.get("schwabClientCorrelId", "")
            channel = streamer_info.get("schwabClientChannel", "")
            func_id = streamer_info.get("schwabClientFunctionId", "")
            if not ws_url:
                self.last_error = "Missing streamerSocketUrl from Schwab userPreference."
                return False, self.last_error

            self._ws = await websockets.connect(ws_url, ping_interval=20)
            login_payload = {
                "requests": [
                    {
                        "service": "ADMIN",
                        "command": "LOGIN",
                        "requestid": self._next_req_id(),
                        "schwabClientCustomerId": self._customer_id,
                        "schwabClientCorrelId": self._correl_id,
                        "parameters": {
                            "Authorization": token,
                            "SchwabClientChannel": channel,
                            "SchwabClientFunctionId": func_id,
                        },
                    }
                ]
            }
            await self._ws.send(json.dumps(login_payload))
            self.connected = True
            self.last_error = ""
            self._listen_task = asyncio.create_task(self._listen_loop())
            return True, "connected"
        except Exception as exc:
            self.connected = False
            self.last_error = str(exc)
            return False, str(exc)

    def _next_req_id(self) -> int:
        rid = self._req_id
        self._req_id += 1
        return rid

    async def subscribe_equity_book(self, symbol: str) -> bool:
        if not self.connected or not self._ws:
            return False
        sym = symbol.upper()
        if sym in self._subscribed_books:
            return True
        payload = {
            "requests": [
                {
                    "service": "NASDAQ_BOOK",
                    "command": "ADD",
                    "requestid": self._next_req_id(),
                    "schwabClientCustomerId": self._customer_id,
                    "schwabClientCorrelId": self._correl_id,
                    "parameters": {"keys": sym, "fields": "0,1,2,3"},
                },
                {
                    "service": "NYSE_BOOK",
                    "command": "ADD",
                    "requestid": self._next_req_id(),
                    "schwabClientCustomerId": self._customer_id,
                    "schwabClientCorrelId": self._correl_id,
                    "parameters": {"keys": sym, "fields": "0,1,2,3"},
                },
                {
                    "service": "TIMESALE_EQUITY",
                    "command": "ADD",
                    "requestid": self._next_req_id(),
                    "schwabClientCustomerId": self._customer_id,
                    "schwabClientCorrelId": self._correl_id,
                    "parameters": {"keys": sym, "fields": "0,1,2,3,4"},
                },
            ]
        }
        await self._ws.send(json.dumps(payload))
        self._subscribed_books.add(sym)
        return True

    async def subscribe_levelone(self, symbols: List[str]) -> bool:
        if not self.connected or not self._ws or not symbols:
            return False
        clean = [s.upper() for s in symbols if s.upper() not in self._subscribed_l1]
        if not clean:
            return True
        payload = {
            "requests": [
                {
                    "service": "LEVELONE_EQUITIES",
                    "command": "ADD",
                    "requestid": self._next_req_id(),
                    "schwabClientCustomerId": self._customer_id,
                    "schwabClientCorrelId": self._correl_id,
                    "parameters": {"keys": ",".join(clean), "fields": "0,1,2,3,8"},
                }
            ]
        }
        await self._ws.send(json.dumps(payload))
        self._subscribed_l1.update(clean)
        return True

    async def _listen_loop(self) -> None:
        try:
            async for raw in self._ws:
                msg = json.loads(raw)
                for data_item in msg.get("data", []) or []:
                    svc = str(data_item.get("service", "")).upper()
                    if svc in ("NASDAQ_BOOK", "NYSE_BOOK"):
                        for b in parse_book_message(data_item):
                            if self.on_l2:
                                self.on_l2(b["symbol"], b["bids"], b["asks"], b["ts_ns"], "schwab")
                    elif svc in ("TIMESALE_EQUITY", "TIMESALE_FUTURES"):
                        for t in parse_timesale_message(data_item):
                            if self.on_trade:
                                self.on_trade(t)
                    elif svc in ("LEVELONE_EQUITIES", "LEVELONE_FUTURES"):
                        for q in parse_levelone_message(data_item):
                            if self.on_quote:
                                self.on_quote(q)
        except Exception as exc:
            self.last_error = str(exc)
        finally:
            self.connected = False

    async def disconnect(self) -> None:
        self.connected = False
        if self._listen_task and not self._listen_task.done():
            self._listen_task.cancel()
        if self._ws:
            try:
                await self._ws.close()
            except Exception:
                pass
        self._ws = None
        self._subscribed_books.clear()
        self._subscribed_l1.clear()

    def status(self) -> Dict[str, Any]:
        return {
            **self.config.to_public_dict(),
            "connected": self.connected,
            "last_error": self.last_error,
            "subscribed_books": sorted(self._subscribed_books),
            "subscribed_l1_count": len(self._subscribed_l1),
            "auth_url": self.build_auth_url(),
        }


class FeedRouter:
    """Chooses the optimal data feed per symbol while keeping execution strictly on IBKR/Sim."""

    @staticmethod
    def select_data_source(
        spec: InstrumentSpec,
        routing_mode: str,
        ibkr_connected: bool,
        schwab_connected: bool,
    ) -> str:
        mode = (routing_mode or "auto_hybrid").lower()
        if mode == "replay":
            return "replay"
        if mode == "ibkr_only":
            return "ibkr" if ibkr_connected else "replay"
        if mode == "schwab_equities":
            if not spec.is_future and schwab_connected:
                return "schwab"
            return "ibkr" if ibkr_connected else "replay"
        # Default: auto_hybrid — Equities to Schwab/TOS when available (saving IBKR L2 slots),
        # CME/COMEX/NYMEX Futures always to IBKR when connected.
        if not spec.is_future and schwab_connected:
            return "schwab"
        if ibkr_connected:
            return "ibkr"
        return "replay"

    @staticmethod
    def select_exec_target(ibkr_exec_connected: bool) -> str:
        """All live/paper executions ALWAYS route to IBKR Exec (`clientId=301`), never Schwab/TOS."""
        return "ibkr" if ibkr_exec_connected else "sim"
