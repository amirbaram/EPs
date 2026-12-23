"""Broker-agnostic wire protocol dataclasses for Bookmap streaming and execution."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional


@dataclass
class BookLevel:
    price: float
    size: float
    count: int = 0
    venue: str = ""

    def to_list(self) -> List[Any]:
        if self.venue:
            return [self.price, self.size, self.count, self.venue]
        if self.count:
            return [self.price, self.size, self.count]
        return [self.price, self.size]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class L2Snapshot:
    ts_ns: int
    symbol: str
    source: str  # "ibkr" | "schwab" | "replay" | "synthetic"
    bids: List[BookLevel]
    asks: List[BookLevel]
    bbo_bid: float = 0.0
    bbo_ask: float = 0.0
    pull_stack_bids: Dict[str, float] = field(default_factory=dict)
    pull_stack_asks: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": "l2_snapshot",
            "ts_ns": self.ts_ns,
            "symbol": self.symbol,
            "source": self.source,
            "bbo_bid": self.bbo_bid,
            "bbo_ask": self.bbo_ask,
            "bids": [[l.price, l.size] for l in self.bids],
            "asks": [[l.price, l.size] for l in self.asks],
            "pull_stack_bids": self.pull_stack_bids,
            "pull_stack_asks": self.pull_stack_asks,
        }


@dataclass
class TradeTick:
    ts_ns: int
    symbol: str
    source: str
    price: float
    size: float
    side: str = "unknown"  # "buy" | "sell" | "unknown"
    unreported: bool = False
    exchange: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": "trade",
            "ts_ns": self.ts_ns,
            "symbol": self.symbol,
            "source": self.source,
            "price": self.price,
            "size": self.size,
            "side": self.side,
            "unreported": self.unreported,
        }


@dataclass
class DetectorEvent:
    id: str
    ts_ns: int
    symbol: str
    event_type: str  # ABSORPTION | ICEBERG | SWEEP | WALL_PULL | IMBALANCE | EXHAUSTION | INITIATIVE_BREAKOUT | TRAPPED_TRADERS | UNFINISHED_BUSINESS
    price: float
    score: int  # 0..100
    bias: str  # "bull" | "bear" | "neutral"
    level_context: str = ""
    summary: str = ""
    metrics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": "detector_event",
            "id": self.id,
            "ts_ns": self.ts_ns,
            "symbol": self.symbol,
            "event_type": self.event_type,
            "price": self.price,
            "score": self.score,
            "bias": self.bias,
            "level_context": self.level_context,
            "summary": self.summary,
            "metrics": self.metrics,
        }


@dataclass
class OrderState:
    order_id: int
    symbol: str
    action: str  # "BUY" | "SELL"
    order_type: str  # "LMT" | "STP" | "STP LMT" | "MKT"
    qty: int
    status: str  # "PreSubmitted" | "Submitted" | "Filled" | "Cancelled" | "Inactive" | "PendingSubmit"
    parent_id: int = 0
    filled_qty: int = 0
    limit_price: Optional[float] = None
    stop_price: Optional[float] = None
    avg_fill_price: float = 0.0
    tif: str = "DAY"
    oca_group: str = ""
    role: str = "ENTRY"  # "ENTRY" | "TP" | "TP1" | "TP2" | "SL" | "SL1" | "SL2" | "FLATTEN"
    adaptive: str = "Off"
    transmit: bool = True
    broker: str = "SIM"  # "SIM" | "IBKR"
    client_id: int = 0
    updated_ts_ns: int = 0

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["type"] = "order_state"
        return d


@dataclass
class PositionState:
    symbol: str
    qty: int = 0
    avg_cost: float = 0.0
    unrealized_pnl: float = 0.0
    realized_pnl: float = 0.0
    market_price: float = 0.0
    broker: str = "SIM"

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["type"] = "position_state"
        return d


@dataclass
class BracketRequest:
    symbol: str
    action: str  # "BUY" | "SELL"
    qty: int
    entry_type: str = "LMT"  # "LMT" | "STP" | "STP LMT" | "MKT"
    entry_price: Optional[float] = None
    stop_price: float = 0.0
    tp1_price: Optional[float] = None
    tp2_price: Optional[float] = None
    split_bracket: bool = False
    tif: str = "DAY"
    outside_rth: bool = True
    adaptive: str = "Off"
    override_fat_finger: bool = False


@dataclass
class OrderModifyRequest:
    order_id: int
    symbol: str
    new_price: Optional[float] = None
    new_stop_price: Optional[float] = None
    new_qty: Optional[int] = None
    new_order_type: Optional[str] = None
    override_fat_finger: bool = False
    client_id: Optional[int] = None


@dataclass
class StagedBracket:
    stage_id: str
    symbol: str
    action: str
    qty: int
    entry_price: float
    stop_price: float
    tp1_price: float
    tp2_price: float
    split_bracket: bool
    source_event_id: str = ""
    event_type: str = ""
    level_context: str = ""
    risk_dollars: float = 0.0
    score: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
