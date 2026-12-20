"""Bookmap-style Order-Flow, DOM Visualization & IBKR Execution Studio."""

__version__ = "1.0.0"

from .config import (
    DEFAULT_INSTRUMENTS,
    IBKRConfig,
    InstrumentSpec,
    RiskConfig,
    SchwabConfig,
    compute_risk_qty,
    quantize_price,
    resolve_instrument,
)
from .protocol import (
    BookLevel,
    BracketRequest,
    DetectorEvent,
    L2Snapshot,
    OrderModifyRequest,
    OrderState,
    PositionState,
    StagedBracket,
    TradeTick,
)
from .book_state import OrderBookState, classify_trade_side

__all__ = [
    "__version__",
    "DEFAULT_INSTRUMENTS",
    "IBKRConfig",
    "InstrumentSpec",
    "RiskConfig",
    "SchwabConfig",
    "compute_risk_qty",
    "quantize_price",
    "resolve_instrument",
    "BookLevel",
    "BracketRequest",
    "DetectorEvent",
    "L2Snapshot",
    "OrderModifyRequest",
    "OrderState",
    "PositionState",
    "StagedBracket",
    "TradeTick",
    "OrderBookState",
    "classify_trade_side",
]
