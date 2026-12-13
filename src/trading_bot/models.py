"""Data models shared across the bot."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from pydantic import BaseModel, Field


class Action(StrEnum):
    BUY = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"


class TradeDecision(BaseModel):
    """One proposal from the Claude analyst. Sizes are fractions of equity (0.05 = 5%)."""

    symbol: str
    action: Action
    confidence: float = Field(description="0.0-1.0 conviction in this action")
    size_pct: float = Field(
        description="For BUY: target position size as a fraction of equity. "
        "For SELL: fraction of the current position to sell (1.0 = all). 0 for HOLD."
    )
    stop_loss_pct: float | None = Field(
        default=None, description="For BUY: stop-loss distance below entry, e.g. 0.05"
    )
    take_profit_pct: float | None = Field(
        default=None, description="For BUY: take-profit distance above entry, e.g. 0.10"
    )
    thesis: str = Field(description="Why: the evidence behind this decision")
    risks: str = Field(description="What would make this decision wrong")


class AnalystResponse(BaseModel):
    market_view: str = Field(description="Short summary of overall market conditions")
    decisions: list[TradeDecision]


@dataclass(frozen=True)
class Position:
    symbol: str
    qty: float
    avg_entry_price: float
    current_price: float
    market_value: float
    unrealized_plpc: float


@dataclass(frozen=True)
class Account:
    equity: float
    last_equity: float  # equity at previous close; basis for the daily loss limit
    buying_power: float
    cash: float


@dataclass(frozen=True)
class Approved:
    decision: TradeDecision
    qty: int
    limit_price: float  # reference price used for sizing
    stop_loss_price: float | None = None
    take_profit_price: float | None = None


@dataclass(frozen=True)
class Rejected:
    decision: TradeDecision
    reason: str


Verdict = Approved | Rejected


@dataclass
class OrderResult:
    symbol: str
    side: str
    qty: int
    client_order_id: str
    broker_order_id: str | None
    status: str
    error: str | None = None
