"""Portfolio simulator with next-open fills and bracket (stop-loss / take-profit) exits.

Fill model (daily bars):
- Orders decided after day D's close fill at day D+1's open, with slippage.
- Each day, an open position's stop triggers if low <= stop (fills at the stop, or at the
  open if the price gapped below it); its target triggers if high >= target (fills at the
  target, or at the open if it gapped above). If both are touched on the same day the stop
  is assumed to hit first -- daily bars can't tell which came first, so be conservative.
- Long only, no margin: buys are limited to available cash at the fill price.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import pandas as pd

from ..models import Account, Position


@dataclass
class PendingOrder:
    symbol: str
    side: str  # "buy" | "sell"
    qty: float
    stop_loss_pct: float | None = None
    take_profit_pct: float | None = None


@dataclass
class SimPosition:
    symbol: str
    qty: float
    avg_price: float
    stop_price: float | None
    take_profit_price: float | None
    entry_date: pd.Timestamp


@dataclass
class Trade:
    """A (possibly partial) round trip, recorded when shares are sold."""

    symbol: str
    entry_date: pd.Timestamp
    exit_date: pd.Timestamp
    qty: float
    entry_price: float
    exit_price: float
    exit_reason: str  # signal | stop | target | end

    @property
    def pnl(self) -> float:
        return (self.exit_price - self.entry_price) * self.qty

    @property
    def return_pct(self) -> float:
        return self.exit_price / self.entry_price - 1


@dataclass
class Fill:
    date: pd.Timestamp
    symbol: str
    side: str
    qty: float
    price: float
    reason: str


@dataclass
class Simulator:
    cash: float
    slippage_bps: float = 5.0
    positions: dict[str, SimPosition] = field(default_factory=dict)
    pending: list[PendingOrder] = field(default_factory=list)
    trades: list[Trade] = field(default_factory=list)
    fills: list[Fill] = field(default_factory=list)
    last_close: dict[str, float] = field(default_factory=dict)

    @property
    def _slip(self) -> float:
        return self.slippage_bps / 10_000

    # ---- order handling -------------------------------------------------------------
    def submit(self, order: PendingOrder) -> None:
        self.pending.append(order)

    def _sell(self, date, pos: SimPosition, qty: float, price: float, reason: str) -> None:
        qty = min(qty, pos.qty)
        self.cash += qty * price
        self.trades.append(
            Trade(pos.symbol, pos.entry_date, date, qty, pos.avg_price, price, reason)
        )
        self.fills.append(Fill(date, pos.symbol, "sell", qty, price, reason))
        pos.qty -= qty
        if pos.qty <= 1e-9:
            del self.positions[pos.symbol]

    def fill_pending(self, date: pd.Timestamp, bars: dict[str, pd.Series]) -> None:
        """Fill yesterday's orders at today's open. Sells first to free cash."""
        orders, self.pending = self.pending, []
        for o in sorted(orders, key=lambda o: 0 if o.side == "sell" else 1):
            bar = bars.get(o.symbol)
            if bar is None:  # no trading in this symbol today; carry the order over
                self.pending.append(o)
                continue
            open_ = float(bar["open"])
            if o.side == "sell":
                pos = self.positions.get(o.symbol)
                if pos:
                    self._sell(date, pos, o.qty, open_ * (1 - self._slip), "signal")
                continue
            price = open_ * (1 + self._slip)
            qty = min(o.qty, math.floor(self.cash / price))
            if qty < 1:
                continue
            self.cash -= qty * price
            stop = price * (1 - o.stop_loss_pct) if o.stop_loss_pct else None
            target = price * (1 + o.take_profit_pct) if o.take_profit_pct else None
            pos = self.positions.get(o.symbol)
            if pos:  # add to position; the newest bracket applies to the whole position
                total = pos.qty + qty
                pos.avg_price = (pos.avg_price * pos.qty + price * qty) / total
                pos.qty = total
                pos.stop_price, pos.take_profit_price = stop, target
            else:
                self.positions[o.symbol] = SimPosition(o.symbol, qty, price, stop, target, date)
            self.fills.append(Fill(date, o.symbol, "buy", qty, price, "signal"))

    def process_brackets(self, date: pd.Timestamp, bars: dict[str, pd.Series]) -> None:
        for sym in list(self.positions):
            pos, bar = self.positions[sym], bars.get(sym)
            if bar is None:
                continue
            open_, high, low = float(bar["open"]), float(bar["high"]), float(bar["low"])
            if pos.stop_price is not None and low <= pos.stop_price:
                price = min(open_, pos.stop_price) * (1 - self._slip)
                self._sell(date, pos, pos.qty, price, "stop")
            elif pos.take_profit_price is not None and high >= pos.take_profit_price:
                self._sell(date, pos, pos.qty, max(open_, pos.take_profit_price), "target")

    def mark(self, bars: dict[str, pd.Series]) -> float:
        for sym, bar in bars.items():
            self.last_close[sym] = float(bar["close"])
        return self.equity()

    def equity(self) -> float:
        return self.cash + sum(
            p.qty * self.last_close.get(p.symbol, p.avg_price) for p in self.positions.values()
        )

    def close_all(self, date: pd.Timestamp) -> None:
        for pos in list(self.positions.values()):
            px = self.last_close.get(pos.symbol, pos.avg_price)
            self._sell(date, pos, pos.qty, px, "end")

    # ---- views for the decision layer --------------------------------------------------
    def account(self, last_equity: float) -> Account:
        eq = self.equity()
        return Account(equity=eq, last_equity=last_equity, buying_power=self.cash, cash=self.cash)

    def position_views(self) -> list[Position]:
        out = []
        for p in self.positions.values():
            px = self.last_close.get(p.symbol, p.avg_price)
            out.append(Position(p.symbol, p.qty, p.avg_price, px, p.qty * px, px / p.avg_price - 1))
        return out
