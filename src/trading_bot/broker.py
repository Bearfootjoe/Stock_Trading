"""Thin wrapper over the Alpaca trading API. Paper trading unless settings say otherwise."""

from __future__ import annotations

import logging
from typing import Protocol

from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderClass, OrderSide, QueryOrderStatus, TimeInForce
from alpaca.trading.requests import (
    GetOrdersRequest,
    MarketOrderRequest,
    StopLossRequest,
    TakeProfitRequest,
)

from .models import Account, Position

log = logging.getLogger(__name__)


class Broker(Protocol):
    paper: bool

    def is_market_open(self) -> bool: ...
    def get_account(self) -> Account: ...
    def get_positions(self) -> list[Position]: ...
    def cancel_open_orders(self, symbol: str) -> int: ...
    def submit_buy_bracket(
        self,
        symbol: str,
        qty: int,
        stop_price: float,
        take_profit_price: float,
        client_order_id: str,
    ) -> str: ...
    def submit_sell(self, symbol: str, qty: float, client_order_id: str) -> str: ...


class AlpacaBroker:
    def __init__(self, api_key: str, secret_key: str, paper: bool = True):
        if not api_key or not secret_key:
            raise ValueError("ALPACA_API_KEY and ALPACA_SECRET_KEY must be set")
        self.paper = paper
        self.client = TradingClient(api_key, secret_key, paper=paper)
        log.info("Alpaca broker ready (%s)", "PAPER" if paper else "LIVE")

    def is_market_open(self) -> bool:
        return bool(self.client.get_clock().is_open)

    def get_account(self) -> Account:
        a = self.client.get_account()
        return Account(
            equity=float(a.equity),
            last_equity=float(a.last_equity),
            buying_power=float(a.buying_power),
            cash=float(a.cash),
        )

    def get_positions(self) -> list[Position]:
        return [
            Position(
                symbol=p.symbol,
                qty=float(p.qty),
                avg_entry_price=float(p.avg_entry_price),
                current_price=float(p.current_price),
                market_value=float(p.market_value),
                unrealized_plpc=float(p.unrealized_plpc),
            )
            for p in self.client.get_all_positions()
        ]

    def cancel_open_orders(self, symbol: str) -> int:
        """Cancel open orders (e.g. bracket legs) so a position can be sold."""
        orders = self.client.get_orders(
            GetOrdersRequest(status=QueryOrderStatus.OPEN, symbols=[symbol], nested=False)
        )
        for o in orders:
            self.client.cancel_order_by_id(o.id)
        return len(orders)

    def submit_buy_bracket(
        self,
        symbol: str,
        qty: int,
        stop_price: float,
        take_profit_price: float,
        client_order_id: str,
    ) -> str:
        order = self.client.submit_order(
            MarketOrderRequest(
                symbol=symbol,
                qty=qty,
                side=OrderSide.BUY,
                type="market",
                time_in_force=TimeInForce.DAY,
                order_class=OrderClass.BRACKET,
                stop_loss=StopLossRequest(stop_price=stop_price),
                take_profit=TakeProfitRequest(limit_price=take_profit_price),
                client_order_id=client_order_id,
            )
        )
        return str(order.id)

    def submit_sell(self, symbol: str, qty: float, client_order_id: str) -> str:
        order = self.client.submit_order(
            MarketOrderRequest(
                symbol=symbol,
                qty=qty,
                side=OrderSide.SELL,
                type="market",
                time_in_force=TimeInForce.DAY,
                client_order_id=client_order_id,
            )
        )
        return str(order.id)
