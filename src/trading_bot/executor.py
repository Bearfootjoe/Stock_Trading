"""Turn approved verdicts into broker orders (or log them in dry-run mode)."""

from __future__ import annotations

import logging

from .broker import Broker
from .models import Action, Approved, OrderResult

log = logging.getLogger(__name__)


def client_order_id(cycle_key: str, symbol: str, side: str) -> str:
    # Alpaca rejects a duplicate client_order_id, so re-running a cycle cannot double-order.
    return f"tb-{cycle_key}-{symbol}-{side}"[:48]


class Executor:
    def __init__(self, broker: Broker | None, dry_run: bool):
        if broker is None and not dry_run:
            raise ValueError("A broker is required unless dry_run is set")
        self.broker = broker
        self.dry_run = dry_run

    def execute(self, cycle_key: str, approved: list[Approved]) -> list[OrderResult]:
        results: list[OrderResult] = []
        for a in approved:
            sym = a.decision.symbol.upper()
            side = "sell" if a.decision.action == Action.SELL else "buy"
            coid = client_order_id(cycle_key, sym, side)
            if self.dry_run:
                log.info(
                    "[DRY RUN] %s %s x%s (stop=%s tp=%s)",
                    side.upper(),
                    sym,
                    a.qty,
                    a.stop_loss_price,
                    a.take_profit_price,
                )
                results.append(OrderResult(sym, side, a.qty, coid, None, "dry_run"))
                continue
            try:
                if side == "sell":
                    cancelled = self.broker.cancel_open_orders(sym)
                    if cancelled:
                        log.info("Cancelled %d open order(s) for %s before selling", cancelled, sym)
                    oid = self.broker.submit_sell(sym, a.qty, coid)
                else:
                    oid = self.broker.submit_buy_bracket(
                        sym, int(a.qty), a.stop_loss_price, a.take_profit_price, coid
                    )
                log.info("Submitted %s %s x%s -> order %s", side.upper(), sym, a.qty, oid)
                results.append(OrderResult(sym, side, a.qty, coid, oid, "submitted"))
            except Exception as e:  # one failed order must not stop the others
                log.exception("Order failed: %s %s", side, sym)
                results.append(OrderResult(sym, side, a.qty, coid, None, "error", str(e)))
        return results
