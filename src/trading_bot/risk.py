"""Deterministic risk rules. The engine can shrink or veto a proposal, never enlarge it."""

from __future__ import annotations

import math
from datetime import datetime, timedelta

from .config import RiskConfig
from .models import Account, Action, Approved, Position, Rejected, TradeDecision, Verdict


def _round_price(p: float) -> float:
    # Alpaca: >= $1 must use at most 2 decimals; < $1 at most 4.
    return round(p, 2) if p >= 1 else round(p, 4)


class RiskEngine:
    def __init__(self, cfg: RiskConfig, watchlist: list[str]):
        self.cfg = cfg
        self.watchlist = {s.upper() for s in watchlist}

    def daily_loss_breached(self, account: Account) -> bool:
        if account.last_equity <= 0:
            return False
        return account.equity / account.last_equity - 1 <= -self.cfg.daily_loss_limit_pct

    def evaluate_all(
        self,
        decisions: list[TradeDecision],
        account: Account,
        positions: list[Position],
        prices: dict[str, float],
        last_trade_at: dict[str, datetime],
        now: datetime,
    ) -> list[Verdict]:
        """Evaluate sells first (they free capital), then buys, tracking running limits."""
        held = {p.symbol: p for p in positions}
        exposure = sum(abs(p.market_value) for p in positions)
        open_count = len(positions)
        buying_power = account.buying_power
        breaker = self.daily_loss_breached(account)
        seen: set[str] = set()
        verdicts: list[Verdict] = []

        ordered = sorted(
            (d for d in decisions if d.action != Action.HOLD),
            key=lambda d: 0 if d.action == Action.SELL else 1,
        )
        for d in ordered:
            sym = d.symbol.upper()

            def reject(reason: str, d: TradeDecision = d) -> None:
                verdicts.append(Rejected(d, reason))

            if sym in seen:
                reject("duplicate decision for symbol this cycle")
                continue
            seen.add(sym)
            if sym not in self.watchlist:
                reject("symbol not on watchlist")
                continue
            if not 0 <= d.confidence <= 1 or d.confidence < self.cfg.min_confidence:
                reject(f"confidence {d.confidence:.2f} below minimum {self.cfg.min_confidence}")
                continue
            price = prices.get(sym)
            if not price or price <= 0:
                reject("no current price")
                continue

            if d.action == Action.SELL:
                pos = held.get(sym)
                if pos is None or pos.qty <= 0:
                    reject("no long position to sell")
                    continue
                frac = min(max(d.size_pct, 0.0), 1.0)
                qty = pos.qty if frac >= 0.999 else math.floor(pos.qty * frac)
                if qty <= 0:
                    reject("sell quantity rounds to zero")
                    continue
                verdicts.append(Approved(d, qty=qty, limit_price=price))
                exposure -= qty * price
                buying_power += qty * price
                if qty >= pos.qty:
                    open_count -= 1
                continue

            # BUY
            if breaker:
                reject("daily loss limit reached; no new buys today")
                continue
            last = last_trade_at.get(sym)
            if last and now - last < timedelta(minutes=self.cfg.cooldown_minutes):
                reject(f"cooldown: last trade at {last.isoformat(timespec='minutes')}")
                continue
            if sym not in held and open_count >= self.cfg.max_open_positions:
                reject(f"max open positions ({self.cfg.max_open_positions}) reached")
                continue
            stop_pct = d.stop_loss_pct or self.cfg.default_stop_loss_pct
            if stop_pct <= 0 or stop_pct > self.cfg.max_stop_loss_pct:
                reject(f"stop-loss {stop_pct:.2%} outside (0, {self.cfg.max_stop_loss_pct:.2%}]")
                continue
            tp_pct = d.take_profit_pct or self.cfg.default_take_profit_pct
            if tp_pct <= 0:
                reject("take-profit must be positive")
                continue

            equity = account.equity
            target_pct = min(max(d.size_pct, 0.0), self.cfg.max_position_pct)
            existing = held[sym].market_value if sym in held else 0.0
            budget = min(
                target_pct * equity - existing,
                self.cfg.max_total_exposure_pct * equity - exposure,
                buying_power,
            )
            qty = math.floor(budget / price) if budget > 0 else 0
            if qty < 1:
                reject("position/exposure/buying-power limits leave no room")
                continue
            verdicts.append(
                Approved(
                    d,
                    qty=qty,
                    limit_price=price,
                    stop_loss_price=_round_price(price * (1 - stop_pct)),
                    take_profit_price=_round_price(price * (1 + tp_pct)),
                )
            )
            exposure += qty * price
            buying_power -= qty * price
            if sym not in held:
                open_count += 1
        return verdicts
