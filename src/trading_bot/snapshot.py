"""Build the compact market snapshot that is sent to the Claude analyst."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime

import pandas as pd

from .config import RiskConfig
from .indicators import summarize
from .market_data import Headline
from .models import Account, Position


def build_snapshot(
    now: datetime,
    account: Account,
    positions: list[Position],
    bars: dict[str, pd.DataFrame],
    news: dict[str, list[Headline]],
    risk: RiskConfig,
) -> dict:
    held = {p.symbol: p for p in positions}
    symbols = {}
    for sym, df in bars.items():
        if len(df) < 30:
            continue  # not enough history for meaningful indicators
        entry: dict = {"indicators": summarize(df)}
        if sym in held:
            p = held[sym]
            entry["position"] = {
                "qty": p.qty,
                "avg_entry_price": round(p.avg_entry_price, 2),
                "market_value": round(p.market_value, 2),
                "unrealized_pl_pct": round(p.unrealized_plpc * 100, 2),
                "pct_of_equity": round(p.market_value / account.equity * 100, 2)
                if account.equity
                else None,
            }
        entry["news"] = [asdict(h) for h in news.get(sym, [])]
        symbols[sym] = entry

    day_pl = (account.equity / account.last_equity - 1) * 100 if account.last_equity else 0.0
    return {
        "as_of": now.isoformat(timespec="minutes"),
        "account": {
            "equity": round(account.equity, 2),
            "cash": round(account.cash, 2),
            "buying_power": round(account.buying_power, 2),
            "day_pl_pct": round(day_pl, 2),
            "open_positions": len(positions),
        },
        "risk_limits": {
            "max_position_pct_of_equity": risk.max_position_pct,
            "max_total_exposure_pct": risk.max_total_exposure_pct,
            "max_open_positions": risk.max_open_positions,
            "min_confidence_to_trade": risk.min_confidence,
            "max_stop_loss_pct": risk.max_stop_loss_pct,
        },
        "symbols": symbols,
    }


def latest_prices(bars: dict[str, pd.DataFrame], positions: list[Position]) -> dict[str, float]:
    prices = {sym: float(df["close"].iloc[-1]) for sym, df in bars.items() if len(df)}
    for p in positions:  # broker's live price beats the last daily close
        prices[p.symbol] = p.current_price
    return prices
