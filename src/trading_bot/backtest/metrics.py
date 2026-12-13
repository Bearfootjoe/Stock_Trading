"""Performance statistics for a backtest."""

from __future__ import annotations

import math

import pandas as pd

from .sim import Trade

TRADING_DAYS = 252


def max_drawdown(equity: pd.Series) -> float:
    if equity.empty:
        return 0.0
    return float((equity / equity.cummax() - 1).min())


def series_stats(equity: pd.Series) -> dict:
    equity = equity.dropna()
    if len(equity) < 2:
        return {"total_return_pct": 0.0}
    rets = equity.pct_change().dropna()
    years = len(rets) / TRADING_DAYS
    total = equity.iloc[-1] / equity.iloc[0] - 1
    vol = float(rets.std() * math.sqrt(TRADING_DAYS)) if len(rets) > 1 else 0.0
    sharpe = float(rets.mean() / rets.std() * math.sqrt(TRADING_DAYS)) if rets.std() else 0.0
    downside = rets[rets < 0]
    sortino = (
        float(rets.mean() / downside.std() * math.sqrt(TRADING_DAYS))
        if len(downside) > 1 and downside.std()
        else 0.0
    )
    cagr = (1 + total) ** (1 / years) - 1 if years > 0 and total > -1 else -1.0
    return {
        "total_return_pct": round(total * 100, 2),
        "cagr_pct": round(cagr * 100, 2),
        "volatility_pct": round(vol * 100, 2),
        "sharpe": round(sharpe, 2),
        "sortino": round(sortino, 2),
        "max_drawdown_pct": round(max_drawdown(equity) * 100, 2),
    }


def trade_stats(trades: list[Trade]) -> dict:
    if not trades:
        return {"trades": 0}
    wins = [t for t in trades if t.pnl > 0]
    losses = [t for t in trades if t.pnl <= 0]
    gross_win = sum(t.pnl for t in wins)
    gross_loss = -sum(t.pnl for t in losses)
    holds = [(t.exit_date - t.entry_date).days for t in trades]
    by_reason: dict[str, int] = {}
    for t in trades:
        by_reason[t.exit_reason] = by_reason.get(t.exit_reason, 0) + 1
    return {
        "trades": len(trades),
        "win_rate_pct": round(len(wins) / len(trades) * 100, 1),
        "avg_win_pct": round(sum(t.return_pct for t in wins) / len(wins) * 100, 2)
        if wins
        else None,
        "avg_loss_pct": round(sum(t.return_pct for t in losses) / len(losses) * 100, 2)
        if losses
        else None,
        "profit_factor": round(gross_win / gross_loss, 2) if gross_loss else None,
        "total_pnl": round(gross_win - gross_loss, 2),
        "avg_hold_days": round(sum(holds) / len(holds), 1),
        "exits": by_reason,
    }


def exposure_pct(equity: pd.Series, invested: pd.Series) -> float:
    if equity.empty:
        return 0.0
    return round(float((invested / equity).mean() * 100), 1)
