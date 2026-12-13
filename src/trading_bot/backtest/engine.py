"""Day-by-day backtest loop reusing the live snapshot builder and risk engine.

Timeline for each trading day D:
  1. fill orders decided yesterday at D's open
  2. apply stop-loss / take-profit exits using D's high/low
  3. mark the portfolio to D's close
  4. if D is a decision day: build a snapshot from data up to D's close only,
     ask the decider, run the risk engine, queue approved orders for D+1's open
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, time
from pathlib import Path

import pandas as pd

from ..config import AppConfig
from ..models import Action, Approved
from ..risk import RiskEngine
from ..snapshot import build_snapshot, latest_prices
from . import metrics
from .anonymize import Anonymizer
from .data import HistoricalData
from .sim import Fill, PendingOrder, Simulator, Trade
from .strategies import BudgetExceeded, Decider

log = logging.getLogger(__name__)

# Decisions use data through the close (16:00 New York, i.e. 20:00 or 21:00 UTC).
# News is cut off at 20:00 UTC so nothing published after the close can leak in.
DECISION_UTC = time(20, 0)


@dataclass
class BacktestParams:
    start: pd.Timestamp
    end: pd.Timestamp
    symbols: list[str]
    initial_cash: float = 100_000.0
    every_n_days: int = 1
    slippage_bps: float = 5.0
    anonymize: bool = False
    use_news: bool = True
    benchmark: str | None = "SPY"


@dataclass
class BacktestResult:
    params: BacktestParams
    strategy: str
    equity: pd.DataFrame  # index date; columns equity, invested, benchmark
    trades: list[Trade]
    fills: list[Fill]
    decisions: list[dict]
    stats: dict = field(default_factory=dict)
    stopped_early: str | None = None
    decider_info: dict = field(default_factory=dict)


def run_backtest(
    data: HistoricalData, decider: Decider, cfg: AppConfig, p: BacktestParams
) -> BacktestResult:
    symbols = [s.upper() for s in p.symbols if s.upper() in data.bars]
    missing = set(s.upper() for s in p.symbols) - set(symbols)
    if missing:
        log.warning("No data for %s; they are skipped", ", ".join(sorted(missing)))
    if not symbols:
        raise ValueError("no symbols with data")
    calendar = [
        d for d in data.calendar(p.start, p.end) if any(d in data.bars[s].index for s in symbols)
    ]
    if len(calendar) < 2:
        raise ValueError("not enough trading days in the requested range")

    anon = None
    if p.anonymize:
        base = {}
        for s in symbols:
            first = data.bars_until(s, calendar[0], 1)
            if len(first):
                base[s] = float(first["close"].iloc[-1])
        anon = Anonymizer(symbols, base)

    sim = Simulator(cash=p.initial_cash, slippage_bps=p.slippage_bps)
    engine = RiskEngine(cfg.risk, symbols)
    last_equity = p.initial_cash
    last_trade_at: dict[str, datetime] = {}
    rows, decision_rows = [], []
    stopped_early = None
    decision_days = 0

    for i, day in enumerate(calendar):
        today = {s: b for s in symbols if (b := data.bar_on(s, day)) is not None}
        sim.fill_pending(day, today)
        sim.process_brackets(day, today)
        eq = sim.mark(today)
        rows.append((day, eq, eq - sim.cash))

        is_last = i == len(calendar) - 1
        if not is_last and i % p.every_n_days == 0:
            now = datetime.combine(day.date(), DECISION_UTC, tzinfo=UTC)
            positions = sim.position_views()
            account = sim.account(last_equity)
            hist = {s: data.bars_until(s, day, cfg.data.bar_days) for s in symbols}
            news = {}
            if p.use_news and not p.anonymize:
                cutoff = now.replace(tzinfo=None)
                news = {
                    s: data.news_until(
                        s, cutoff, cfg.data.news_per_symbol, cfg.data.news_lookback_days
                    )
                    for s in symbols
                }
            snap = build_snapshot(now, account, positions, hist, news, cfg.risk)
            if anon:
                snap = anon.snapshot(snap, i + 1)
            if snap["symbols"]:
                try:
                    result = decider.analyze(snap)
                except BudgetExceeded as e:
                    stopped_early = str(e)
                    log.warning("Stopping early on %s: %s", day.date(), e)
                    break
                decision_days += 1
                if result.response is None:
                    decision_rows.append(
                        {
                            "date": day.date(),
                            "symbol": None,
                            "action": None,
                            "verdict": "analyst_failed",
                            "reason": result.error,
                        }
                    )
                else:
                    decisions = result.response.decisions
                    if anon:
                        decisions = [
                            d.model_copy(update={"symbol": anon.real_symbol(d.symbol)})
                            for d in decisions
                        ]
                    verdicts = engine.evaluate_all(
                        decisions,
                        account,
                        positions,
                        latest_prices(hist, positions),
                        last_trade_at,
                        now,
                    )
                    by_id = {id(v.decision): v for v in verdicts}
                    for d in decisions:
                        v = by_id.get(id(d))
                        row = {
                            "date": day.date(),
                            "symbol": d.symbol.upper(),
                            "action": d.action.value,
                            "confidence": d.confidence,
                            "size_pct": d.size_pct,
                            "verdict": "hold",
                            "reason": None,
                            "qty": None,
                            "thesis": d.thesis,
                            "risks": d.risks,
                        }
                        if isinstance(v, Approved):
                            row.update(verdict="approved", qty=v.qty)
                            sym = d.symbol.upper()
                            is_buy = d.action == Action.BUY
                            sim.submit(
                                PendingOrder(
                                    sym,
                                    "buy" if is_buy else "sell",
                                    v.qty,
                                    (d.stop_loss_pct or cfg.risk.default_stop_loss_pct)
                                    if is_buy
                                    else None,
                                    (d.take_profit_pct or cfg.risk.default_take_profit_pct)
                                    if is_buy
                                    else None,
                                )
                            )
                            last_trade_at[sym] = now
                        elif v is not None:
                            row.update(verdict="rejected", reason=v.reason)
                        decision_rows.append(row)
        last_equity = eq

    end_day = rows[-1][0]
    sim.close_all(end_day)  # realise open positions at the last close for trade stats

    eq_df = pd.DataFrame(rows, columns=["date", "equity", "invested"]).set_index("date")
    eq_df["benchmark"] = _benchmark(data, p, eq_df.index, symbols)

    stats = {
        "strategy": metrics.series_stats(eq_df["equity"]),
        "benchmark": metrics.series_stats(eq_df["benchmark"].dropna()),
        "trades": metrics.trade_stats(sim.trades),
        "exposure_pct": metrics.exposure_pct(eq_df["equity"], eq_df["invested"]),
        "days": len(eq_df),
        "decision_days": decision_days,
    }
    info = {"name": getattr(decider, "name", type(decider).__name__)}
    for attr in ("calls", "cache_hits", "usage_totals"):
        if hasattr(decider, attr):
            info[attr] = getattr(decider, attr)
    return BacktestResult(
        p, info["name"], eq_df, sim.trades, sim.fills, decision_rows, stats, stopped_early, info
    )


def _benchmark(data: HistoricalData, p: BacktestParams, dates, symbols) -> pd.Series:
    """Buy-and-hold of the benchmark symbol, else an equal-weight basket of the symbols."""
    names = [p.benchmark.upper()] if p.benchmark and p.benchmark.upper() in data.bars else symbols
    curves = []
    for s in names:
        closes = data.bars[s]["close"].reindex(dates).ffill().bfill()
        curves.append(closes / closes.iloc[0])
    return pd.concat(curves, axis=1).mean(axis=1) * p.initial_cash


def save_result(result: BacktestResult, out_root: str | Path) -> Path:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
    safe = result.strategy.replace(":", "_")
    out = Path(out_root) / f"{stamp}_{safe}"
    out.mkdir(parents=True, exist_ok=True)
    result.equity.to_csv(out / "equity.csv")
    pd.DataFrame(
        [
            {**asdict(t), "pnl": round(t.pnl, 2), "return_pct": round(t.return_pct * 100, 2)}
            for t in result.trades
        ]
    ).to_csv(out / "trades.csv", index=False)
    pd.DataFrame([asdict(f) for f in result.fills]).to_csv(out / "fills.csv", index=False)
    pd.DataFrame(result.decisions).to_csv(out / "decisions.csv", index=False)
    summary = {
        "strategy": result.strategy,
        "params": {
            **asdict(result.params),
            "start": str(result.params.start.date()),
            "end": str(result.params.end.date()),
        },
        "stats": result.stats,
        "decider": result.decider_info,
        "stopped_early": result.stopped_early,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return out


def format_summary(result: BacktestResult) -> str:
    p, s = result.params, result.stats
    st, bm, tr = s["strategy"], s["benchmark"], s["trades"]
    bench_name = p.benchmark if p.benchmark else "equal-weight basket"
    lines = [
        f"Backtest {p.start.date()} -> {p.end.date()}  strategy={result.strategy}"
        f"{'  [anonymized]' if p.anonymize else ''}",
        f"Symbols: {', '.join(p.symbols)}  | decisions every {p.every_n_days} day(s), "
        f"slippage {p.slippage_bps} bps",
        "",
        f"{'':18}{'Strategy':>12}{'Benchmark':>12}",
    ]
    for key, label in [
        ("total_return_pct", "Total return %"),
        ("cagr_pct", "CAGR %"),
        ("volatility_pct", "Volatility %"),
        ("sharpe", "Sharpe"),
        ("sortino", "Sortino"),
        ("max_drawdown_pct", "Max drawdown %"),
    ]:
        lines.append(f"{label:18}{st.get(key, '-')!s:>12}{bm.get(key, '-')!s:>12}")
    lines += [
        f"(benchmark: buy & hold {bench_name})",
        "",
        f"Trades: {tr.get('trades', 0)}  win rate: {tr.get('win_rate_pct', '-')}%  "
        f"avg win: {tr.get('avg_win_pct', '-')}%  avg loss: {tr.get('avg_loss_pct', '-')}%  "
        f"profit factor: {tr.get('profit_factor', '-')}",
        f"Avg hold: {tr.get('avg_hold_days', '-')} days  exits: {tr.get('exits', {})}  "
        f"avg exposure: {s['exposure_pct']}%",
    ]
    info = result.decider_info
    if "calls" in info:
        u = info.get("usage_totals", {})
        lines.append(
            f"Claude: {info['calls']} paid calls, {info['cache_hits']} cached; tokens in="
            f"{u.get('input_tokens', 0)} out={u.get('output_tokens', 0)} "
            f"cache_read={u.get('cache_read_input_tokens', 0)}"
        )
    if result.stopped_early:
        lines.append(f"STOPPED EARLY: {result.stopped_early}")
    if not p.anonymize and result.strategy.startswith("claude"):
        lines.append(
            "Caution: Claude saw real tickers, dates and news. If this period is before the "
            "model's training cutoff it may recall what happened next, which inflates "
            "results. Compare with --anonymize."
        )
    return "\n".join(lines)
