"""One trading cycle: data -> snapshot -> Claude -> risk -> orders -> storage."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime

from .analyst import ClaudeAnalyst
from .broker import Broker
from .config import AppConfig
from .executor import Executor
from .market_data import MarketData
from .models import Approved, OrderResult, Verdict
from .risk import RiskEngine
from .snapshot import build_snapshot, latest_prices
from .storage import Storage

log = logging.getLogger(__name__)


@dataclass
class CycleOutcome:
    cycle_id: int
    status: str
    verdicts: list[Verdict] = field(default_factory=list)
    orders: list[OrderResult] = field(default_factory=list)
    error: str | None = None


def run_cycle(
    cfg: AppConfig,
    broker: Broker,
    data: MarketData,
    analyst: ClaudeAnalyst,
    storage: Storage,
    *,
    dry_run: bool = False,
    force: bool = False,
    clock: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> CycleOutcome:
    now = clock()
    cycle_key = now.strftime("%Y%m%dT%H%M")
    mode = "paper" if broker.paper else "live"
    cycle_id = storage.start_cycle(cycle_key, now, mode, dry_run)
    log.info("Cycle %s (%s%s) starting", cycle_key, mode, ", dry run" if dry_run else "")

    def finish(status: str, **kw) -> CycleOutcome:
        storage.finish_cycle(
            cycle_id,
            clock(),
            status,
            **{k: v for k, v in kw.items() if k not in ("verdicts", "orders")},
        )
        log.info("Cycle %s finished: %s", cycle_key, status)
        return CycleOutcome(
            cycle_id, status, kw.get("verdicts", []), kw.get("orders", []), kw.get("error")
        )

    try:
        if not force and not broker.is_market_open():
            return finish("market_closed")

        account = broker.get_account()
        positions = broker.get_positions()
        # Always analyse held symbols too, so exits are considered.
        symbols = sorted(set(cfg.watchlist) | {p.symbol for p in positions})
        bars = data.daily_bars(symbols, cfg.data.bar_days)
        news = {}
        for sym in symbols:
            try:
                news[sym] = data.news(sym, cfg.data.news_per_symbol, cfg.data.news_lookback_days)
            except Exception as e:  # news is nice-to-have
                log.warning("News fetch failed for %s: %s", sym, e)
        snapshot = build_snapshot(now, account, positions, bars, news, cfg.risk)
        if not snapshot["symbols"]:
            return finish("no_data", equity=account.equity, error="no usable bar data")

        result = analyst.analyze(snapshot)
        if result.response is None:
            return finish(
                "analyst_failed",
                equity=account.equity,
                snapshot=snapshot,
                model=result.model,
                usage=result.usage,
                error=result.error,
            )
        decisions = result.response.decisions
        log.info("Market view: %s", result.response.market_view)

        # Watchlist for risk includes held symbols so Claude can exit positions opened earlier.
        engine = RiskEngine(cfg.risk, list(symbols))
        verdicts = engine.evaluate_all(
            decisions,
            account,
            positions,
            latest_prices(bars, positions),
            storage.last_trade_times(),
            now,
        )
        for v in verdicts:
            if isinstance(v, Approved):
                log.info(
                    "APPROVED %s %s qty=%s conf=%.2f | %s",
                    v.decision.action.value,
                    v.decision.symbol,
                    v.qty,
                    v.decision.confidence,
                    v.decision.thesis,
                )
            else:
                log.info("REJECTED %s %s: %s", v.decision.action.value, v.decision.symbol, v.reason)
        storage.record_decisions(cycle_id, decisions, verdicts)

        approved = [v for v in verdicts if isinstance(v, Approved)]
        orders = Executor(broker, dry_run).execute(cycle_key, approved)
        for o in orders:
            storage.record_order(cycle_id, now, o)

        status = "ok" if all(o.status != "error" for o in orders) else "order_errors"
        return finish(
            status,
            equity=account.equity,
            market_view=result.response.market_view,
            model=result.model,
            snapshot=snapshot,
            usage=result.usage,
            verdicts=verdicts,
            orders=orders,
        )
    except Exception as e:
        log.exception("Cycle %s crashed", cycle_key)
        return finish("error", error=f"{type(e).__name__}: {e}")
