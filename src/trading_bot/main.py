"""Command-line entry point: run-once, schedule, report."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

from .config import Settings, load_settings
from .storage import Storage

log = logging.getLogger("trading_bot")


def setup_logging(log_path: str, verbose: bool = False) -> None:
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    root = logging.getLogger()
    root.setLevel(logging.DEBUG if verbose else logging.INFO)
    fh = RotatingFileHandler(log_path, maxBytes=5_000_000, backupCount=5)
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    root.handlers[:] = [fh, sh]
    for noisy in ("httpx", "httpcore", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def build_and_run(settings: Settings, dry_run: bool, force: bool) -> int:
    from .analyst import ClaudeAnalyst
    from .broker import AlpacaBroker
    from .cycle import run_cycle
    from .market_data import AlpacaMarketData

    s = settings.secrets
    broker = AlpacaBroker(s.alpaca_api_key, s.alpaca_secret_key, paper=settings.paper)
    data = AlpacaMarketData(s.alpaca_api_key, s.alpaca_secret_key)
    analyst = ClaudeAnalyst(settings.app.analyst)
    storage = Storage(settings.app.storage.db_path)
    outcome = run_cycle(settings.app, broker, data, analyst, storage, dry_run=dry_run, force=force)
    return 0 if outcome.status in ("ok", "market_closed") else 1


def cmd_schedule(settings: Settings, dry_run: bool) -> int:
    from apscheduler.schedulers.blocking import BlockingScheduler
    from apscheduler.triggers.cron import CronTrigger

    sched = BlockingScheduler(timezone=settings.app.schedule.timezone)
    for t in settings.app.schedule.times:
        hour, minute = t.split(":")
        sched.add_job(
            build_and_run,
            CronTrigger(
                day_of_week="mon-fri",
                hour=int(hour),
                minute=int(minute),
                timezone=settings.app.schedule.timezone,
            ),
            args=[settings, dry_run, False],
            name=f"cycle@{t}",
            misfire_grace_time=600,
            coalesce=True,
            max_instances=1,
        )
    log.info(
        "Scheduler started: weekdays at %s (%s)",
        ", ".join(settings.app.schedule.times),
        settings.app.schedule.timezone,
    )
    try:
        sched.start()
    except (KeyboardInterrupt, SystemExit):
        log.info("Scheduler stopped")
    return 0


def cmd_report(settings: Settings, cycles: int) -> int:
    st = Storage(settings.app.storage.db_path)
    eq = st.equity_series()
    if eq:
        first, last = eq[0][1], eq[-1][1]
        peak, max_dd = first, 0.0
        for _, e in eq:
            peak = max(peak, e)
            max_dd = min(max_dd, e / peak - 1)
        print(
            f"Equity: {first:,.2f} -> {last:,.2f} ({(last / first - 1) * 100:+.2f}%) "
            f"over {len(eq)} cycles; max drawdown {max_dd * 100:.2f}%"
        )
    else:
        print("No cycles with equity recorded yet.")
    for c in st.recent_cycles(cycles):
        print(
            f"\n=== Cycle {c['id']} {c['started_at'][:16]} [{c['mode']}"
            f"{' dry-run' if c['dry_run'] else ''}] status={c['status']}"
            + (f" error={c['error']}" if c["error"] else "")
        )
        if c["market_view"]:
            print(f"  View: {c['market_view']}")
        for d in st.decisions_for(c["id"]):
            line = (
                f"  {d['action']:<4} {d['symbol']:<6} conf={d['confidence']:.2f} -> {d['verdict']}"
            )
            if d["qty"]:
                line += f" qty={d['qty']:g}"
            if d["reason"]:
                line += f" ({d['reason']})"
            print(line)
            if d["action"] != "HOLD":
                print(f"         thesis: {d['thesis']}")
        for o in st.orders_for(c["id"]):
            print(
                f"  ORDER {o['side']} {o['symbol']} x{o['qty']:g} -> {o['status']}"
                + (f" {o['broker_order_id']}" if o["broker_order_id"] else "")
                + (f" error={o['error']}" if o["error"] else "")
            )
        if c["usage_json"]:
            u = json.loads(c["usage_json"])
            print(
                f"  tokens: in={u.get('input_tokens')} out={u.get('output_tokens')} "
                f"cache_read={u.get('cache_read_input_tokens')}"
            )
    return 0


def cmd_backtest(settings: Settings, a: argparse.Namespace) -> int:
    import pandas as pd

    from .backtest.data import load_alpaca, load_csv_dir
    from .backtest.engine import BacktestParams, format_summary, run_backtest, save_result
    from .backtest.strategies import BudgetExceeded, SmaTrendDecider

    app = settings.app
    symbols = [s.upper() for s in (a.symbols or app.watchlist)]
    start, end = pd.Timestamp(a.start), pd.Timestamp(a.end)
    if end <= start:
        print("--end must be after --start", file=sys.stderr)
        return 2
    load_syms = sorted(set(symbols) | ({a.benchmark.upper()} if a.benchmark else set()))
    if a.csv_dir:
        data = load_csv_dir(a.csv_dir, load_syms)
    else:
        sec = settings.secrets
        if not sec.alpaca_api_key:
            print("Set ALPACA_API_KEY/SECRET (or use --csv-dir).", file=sys.stderr)
            return 2
        data = load_alpaca(
            sec.alpaca_api_key,
            sec.alpaca_secret_key,
            load_syms,
            start,
            end,
            warmup_days=app.data.bar_days,
            feed=a.feed,
            with_news=a.strategy == "claude" and not a.no_news and not a.anonymize,
        )

    if a.strategy == "claude":
        from .analyst import ClaudeAnalyst
        from .backtest.strategies import ClaudeDecider, ResponseCache

        days = len(data.calendar(start, end))
        est = -(-max(days - 1, 0) // a.every)
        log.info(
            "Up to %d decision days -> up to %d Claude calls (cached ones are free); "
            "cap --max-calls=%d",
            est,
            est,
            a.max_calls,
        )
        decider = ClaudeDecider(ClaudeAnalyst(app.analyst), ResponseCache(a.cache_db), a.max_calls)
    else:
        decider = SmaTrendDecider()

    params = BacktestParams(
        start=start,
        end=end,
        symbols=symbols,
        initial_cash=a.cash,
        every_n_days=a.every,
        slippage_bps=a.slippage_bps,
        anonymize=a.anonymize,
        use_news=not a.no_news,
        benchmark=a.benchmark or None,
    )
    try:
        result = run_backtest(data, decider, app, params)
    except (ValueError, BudgetExceeded) as e:
        print(f"Backtest failed: {e}", file=sys.stderr)
        return 1
    out = save_result(result, a.out)
    print(format_summary(result))
    print(f"\nResults written to {out}/")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="trading-bot", description=__doc__)
    p.add_argument("--config", default="config.yaml")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run-once", help="run a single trading cycle")
    r.add_argument("--dry-run", action="store_true", help="log orders instead of sending them")
    r.add_argument("--force", action="store_true", help="run even if the market is closed")
    s = sub.add_parser("schedule", help="run cycles on the configured schedule")
    s.add_argument("--dry-run", action="store_true")
    rep = sub.add_parser("report", help="print equity and recent decisions")
    rep.add_argument("-n", "--cycles", type=int, default=5)
    b = sub.add_parser("backtest", help="replay history through a strategy")
    b.add_argument("--start", required=True, help="YYYY-MM-DD")
    b.add_argument("--end", required=True, help="YYYY-MM-DD")
    b.add_argument(
        "--strategy",
        choices=["claude", "sma"],
        default="sma",
        help="claude = the live analyst (paid API calls); sma = free baseline",
    )
    b.add_argument("--symbols", nargs="+", help="default: config watchlist")
    b.add_argument("--benchmark", default="SPY", help="buy-and-hold comparison ('' for basket)")
    b.add_argument("--every", type=int, default=1, help="decide every N trading days")
    b.add_argument("--cash", type=float, default=100_000.0)
    b.add_argument("--slippage-bps", type=float, default=5.0)
    b.add_argument(
        "--anonymize",
        action="store_true",
        help="hide tickers/dates/news from the model to limit hindsight",
    )
    b.add_argument("--no-news", action="store_true")
    b.add_argument(
        "--max-calls", type=int, default=50, help="hard cap on paid Claude calls this run"
    )
    b.add_argument("--csv-dir", help="load bars from SYMBOL.csv files instead of Alpaca")
    b.add_argument("--feed", choices=["sip", "iex"], default="sip")
    b.add_argument("--cache-db", default="data/backtest_cache.db")
    b.add_argument("--out", default="data/backtests")
    args = p.parse_args(argv)

    settings = load_settings(args.config)
    setup_logging(settings.app.storage.log_path, args.verbose)
    if args.cmd == "run-once":
        return build_and_run(settings, args.dry_run, args.force)
    if args.cmd == "schedule":
        return cmd_schedule(settings, args.dry_run)
    if args.cmd == "backtest":
        return cmd_backtest(settings, args)
    return cmd_report(settings, args.cycles)


if __name__ == "__main__":
    sys.exit(main())
