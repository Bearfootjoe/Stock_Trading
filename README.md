# AI Stock Trading Bot

A scheduled trading bot that uses **Claude as the analyst** and an **Alpaca paper account** as the broker.

Each cycle:

1. Checks the market is open (Alpaca clock).
2. Loads the account and positions, daily bars and recent news for every watchlist symbol, plus anything already held.
3. Computes indicators (SMA 20/50/100, RSI, MACD, ATR, volume z-score) and builds a compact JSON snapshot.
4. Asks Claude for a **BUY / SELL / HOLD** decision per symbol. Each decision has a confidence, a size, a stop and a target, plus the reasoning and the risks. The reply is schema-validated with Pydantic.
5. Runs every proposal through a **rule-based risk engine**. It can only shrink or veto a trade, never grow it.
6. Submits approved trades. Buys are **bracket orders**, each with a stop-loss and a take-profit.
7. Records the snapshot, Claude's reasoning, every risk verdict and every order in SQLite (`data/trading.db`) and `logs/bot.log`.

Claude never places orders itself. It returns data, and plain code checks it and acts on it.

> **Disclaimer:** this is experimental software, not financial advice. LLM trading decisions can be wrong in confident-sounding ways. Run it on paper for a long time before you consider real money.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env      # then fill in your keys
```

- **Alpaca:** create a free account at alpaca.markets, open the **Paper Trading** dashboard and generate an API key and secret. Put them in `.env`. The free IEX data feed is used by default.
- **Claude:** run `ant auth login` (a browser sign-in with a Claude Console account; the SDK picks it up automatically). Alternatively, set `ANTHROPIC_API_KEY` in `.env`.

## Usage

```bash
trading-bot run-once --dry-run          # full cycle, logs orders instead of sending them
trading-bot run-once --dry-run --force  # same, even when the market is closed
trading-bot run-once                    # real paper orders (market must be open)
trading-bot schedule                    # runs weekdays at the times in config.yaml
trading-bot report -n 5                 # equity change, drawdown, recent decisions & reasons
```

To use cron instead of `schedule`, run `run-once` at the times you want. It exits straight away when the market is closed.

## Configuration (`config.yaml`)

| Section | What it controls |
|---|---|
| `watchlist` | Symbols Claude may buy. Held symbols are always analysed and can be sold. |
| `schedule` | Times (exchange timezone) for `trading-bot schedule`. |
| `data` | Bars of history, headlines per symbol, news lookback. |
| `analyst` | Claude model (`claude-opus-5-5`), effort, max tokens. |
| `risk` | Position size cap, total exposure cap, max open positions, minimum confidence, max stop width, default stop and target, daily loss circuit breaker, per-symbol cooldown. |
| `storage` | SQLite and log paths. |

### Risk rules (in `src/trading_bot/risk.py`)

- Sells are evaluated first, so they free up capital and position slots.
- The symbol must be on the watchlist or already held. One decision per symbol per cycle.
- Confidence must be at least `min_confidence`.
- Buys are blocked for the rest of the day once equity is down `daily_loss_limit_pct` from the previous close. Sells stay allowed.
- A per-symbol cooldown applies after any submitted order.
- A stop-loss is required and capped at `max_stop_loss_pct`. If Claude omits one, the default is used.
- Size = min(Claude's request, `max_position_pct`, remaining total exposure, buying power), rounded down to whole shares.
- No shorting and no options.

## Backtesting

`trading-bot backtest` replays history day by day through the **same snapshot builder and risk engine** the live bot uses.

```bash
# Free rule-based baseline (SMA trend), real Alpaca data, no Claude calls
trading-bot backtest --start 2025-01-01 --end 2025-12-31 --strategy sma

# The live Claude analyst, deciding once a week, capped at 60 paid calls
trading-bot backtest --start 2025-01-01 --end 2025-12-31 --strategy claude --every 5 --max-calls 60

# Same, with tickers/dates/news hidden from the model (see "hindsight" below)
trading-bot backtest --start 2025-01-01 --end 2025-12-31 --strategy claude --every 5 --anonymize

# Offline: bars from SYMBOL.csv files (columns date,open,high,low,close,volume)
trading-bot backtest --start 2025-01-01 --end 2025-12-31 --csv-dir path/to/csvs
```

**How a day is simulated:** yesterday's orders fill at today's **open** (plus `--slippage-bps`). Then stop-loss and take-profit levels are checked against today's high and low. A gap through a level fills at the open, and if both levels are touched on the same day the **stop is assumed to hit first**. The portfolio is then marked at the close. On decision days, a snapshot is built from data **up to today's close only**: indicators from past bars, and news published before 20:00 UTC. It goes to the strategy, and approved orders are queued for the next open. The risk rules are the same as live: sizing, exposure caps, daily loss breaker, cooldowns.

**Output:** a summary in the terminal, plus `data/backtests/<run>/` containing `summary.json`, `equity.csv` (with the benchmark), `trades.csv`, `fills.csv` and `decisions.csv`. The decisions file includes Claude's reasoning and each risk verdict. Metrics: total return, CAGR, volatility, Sharpe, Sortino, max drawdown (all against buy-and-hold `--benchmark`, SPY by default), plus trade count, win rate, average win and loss, profit factor, holding time, exit reasons and exposure.

**Cost control:** every Claude response is cached in `data/backtest_cache.db`, keyed by model, effort, prompt and the exact snapshot, so re-running the same backtest costs nothing. `--max-calls` (default 50) is a hard cap on *paid* calls. When it's hit, the run stops and reports partial results. Market data is cached in `data/cache/`. `--every N` decides every N trading days, which divides the number of calls by N.

**Hindsight bias:** Claude may remember how real stocks moved during periods before its training cutoff. A backtest on real tickers and dates can therefore look much better than live trading would. The report warns about this. `--anonymize` hides identity: tickers become `ASSET_n`, dates become day numbers, each symbol's prices are rescaled so the first close is 100, and news is dropped (headlines name companies). That makes it a fairer test of how Claude reads the indicators, at the cost of losing news. The most trustworthy evidence is a period after the model's training cutoff, or forward paper trading.

**Other limits:** decisions use each day's full bar, while the live bot runs intraday. There are no commissions, no partial fills, no dividends or borrowing. When you add to a position, the newest stop and target apply to the whole position.

## Safety

- **Paper by default.** Live trading needs **both** `TRADING_MODE=live` in `.env` **and** `allow_live: true` in `config.yaml`. With only one of them set, the bot refuses to start.
- `--dry-run` sends nothing.
- If Claude declines, gets cut off, or returns something that fails validation, that cycle makes no trades.
- Order IDs are derived from the cycle timestamp, so Alpaca rejects accidental duplicates.
- One failed order doesn't stop the rest. Every outcome is recorded.

## Project layout

```
src/trading_bot/
  config.py       settings (.env + config.yaml), live-trading guard
  broker.py       Alpaca trading wrapper
  market_data.py  Alpaca bars + news
  indicators.py   technical indicators (pure pandas)
  snapshot.py     snapshot JSON sent to Claude
  analyst.py      Claude call + structured output
  models.py       TradeDecision, verdicts, account/position types
  risk.py         risk engine
  executor.py     order submission / dry run
  storage.py      SQLite persistence
  cycle.py        one end-to-end cycle
  main.py         CLI
  backtest/
    data.py       historical bars + news (Alpaca with disk cache, or CSV)
    sim.py        portfolio simulator: next-open fills, bracket exits, slippage
    strategies.py Claude decider (cache + call cap) and SMA-trend baseline
    anonymize.py  hides tickers/dates/news from the model
    engine.py     day-by-day loop, outputs, summary
    metrics.py    return/risk/trade statistics
tests/            unit + end-to-end tests with fake broker / data / Claude
```

## Tests

```bash
pytest
ruff check .
```

The tests need no network or keys. The analyst tests run the real Anthropic SDK against a mocked HTTP transport.

## Possible next steps

Charts of backtest results, web dashboard, a checklist for moving to live trading, a model/effort cost comparison, richer data (fundamentals, earnings calendar).
