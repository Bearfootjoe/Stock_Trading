from datetime import UTC, datetime, timedelta

import pytest

from trading_bot.config import RiskConfig
from trading_bot.models import Account, Action, Approved, Position, Rejected, TradeDecision
from trading_bot.risk import RiskEngine

NOW = datetime(2026, 12, 14, 15, 0, tzinfo=UTC)
WATCH = ["AAPL", "MSFT", "NVDA"]
PRICES = {"AAPL": 200.0, "MSFT": 400.0, "NVDA": 100.0}


def acct(equity=100_000.0, last=100_000.0, bp=100_000.0):
    return Account(equity=equity, last_equity=last, buying_power=bp, cash=bp)


def buy(sym="AAPL", conf=0.8, size=0.10, stop=0.05, tp=0.10):
    return TradeDecision(
        symbol=sym,
        action=Action.BUY,
        confidence=conf,
        size_pct=size,
        stop_loss_pct=stop,
        take_profit_pct=tp,
        thesis="t",
        risks="r",
    )


def sell(sym="AAPL", conf=0.8, size=1.0):
    return TradeDecision(
        symbol=sym, action=Action.SELL, confidence=conf, size_pct=size, thesis="t", risks="r"
    )


def pos(sym="AAPL", qty=10.0, price=200.0):
    return Position(sym, qty, price, price, qty * price, 0.0)


def run(decisions, account=None, positions=(), last_trade=None, cfg=None):
    eng = RiskEngine(cfg or RiskConfig(), WATCH)
    return eng.evaluate_all(
        decisions, account or acct(), list(positions), PRICES, last_trade or {}, NOW
    )


def test_buy_sized_to_max_position_and_brackets():
    [v] = run([buy(size=0.5)])  # asks for 50%, capped at 10%
    assert isinstance(v, Approved)
    assert v.qty == 50  # 10_000 / 200
    assert v.stop_loss_price == pytest.approx(190.0)
    assert v.take_profit_price == pytest.approx(220.0)


def test_low_confidence_rejected():
    [v] = run([buy(conf=0.5)])
    assert isinstance(v, Rejected) and "confidence" in v.reason


def test_unknown_symbol_rejected():
    [v] = run([buy(sym="TSLA")])
    assert isinstance(v, Rejected) and "watchlist" in v.reason


def test_wide_stop_rejected_and_missing_stop_uses_default():
    [v] = run([buy(stop=0.20)])
    assert isinstance(v, Rejected) and "stop-loss" in v.reason
    [v] = run([buy(stop=None)])
    assert isinstance(v, Approved)
    assert v.stop_loss_price == pytest.approx(190.0)  # default 5%


def test_daily_loss_breaker_blocks_buys_not_sells():
    a = acct(equity=96_000, last=100_000)
    verdicts = run([buy(sym="MSFT"), sell()], account=a, positions=[pos()])
    by_sym = {v.decision.symbol: v for v in verdicts}
    assert isinstance(by_sym["MSFT"], Rejected) and "daily loss" in by_sym["MSFT"].reason
    assert isinstance(by_sym["AAPL"], Approved)


def test_cooldown():
    [v] = run([buy()], last_trade={"AAPL": NOW - timedelta(minutes=30)})
    assert isinstance(v, Rejected) and "cooldown" in v.reason
    [v] = run([buy()], last_trade={"AAPL": NOW - timedelta(hours=5)})
    assert isinstance(v, Approved)


def test_existing_position_counts_toward_cap():
    [v] = run([buy(size=0.10)], positions=[pos(qty=30)])  # 6k held of 10k cap
    assert isinstance(v, Approved) and v.qty == 20


def test_total_exposure_limit_across_cycle():
    cfg = RiskConfig(max_position_pct=0.10, max_total_exposure_pct=0.15)
    verdicts = run([buy("AAPL"), buy("MSFT"), buy("NVDA")], cfg=cfg)
    assert isinstance(verdicts[0], Approved) and verdicts[0].qty == 50  # 10k
    assert isinstance(verdicts[1], Approved) and verdicts[1].qty == 12  # 5k left -> 12 @400
    assert isinstance(verdicts[2], Approved) and verdicts[2].qty == 2  # 200 left -> 2 @100
    verdicts = run(
        [buy("AAPL"), buy("MSFT"), buy("NVDA")],
        cfg=RiskConfig(max_position_pct=0.10, max_total_exposure_pct=0.10),
    )
    assert isinstance(verdicts[1], Rejected) and isinstance(verdicts[2], Rejected)


def test_max_open_positions():
    cfg = RiskConfig(max_open_positions=1)
    [v] = run([buy("MSFT")], positions=[pos()], cfg=cfg)
    assert isinstance(v, Rejected) and "max open positions" in v.reason


def test_buying_power_limits_size():
    [v] = run([buy()], account=acct(bp=1_000))
    assert isinstance(v, Approved) and v.qty == 5


def test_sell_requires_position_and_partial_rounds_down():
    [v] = run([sell()])
    assert isinstance(v, Rejected)
    [v] = run([sell(size=0.5)], positions=[pos(qty=7)])
    assert isinstance(v, Approved) and v.qty == 3
    [v] = run([sell(size=1.0)], positions=[pos(qty=7.5)])
    assert isinstance(v, Approved) and v.qty == 7.5


def test_sells_processed_first_free_capacity():
    cfg = RiskConfig(max_open_positions=1)
    verdicts = run([buy("MSFT"), sell("AAPL")], positions=[pos()], cfg=cfg)
    assert all(isinstance(v, Approved) for v in verdicts)


def test_hold_ignored_and_duplicates_rejected():
    hold = TradeDecision(
        symbol="AAPL", action=Action.HOLD, confidence=0.9, size_pct=0, thesis="t", risks="r"
    )
    verdicts = run([hold, buy(), buy()])
    assert len(verdicts) == 2
    assert isinstance(verdicts[0], Approved)
    assert isinstance(verdicts[1], Rejected) and "duplicate" in verdicts[1].reason


def test_never_enlarges_request():
    [v] = run([buy(size=0.02)])
    assert isinstance(v, Approved) and v.qty == 10  # 2% of 100k / 200
