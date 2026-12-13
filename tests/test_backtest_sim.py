import pandas as pd
import pytest

from trading_bot.backtest.sim import PendingOrder, Simulator

D1, D2, D3 = pd.Timestamp("2026-03-02"), pd.Timestamp("2026-03-03"), pd.Timestamp("2026-03-04")


def bar(o, h, l, c):  # noqa: E741
    return pd.Series({"open": o, "high": h, "low": l, "close": c, "volume": 1e6})


def sim_with_position(stop=0.05, tp=0.10, slippage=0.0):
    s = Simulator(cash=10_000, slippage_bps=slippage)
    s.submit(PendingOrder("AAA", "buy", 10, stop, tp))
    s.fill_pending(D1, {"AAA": bar(100, 101, 99, 100)})
    return s


def test_buy_fills_at_open_with_slippage_and_brackets_from_fill():
    s = Simulator(cash=10_000, slippage_bps=10)
    s.submit(PendingOrder("AAA", "buy", 10, 0.05, 0.10))
    s.fill_pending(D1, {"AAA": bar(100, 102, 99, 101)})
    pos = s.positions["AAA"]
    assert pos.avg_price == pytest.approx(100.1)
    assert pos.stop_price == pytest.approx(100.1 * 0.95)
    assert pos.take_profit_price == pytest.approx(100.1 * 1.10)
    assert s.cash == pytest.approx(10_000 - 1001)


def test_buy_limited_by_cash():
    s = Simulator(cash=550, slippage_bps=0)
    s.submit(PendingOrder("AAA", "buy", 10, 0.05, 0.1))
    s.fill_pending(D1, {"AAA": bar(100, 100, 100, 100)})
    assert s.positions["AAA"].qty == 5


def test_stop_hit_intraday_fills_at_stop():
    s = sim_with_position()
    s.process_brackets(D2, {"AAA": bar(99, 100, 94, 96)})
    [t] = s.trades
    assert t.exit_reason == "stop" and t.exit_price == pytest.approx(95.0)
    assert "AAA" not in s.positions


def test_gap_down_through_stop_fills_at_open():
    s = sim_with_position()
    s.process_brackets(D2, {"AAA": bar(90, 92, 88, 91)})
    assert s.trades[0].exit_price == pytest.approx(90.0)


def test_target_and_gap_up():
    s = sim_with_position()
    s.process_brackets(D2, {"AAA": bar(105, 112, 104, 108)})
    assert s.trades[0].exit_reason == "target" and s.trades[0].exit_price == pytest.approx(110)
    s = sim_with_position()
    s.process_brackets(D2, {"AAA": bar(115, 118, 114, 116)})
    assert s.trades[0].exit_price == pytest.approx(115)


def test_stop_wins_when_both_touched():
    s = sim_with_position()
    s.process_brackets(D2, {"AAA": bar(100, 115, 90, 100)})
    assert s.trades[0].exit_reason == "stop"


def test_partial_sell_and_equity():
    s = sim_with_position()
    s.submit(PendingOrder("AAA", "sell", 4))
    s.fill_pending(D2, {"AAA": bar(102, 103, 101, 102)})
    assert s.positions["AAA"].qty == 6
    assert s.trades[0].qty == 4 and s.trades[0].pnl == pytest.approx(8.0)
    assert s.mark({"AAA": bar(102, 103, 101, 103)}) == pytest.approx(s.cash + 6 * 103)


def test_order_carried_over_when_symbol_has_no_bar():
    s = Simulator(cash=10_000, slippage_bps=0)
    s.submit(PendingOrder("AAA", "buy", 1, 0.05, 0.1))
    s.fill_pending(D1, {})
    assert s.pending and not s.positions
    s.fill_pending(D2, {"AAA": bar(50, 50, 50, 50)})
    assert s.positions["AAA"].qty == 1


def test_close_all_records_end_trades():
    s = sim_with_position()
    s.mark({"AAA": bar(100, 100, 100, 104)})
    s.close_all(D3)
    assert s.trades[0].exit_reason == "end" and s.trades[0].exit_price == 104
