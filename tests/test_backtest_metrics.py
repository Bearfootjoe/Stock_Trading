import pandas as pd
import pytest

from trading_bot.backtest import metrics
from trading_bot.backtest.sim import Trade

T = pd.Timestamp


def test_max_drawdown():
    eq = pd.Series([100, 120, 90, 130, 117])
    assert metrics.max_drawdown(eq) == pytest.approx(-0.25)


def test_series_stats_steady_growth():
    eq = pd.Series([100 * 1.001**i for i in range(253)])
    s = metrics.series_stats(eq)
    assert s["total_return_pct"] == pytest.approx((1.001**252 - 1) * 100, abs=0.01)
    assert s["cagr_pct"] == pytest.approx(s["total_return_pct"], abs=0.01)
    assert s["max_drawdown_pct"] == 0.0


def test_trade_stats():
    trades = [
        Trade("A", T("2026-01-01"), T("2026-01-11"), 10, 100, 110, "target"),
        Trade("B", T("2026-01-01"), T("2026-01-06"), 10, 100, 95, "stop"),
        Trade("C", T("2026-01-01"), T("2026-01-04"), 5, 100, 104, "signal"),
    ]
    s = metrics.trade_stats(trades)
    assert s["trades"] == 3
    assert s["win_rate_pct"] == pytest.approx(66.7)
    assert s["profit_factor"] == pytest.approx((100 + 20) / 50)
    assert s["total_pnl"] == pytest.approx(70)
    assert s["exits"] == {"target": 1, "stop": 1, "signal": 1}
    assert metrics.trade_stats([]) == {"trades": 0}
