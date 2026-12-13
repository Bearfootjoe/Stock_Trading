import numpy as np
import pandas as pd
import pytest

from trading_bot import indicators as ind


def test_sma_and_ema_basic():
    s = pd.Series([1.0, 2, 3, 4, 5])
    assert ind.sma(s, 3).tolist()[2:] == [2.0, 3.0, 4.0]
    e = ind.ema(s, 3)  # alpha = 0.5
    assert e.iloc[1] == pytest.approx(1.5)
    assert e.iloc[2] == pytest.approx(2.25)


def test_rsi_extremes_and_bounds():
    up = pd.Series(np.arange(1, 40, dtype=float))
    assert ind.rsi(up).iloc[-1] == pytest.approx(100.0)
    down = pd.Series(np.arange(40, 1, -1, dtype=float))
    assert ind.rsi(down).iloc[-1] == pytest.approx(0.0)
    alt = pd.Series([10.0, 11] * 20)
    r = ind.rsi(alt).dropna()
    assert ((r >= 0) & (r <= 100)).all()
    assert 40 < r.iloc[-1] < 60


def test_rsi_wilder_known_value():
    # Classic Wilder example (first 15 closes). Exact math gives 70.46; StockCharts
    # shows 70.53 because it rounds the intermediate averages.
    closes = pd.Series(
        [
            44.34,
            44.09,
            44.15,
            43.61,
            44.33,
            44.83,
            45.10,
            45.42,
            45.84,
            46.08,
            45.89,
            46.03,
            45.61,
            46.28,
            46.28,
        ]
    )
    assert ind.rsi(closes).iloc[-1] == pytest.approx(70.46, abs=0.01)
    assert ind.rsi(closes).iloc[:-1].isna().all()


def test_macd_constant_series_is_zero():
    m = ind.macd(pd.Series([50.0] * 60))
    assert m.abs().max().max() == pytest.approx(0.0)


def test_atr_constant_range():
    n = 30
    high = pd.Series([11.0] * n)
    low = pd.Series([9.0] * n)
    close = pd.Series([10.0] * n)
    assert ind.atr(high, low, close).iloc[-1] == pytest.approx(2.0)


def test_summarize_keys_and_types(bars):
    s = ind.summarize(bars)
    for k in (
        "price",
        "sma20",
        "sma50",
        "sma100",
        "rsi14",
        "macd_hist",
        "atr14_pct",
        "volume_z20",
        "change_20d_pct",
    ):
        assert k in s and isinstance(s[k], float), k
    assert s["price"] == round(float(bars["close"].iloc[-1]), 2)


def test_summarize_short_history_gives_none():
    from conftest import make_bars

    s = ind.summarize(make_bars(n=40))
    assert s["sma50"] is None and s["sma100"] is None
