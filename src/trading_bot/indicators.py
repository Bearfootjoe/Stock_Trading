"""Technical indicators as pure pandas functions."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def sma(close: pd.Series, window: int) -> pd.Series:
    return close.rolling(window).mean()


def ema(close: pd.Series, span: int) -> pd.Series:
    return close.ewm(span=span, adjust=False).mean()


def _wilder(values: pd.Series, period: int) -> pd.Series:
    """Wilder smoothing: seed with the SMA of the first `period` values, then
    avg = (prev * (period - 1) + x) / period."""
    out = pd.Series(np.nan, index=values.index)
    v = values.to_numpy(dtype=float)
    valid = np.flatnonzero(~np.isnan(v))
    if len(valid) < period:
        return out
    first = valid[0]
    seed_end = first + period
    avg = v[first:seed_end].mean()
    res = np.full(len(v), np.nan)
    res[seed_end - 1] = avg
    for i in range(seed_end, len(v)):
        avg = (avg * (period - 1) + v[i]) / period
        res[i] = avg
    out[:] = res
    return out


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Wilder's RSI (matches the classic StockCharts worked example)."""
    delta = close.diff()
    avg_gain = _wilder(delta.clip(lower=0), period)
    avg_loss = _wilder(-delta.clip(upper=0), period)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = 100 - 100 / (1 + avg_gain / avg_loss)
    out = out.where(avg_loss != 0, 100.0)  # no losses -> 100
    return out.where(avg_gain.notna())


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    line = ema(close, fast) - ema(close, slow)
    sig = line.ewm(span=signal, adjust=False).mean()
    return pd.DataFrame({"macd": line, "signal": sig, "hist": line - sig})


def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(
        axis=1
    )
    return _wilder(tr, period)


def volume_zscore(volume: pd.Series, window: int = 20) -> pd.Series:
    mean = volume.rolling(window).mean()
    std = volume.rolling(window).std()
    return (volume - mean) / std


def _r(x: float | None, nd: int = 2) -> float | None:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return None
    return round(float(x), nd)


def summarize(bars: pd.DataFrame) -> dict:
    """Compact indicator summary for the latest bar.

    `bars` needs columns open, high, low, close, volume, oldest first.
    """
    close = bars["close"]
    last = float(close.iloc[-1])
    m = macd(close).iloc[-1]

    def pct_change(n: int) -> float | None:
        if len(close) <= n:
            return None
        return _r((last / float(close.iloc[-1 - n]) - 1) * 100)

    sma20, sma50, sma100 = (sma(close, w).iloc[-1] for w in (20, 50, 100))
    atr14 = atr(bars["high"], bars["low"], close).iloc[-1]
    return {
        "price": _r(last),
        "change_1d_pct": pct_change(1),
        "change_5d_pct": pct_change(5),
        "change_20d_pct": pct_change(20),
        "sma20": _r(sma20),
        "sma50": _r(sma50),
        "sma100": _r(sma100),
        "rsi14": _r(rsi(close).iloc[-1], 1),
        "macd": _r(m["macd"], 3),
        "macd_signal": _r(m["signal"], 3),
        "macd_hist": _r(m["hist"], 3),
        "atr14": _r(atr14),
        "atr14_pct": _r(atr14 / last * 100) if _r(atr14) is not None else None,
        "volume_z20": _r(volume_zscore(bars["volume"]).iloc[-1]),
        "period_high": _r(bars["high"].max()),
        "period_low": _r(bars["low"].min()),
    }
