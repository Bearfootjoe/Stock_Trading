from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def make_bars(n: int = 120, start: float = 100.0, drift: float = 0.002, seed: int = 0):
    rng = np.random.default_rng(seed)
    close = start * np.cumprod(1 + drift + rng.normal(0, 0.01, n))
    high = close * (1 + np.abs(rng.normal(0, 0.005, n)))
    low = close * (1 - np.abs(rng.normal(0, 0.005, n)))
    open_ = np.r_[close[0], close[:-1]]
    volume = rng.integers(1_000_000, 2_000_000, n).astype(float)
    idx = pd.date_range("2026-06-01", periods=n, freq="B", tz="UTC")
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume}, index=idx
    )


@pytest.fixture
def bars():
    return make_bars()
