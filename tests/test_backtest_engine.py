import json
from datetime import datetime

import pandas as pd
import pytest
from conftest import make_bars

from trading_bot.analyst import AnalystResult
from trading_bot.backtest.data import HistoricalData, load_csv_dir
from trading_bot.backtest.engine import (
    BacktestParams,
    format_summary,
    run_backtest,
    save_result,
)
from trading_bot.backtest.strategies import (
    ClaudeDecider,
    ResponseCache,
    SmaTrendDecider,
)
from trading_bot.config import AnalystConfig, AppConfig
from trading_bot.market_data import Headline
from trading_bot.models import Action, AnalystResponse, TradeDecision

CFG = AppConfig(watchlist=["AAA", "BBB"])


def dataset(n=160, with_news=True):
    bars = {}
    for i, sym in enumerate(["AAA", "BBB", "SPY"]):
        df = make_bars(n=n, start=50 + 50 * i, seed=i)
        df.index = pd.date_range("2026-01-05", periods=n, freq="B")  # tz-naive dates
        bars[sym] = df
    news = {}
    if with_news:
        d = bars["AAA"].index[130]
        news["AAA"] = [
            (datetime(d.year, d.month, d.day, 14, 0), Headline("t", "wire", "same-day", "")),
            (datetime(d.year, d.month, d.day, 22, 0), Headline("t", "wire", "after-close", "")),
            ((d + pd.Timedelta(days=1)).to_pydatetime(), Headline("t", "wire", "tomorrow", "")),
        ]
    return HistoricalData(bars=bars, news=news)


def params(data, **kw):
    idx = data.bars["AAA"].index
    base = dict(start=idx[120], end=idx[-1], symbols=["AAA", "BBB"], slippage_bps=0)
    base.update(kw)
    return BacktestParams(**base)


def dec(sym, action, size=0.1):
    buy = action == Action.BUY
    return TradeDecision(
        symbol=sym,
        action=action,
        confidence=0.9,
        size_pct=size,
        stop_loss_pct=0.05 if buy else None,
        take_profit_pct=0.5 if buy else None,
        thesis="x",
        risks="y",
    )


class Spy:
    """Records every snapshot; buys AAA once on the first call."""

    name = "spy"

    def __init__(self, first=None):
        self.snaps = []
        self.first = first if first is not None else [dec("AAA", Action.BUY)]

    def analyze(self, snap):
        self.snaps.append(snap)
        decisions = self.first if len(self.snaps) == 1 else []
        return AnalystResult(AnalystResponse(market_view="", decisions=decisions), "end_turn", None)


def test_no_lookahead_in_prices_or_news():
    data = dataset()
    spy = Spy(first=[])
    p = params(data)
    run_backtest(data, spy, CFG, p)
    cal = data.calendar(p.start, p.end)
    assert len(spy.snaps) == len(cal) - 1  # no decision on the final day
    for day, snap in zip(cal, spy.snaps, strict=False):
        assert snap["as_of"].startswith(str(day.date()))
        for sym in ("AAA", "BBB"):
            close = data.bars[sym].loc[day, "close"]
            assert snap["symbols"][sym]["indicators"]["price"] == round(close, 2)
    news_day = data.bars["AAA"].index[130]
    snap = spy.snaps[cal.index(news_day)]
    headlines = [n["headline"] for n in snap["symbols"]["AAA"]["news"]]
    assert headlines == ["same-day"]


def test_orders_fill_next_open_and_bracket_applies():
    data = dataset()
    p = params(data)
    res = run_backtest(data, Spy(), CFG, p)
    cal = data.calendar(p.start, p.end)
    buy = res.fills[0]
    assert buy.side == "buy" and buy.date == cal[1]
    assert buy.price == pytest.approx(data.bars["AAA"].loc[cal[1], "open"])
    assert buy.qty == int(10_000 // data.bars["AAA"].loc[cal[0], "close"])
    assert res.trades  # closed by stop/target or at the end
    assert res.equity.index[0] == cal[0] and len(res.equity) == len(cal)


def test_every_n_days():
    data = dataset()
    spy = Spy(first=[])
    p = params(data, every_n_days=5)
    run_backtest(data, spy, CFG, p)
    n = len(data.calendar(p.start, p.end))
    assert len(spy.snaps) == len(range(0, n - 1, 5))


def test_anonymized_snapshots_hide_identity_and_map_back():
    data = dataset()
    spy = Spy(first=[dec("ASSET_1", Action.BUY)])
    res = run_backtest(data, spy, CFG, params(data, anonymize=True))
    first = spy.snaps[0]
    assert set(first["symbols"]) == {"ASSET_1", "ASSET_2"}
    assert first["as_of"] == "day 1"
    assert first["symbols"]["ASSET_1"]["indicators"]["price"] == pytest.approx(100, abs=0.01)
    blob = json.dumps(spy.snaps)
    assert "AAA" not in blob and "BBB" not in blob and "2026" not in blob
    assert all(not e["news"] for s in spy.snaps for e in s["symbols"].values())
    assert res.fills[0].symbol == "AAA"  # ASSET_1 == AAA (sorted)


class FakeAnalyst:
    def __init__(self):
        self.cfg = AnalystConfig()
        self.calls = 0

    def analyze(self, snap):
        self.calls += 1
        return AnalystResult(
            AnalystResponse(market_view="v", decisions=[]),
            "end_turn",
            "claude-opus-5-5",
            usage={"input_tokens": 100, "output_tokens": 10},
        )


def test_budget_and_cache():
    data = dataset()
    p = params(data, every_n_days=10)
    cache = ResponseCache(":memory:")
    fa = FakeAnalyst()
    res = run_backtest(data, ClaudeDecider(fa, cache, max_calls=2), CFG, p)
    assert res.stopped_early and fa.calls == 2
    assert "STOPPED EARLY" in format_summary(res)

    fa2 = FakeAnalyst()
    full = run_backtest(data, ClaudeDecider(fa2, cache, max_calls=100), CFG, p)
    assert full.stopped_early is None
    first_calls = fa2.calls
    assert first_calls == full.stats["decision_days"] - 2  # first 2 days were cached
    fa3 = FakeAnalyst()
    again = run_backtest(data, ClaudeDecider(fa3, cache, max_calls=0), CFG, p)
    assert fa3.calls == 0 and again.stopped_early is None
    assert again.decider_info["cache_hits"] == full.stats["decision_days"]


def test_sma_end_to_end_saves_outputs(tmp_path):
    data = dataset(with_news=False)
    res = run_backtest(data, SmaTrendDecider(), CFG, params(data, slippage_bps=5))
    assert res.stats["trades"]["trades"] > 0
    assert res.stats["benchmark"]["total_return_pct"] == pytest.approx(
        (data.bars["SPY"]["close"].iloc[-1] / data.bars["SPY"]["close"].iloc[120] - 1) * 100,
        abs=0.01,
    )
    out = save_result(res, tmp_path)
    for f in ("summary.json", "equity.csv", "trades.csv", "fills.csv", "decisions.csv"):
        assert (out / f).exists()
    summary = json.loads((out / "summary.json").read_text())
    assert summary["strategy"] == "sma-trend"
    text = format_summary(res)
    assert "Sharpe" in text and "Caution" not in text


def test_claude_summary_warns_about_hindsight():
    data = dataset()
    res = run_backtest(
        data,
        ClaudeDecider(FakeAnalyst(), ResponseCache(":memory:"), 500),
        CFG,
        params(data, every_n_days=20),
    )
    assert "Caution" in format_summary(res)


def test_csv_loader(tmp_path):
    df = make_bars(n=50)
    df.index = df.index.tz_localize(None)
    df.index.name = "date"
    df.to_csv(tmp_path / "AAA.csv")
    data = load_csv_dir(tmp_path, ["AAA", "MISSING"])
    assert list(data.bars) == ["AAA"] and len(data.bars["AAA"]) == 50
