from datetime import UTC, datetime

from conftest import make_bars

from trading_bot.analyst import AnalystResult
from trading_bot.config import AppConfig
from trading_bot.cycle import run_cycle
from trading_bot.market_data import Headline
from trading_bot.models import Account, Action, AnalystResponse, Position, TradeDecision
from trading_bot.storage import Storage

NOW = datetime(2026, 12, 14, 15, 30, tzinfo=UTC)


class FakeBroker:
    paper = True

    def __init__(self, open_=True, positions=None, fail_symbol=None):
        self.open = open_
        self.positions = positions or []
        self.fail_symbol = fail_symbol
        self.buys, self.sells, self.cancelled = [], [], []

    def is_market_open(self):
        return self.open

    def get_account(self):
        return Account(equity=100_000, last_equity=99_000, buying_power=100_000, cash=100_000)

    def get_positions(self):
        return self.positions

    def cancel_open_orders(self, symbol):
        self.cancelled.append(symbol)
        return 2

    def submit_buy_bracket(self, symbol, qty, stop_price, take_profit_price, client_order_id):
        if symbol == self.fail_symbol:
            raise RuntimeError("insufficient buying power")
        self.buys.append((symbol, qty, stop_price, take_profit_price, client_order_id))
        return f"oid-{symbol}"

    def submit_sell(self, symbol, qty, client_order_id):
        self.sells.append((symbol, qty, client_order_id))
        return f"oid-{symbol}-s"


class FakeData:
    def daily_bars(self, symbols, days):
        return {s: make_bars(seed=i) for i, s in enumerate(symbols)}

    def news(self, symbol, limit, lookback_days):
        return [Headline("2026-12-13 10:00", "wire", f"{symbol} news", "")]


class FakeAnalyst:
    def __init__(self, decisions=None, fail=False):
        self.decisions = decisions or []
        self.fail = fail
        self.snapshots = []

    def analyze(self, snapshot):
        self.snapshots.append(snapshot)
        if self.fail:
            return AnalystResult(None, "refusal", "claude-opus-5-5", error="refusal")
        return AnalystResult(
            AnalystResponse(market_view="ok", decisions=self.decisions),
            "end_turn",
            "claude-opus-5-5",
            usage={"input_tokens": 1},
        )


def d(sym, action, conf=0.8, size=0.05):
    return TradeDecision(
        symbol=sym,
        action=action,
        confidence=conf,
        size_pct=size,
        stop_loss_pct=0.05 if action == Action.BUY else None,
        take_profit_pct=0.1 if action == Action.BUY else None,
        thesis=f"{sym} thesis",
        risks="r",
    )


CFG = AppConfig(watchlist=["AAPL", "MSFT", "NVDA"])


def test_full_cycle_places_only_approved_orders_and_persists():
    held = Position("TSLA", 5, 300, 310, 1550, 0.033)  # held but not on watchlist
    broker = FakeBroker(positions=[held])
    analyst = FakeAnalyst(
        [
            d("AAPL", Action.BUY),
            d("MSFT", Action.BUY, conf=0.3),  # rejected: confidence
            d("NVDA", Action.HOLD, size=0),
            d("TSLA", Action.SELL, size=1.0),  # exit of a held symbol is allowed
            d("ZZZZ", Action.BUY),  # rejected: unknown symbol
        ]
    )
    st = Storage(":memory:")
    out = run_cycle(CFG, broker, FakeData(), analyst, st, clock=lambda: NOW)

    assert out.status == "ok"
    assert [b[0] for b in broker.buys] == ["AAPL"]
    assert broker.buys[0][4].startswith("tb-20261214T1530-AAPL-buy")
    assert broker.sells == [("TSLA", 5, "tb-20261214T1530-TSLA-sell")]
    assert broker.cancelled == ["TSLA"]
    assert "TSLA" in analyst.snapshots[0]["symbols"]  # held symbols are analysed

    rows = {r["symbol"]: r for r in st.decisions_for(out.cycle_id)}
    assert rows["AAPL"]["verdict"] == "approved"
    assert rows["MSFT"]["verdict"] == "rejected"
    assert rows["NVDA"]["verdict"] == "hold"
    assert rows["ZZZZ"]["verdict"] == "rejected"
    assert len(st.orders_for(out.cycle_id)) == 2
    cyc = st.recent_cycles(1)[0]
    assert cyc["status"] == "ok" and cyc["equity"] == 100_000 and cyc["market_view"] == "ok"

    # Second run 10 minutes later: AAPL is in cooldown.
    later = NOW.replace(minute=40)
    broker2 = FakeBroker()
    out2 = run_cycle(
        CFG, broker2, FakeData(), FakeAnalyst([d("AAPL", Action.BUY)]), st, clock=lambda: later
    )
    assert broker2.buys == []
    assert "cooldown" in st.decisions_for(out2.cycle_id)[0]["reason"]


def test_dry_run_sends_nothing():
    broker = FakeBroker()
    st = Storage(":memory:")
    out = run_cycle(
        CFG,
        broker,
        FakeData(),
        FakeAnalyst([d("AAPL", Action.BUY)]),
        st,
        dry_run=True,
        clock=lambda: NOW,
    )
    assert out.status == "ok" and broker.buys == []
    assert [o.status for o in out.orders] == ["dry_run"]
    assert st.last_trade_times() == {}  # dry runs don't trigger cooldowns


def test_market_closed_skips_everything():
    analyst = FakeAnalyst()
    out = run_cycle(
        CFG, FakeBroker(open_=False), FakeData(), analyst, Storage(":memory:"), clock=lambda: NOW
    )
    assert out.status == "market_closed" and analyst.snapshots == []


def test_analyst_failure_means_no_trades():
    broker = FakeBroker()
    out = run_cycle(
        CFG, broker, FakeData(), FakeAnalyst(fail=True), Storage(":memory:"), clock=lambda: NOW
    )
    assert out.status == "analyst_failed" and broker.buys == []


def test_order_error_recorded_and_others_continue():
    broker = FakeBroker(fail_symbol="AAPL")
    st = Storage(":memory:")
    out = run_cycle(
        CFG,
        broker,
        FakeData(),
        FakeAnalyst([d("AAPL", Action.BUY), d("MSFT", Action.BUY)]),
        st,
        clock=lambda: NOW,
    )
    assert out.status == "order_errors"
    assert [b[0] for b in broker.buys] == ["MSFT"]
    statuses = {o["symbol"]: o["status"] for o in st.orders_for(out.cycle_id)}
    assert statuses == {"AAPL": "error", "MSFT": "submitted"}


def test_crash_is_recorded():
    class Boom(FakeBroker):
        def get_account(self):
            raise ConnectionError("down")

    st = Storage(":memory:")
    out = run_cycle(CFG, Boom(), FakeData(), FakeAnalyst(), st, clock=lambda: NOW)
    assert out.status == "error" and "down" in st.recent_cycles(1)[0]["error"]
