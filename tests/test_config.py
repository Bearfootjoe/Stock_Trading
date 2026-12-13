import pytest

from trading_bot.config import LiveTradingNotAllowed, load_settings


def write(tmp_path, allow_live):
    p = tmp_path / "config.yaml"
    p.write_text(f"watchlist: [aapl]\nallow_live: {str(allow_live).lower()}\n")
    return p


def test_paper_default(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("TRADING_MODE", raising=False)
    s = load_settings(write(tmp_path, False))
    assert s.paper and s.app.watchlist == ["AAPL"]


def test_live_requires_both_switches(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TRADING_MODE", "live")
    with pytest.raises(LiveTradingNotAllowed):
        load_settings(write(tmp_path, False))
    assert not load_settings(write(tmp_path, True)).paper
