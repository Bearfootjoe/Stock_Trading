"""Historical bars and news from Alpaca's market data API."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Protocol

import pandas as pd
from alpaca.data.enums import DataFeed
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.historical.news import NewsClient
from alpaca.data.requests import NewsRequest, StockBarsRequest
from alpaca.data.timeframe import TimeFrame

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Headline:
    created_at: str
    source: str
    headline: str
    summary: str


class MarketData(Protocol):
    def daily_bars(self, symbols: list[str], days: int) -> dict[str, pd.DataFrame]: ...
    def news(self, symbol: str, limit: int, lookback_days: int) -> list[Headline]: ...


class AlpacaMarketData:
    def __init__(self, api_key: str, secret_key: str, feed: DataFeed = DataFeed.IEX):
        self.bars_client = StockHistoricalDataClient(api_key, secret_key)
        self.news_client = NewsClient(api_key, secret_key)
        self.feed = feed  # IEX works on free accounts; SIP needs a paid data plan

    def daily_bars(self, symbols: list[str], days: int) -> dict[str, pd.DataFrame]:
        start = datetime.now(UTC) - timedelta(days=int(days * 1.5) + 5)  # calendar padding
        req = StockBarsRequest(
            symbol_or_symbols=symbols, timeframe=TimeFrame.Day, start=start, feed=self.feed
        )
        df = self.bars_client.get_stock_bars(req).df
        out: dict[str, pd.DataFrame] = {}
        if df.empty:
            return out
        for sym in symbols:
            if sym in df.index.get_level_values(0):
                out[sym] = df.xs(sym, level=0).sort_index().tail(days)
            else:
                log.warning("No bars returned for %s", sym)
        return out

    def news(self, symbol: str, limit: int, lookback_days: int) -> list[Headline]:
        req = NewsRequest(
            symbols=symbol,
            start=datetime.now(UTC) - timedelta(days=lookback_days),
            limit=limit,
            sort="desc",
        )
        items = self.news_client.get_news(req).data.get("news", [])
        return [
            Headline(
                created_at=n.created_at.strftime("%Y-%m-%d %H:%M"),
                source=n.source,
                headline=n.headline,
                summary=(n.summary or "")[:300],
            )
            for n in items
        ]
