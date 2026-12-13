"""Historical bars and news for backtests, loaded from Alpaca (cached to disk) or CSV files."""

from __future__ import annotations

import json
import logging
from bisect import bisect_right
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd

from ..market_data import Headline

log = logging.getLogger(__name__)

BAR_COLUMNS = ["open", "high", "low", "close", "volume"]


def _normalize_bars(df: pd.DataFrame) -> pd.DataFrame:
    """Index by tz-naive calendar date, keep OHLCV, sort, drop duplicate dates."""
    df = df[BAR_COLUMNS].astype(float).copy()
    idx = pd.DatetimeIndex(df.index)
    if idx.tz is not None:
        # Alpaca daily bars are stamped at midnight New York time (04:00/05:00 UTC).
        idx = idx.tz_convert("America/New_York").tz_localize(None)
    df.index = idx.normalize()
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df


@dataclass
class HistoricalData:
    bars: dict[str, pd.DataFrame]
    # Per symbol, news sorted by publication time (tz-naive UTC).
    news: dict[str, list[tuple[datetime, Headline]]] = field(default_factory=dict)

    def calendar(self, start: pd.Timestamp, end: pd.Timestamp) -> list[pd.Timestamp]:
        dates: set[pd.Timestamp] = set()
        for df in self.bars.values():
            dates.update(df.index[(df.index >= start) & (df.index <= end)])
        return sorted(dates)

    def bars_until(self, symbol: str, date: pd.Timestamp, n: int) -> pd.DataFrame:
        """Bars up to and including `date` -- never anything later."""
        df = self.bars.get(symbol)
        if df is None:
            return pd.DataFrame(columns=BAR_COLUMNS)
        return df.loc[:date].tail(n)

    def bar_on(self, symbol: str, date: pd.Timestamp) -> pd.Series | None:
        df = self.bars.get(symbol)
        if df is None or date not in df.index:
            return None
        return df.loc[date]

    def news_until(
        self, symbol: str, cutoff: datetime, limit: int, lookback_days: int
    ) -> list[Headline]:
        """Most recent headlines published at or before `cutoff` (tz-naive UTC)."""
        items = self.news.get(symbol, [])
        times = [t for t, _ in items]
        hi = bisect_right(times, cutoff)
        floor = cutoff - timedelta(days=lookback_days)
        out = [h for t, h in reversed(items[:hi]) if t >= floor]
        return out[:limit]


def load_csv_dir(directory: str | Path, symbols: list[str]) -> HistoricalData:
    """Load SYMBOL.csv files with columns date,open,high,low,close,volume."""
    bars = {}
    for sym in symbols:
        path = Path(directory) / f"{sym}.csv"
        if not path.exists():
            log.warning("No CSV for %s at %s", sym, path)
            continue
        df = pd.read_csv(path, parse_dates=["date"], index_col="date")
        df.columns = [c.lower() for c in df.columns]
        bars[sym] = _normalize_bars(df)
    return HistoricalData(bars=bars)


def load_alpaca(
    api_key: str,
    secret_key: str,
    symbols: list[str],
    start: pd.Timestamp,
    end: pd.Timestamp,
    warmup_days: int,
    feed: str = "sip",
    with_news: bool = True,
    cache_dir: str | Path = "data/cache",
) -> HistoricalData:
    """Fetch daily bars (with indicator warm-up history) and news, caching both on disk."""
    from alpaca.data.enums import DataFeed
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.historical.news import NewsClient
    from alpaca.data.requests import NewsRequest, StockBarsRequest
    from alpaca.data.timeframe import TimeFrame

    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    fetch_start = (start - pd.Timedelta(days=int(warmup_days * 1.5) + 10)).to_pydatetime()
    fetch_end = (end + pd.Timedelta(days=1)).to_pydatetime()
    tag = f"{fetch_start:%Y%m%d}_{fetch_end:%Y%m%d}"

    bars_client = StockHistoricalDataClient(api_key, secret_key)
    bars: dict[str, pd.DataFrame] = {}
    for sym in symbols:
        path = cache / f"bars_{sym}_{feed}_{tag}.csv"
        if path.exists():
            df = pd.read_csv(path, parse_dates=["date"], index_col="date")
        else:
            log.info("Fetching %s daily bars %s", sym, tag)
            raw = bars_client.get_stock_bars(
                StockBarsRequest(
                    symbol_or_symbols=sym,
                    timeframe=TimeFrame.Day,
                    start=fetch_start.replace(tzinfo=UTC),
                    end=fetch_end.replace(tzinfo=UTC),
                    feed=DataFeed(feed),
                )
            ).df
            if raw.empty:
                log.warning("No bars for %s", sym)
                continue
            df = _normalize_bars(raw.xs(sym, level=0))
            df.index.name = "date"
            df.to_csv(path)
        bars[sym] = _normalize_bars(df)

    news: dict[str, list[tuple[datetime, Headline]]] = {}
    if with_news:
        news_client = NewsClient(api_key, secret_key)
        news_start = (start - pd.Timedelta(days=10)).to_pydatetime()
        ntag = f"{news_start:%Y%m%d}_{fetch_end:%Y%m%d}"
        for sym in symbols:
            path = cache / f"news_{sym}_{ntag}.json"
            if path.exists():
                rows = json.loads(path.read_text())
            else:
                log.info("Fetching %s news %s (may take a while)", sym, ntag)
                items = news_client.get_news(
                    NewsRequest(
                        symbols=sym,
                        start=news_start.replace(tzinfo=UTC),
                        end=fetch_end.replace(tzinfo=UTC),
                        sort="asc",
                    )
                ).data.get("news", [])
                rows = [
                    {
                        "t": n.created_at.astimezone(UTC).replace(tzinfo=None).isoformat(),
                        **asdict(
                            Headline(
                                created_at=n.created_at.strftime("%Y-%m-%d %H:%M"),
                                source=n.source,
                                headline=n.headline,
                                summary=(n.summary or "")[:300],
                            )
                        ),
                    }
                    for n in items
                ]
                path.write_text(json.dumps(rows))
            parsed = [(datetime.fromisoformat(r.pop("t")), Headline(**r)) for r in rows]
            news[sym] = sorted(parsed, key=lambda x: x[0])
    return HistoricalData(bars=bars, news=news)
