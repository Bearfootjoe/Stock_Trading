"""Hide identifying details from snapshots to limit hindsight from the model's training data.

A model asked about "NVDA on 2024-02-20" may simply remember what happened next. Anonymized
mode replaces tickers with ASSET_n, replaces dates with day numbers, rescales each symbol's
prices so its first backtest close is 100, and removes news (headlines name companies).
Percentages and ratios (RSI, % changes, ATR%) are unchanged by rescaling.
"""

from __future__ import annotations

import copy

PRICE_KEYS = {
    "price",
    "sma20",
    "sma50",
    "sma100",
    "macd",
    "macd_signal",
    "macd_hist",
    "atr14",
    "period_high",
    "period_low",
}


class Anonymizer:
    def __init__(self, symbols: list[str], base_prices: dict[str, float]):
        self.to_alias = {s: f"ASSET_{i + 1}" for i, s in enumerate(sorted(symbols))}
        self.to_real = {a: s for s, a in self.to_alias.items()}
        self.scale = {s: 100.0 / p for s, p in base_prices.items() if p}

    def snapshot(self, snap: dict, day_number: int) -> dict:
        out = copy.deepcopy(snap)
        out["as_of"] = f"day {day_number}"
        acct = out.get("account", {})
        symbols = {}
        for sym, entry in out["symbols"].items():
            k = self.scale.get(sym, 1.0)
            for key in PRICE_KEYS & entry["indicators"].keys():
                v = entry["indicators"][key]
                if v is not None:
                    entry["indicators"][key] = round(v * k, 4 if "macd" in key else 2)
            if "position" in entry:  # keep qty x price == market value
                pos = entry["position"]
                pos["avg_entry_price"] = round(pos["avg_entry_price"] * k, 2)
                pos["qty"] = round(pos["qty"] / k, 4)
            entry["news"] = []
            symbols[self.to_alias.get(sym, sym)] = entry
        out["symbols"] = symbols
        out["account"] = acct
        return out

    def real_symbol(self, alias: str) -> str:
        return self.to_real.get(alias.upper(), alias.upper())
