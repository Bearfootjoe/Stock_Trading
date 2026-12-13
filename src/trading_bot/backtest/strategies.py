"""Deciders for backtests: Claude (cached, budgeted) and a free rule-based baseline.

A decider takes a snapshot dict and returns an AnalystResult, exactly like the live analyst.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
from pathlib import Path
from typing import Protocol

from ..analyst import SYSTEM_PROMPT, AnalystResult, ClaudeAnalyst
from ..models import Action, AnalystResponse, TradeDecision

log = logging.getLogger(__name__)


class Decider(Protocol):
    name: str

    def analyze(self, snapshot: dict) -> AnalystResult: ...


class BudgetExceeded(RuntimeError):
    pass


class ResponseCache:
    """SQLite cache of analyst responses keyed by model settings + prompt + snapshot."""

    def __init__(self, path: str | Path):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path))
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS responses (key TEXT PRIMARY KEY, model TEXT, "
            "response_json TEXT NOT NULL, usage_json TEXT, created_at TEXT DEFAULT "
            "CURRENT_TIMESTAMP)"
        )

    @staticmethod
    def key(model: str, effort: str, snapshot: dict) -> str:
        payload = json.dumps(
            {"model": model, "effort": effort, "system": SYSTEM_PROMPT, "snapshot": snapshot},
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode()).hexdigest()

    def get(self, key: str) -> AnalystResponse | None:
        row = self.conn.execute(
            "SELECT response_json FROM responses WHERE key = ?", (key,)
        ).fetchone()
        return AnalystResponse.model_validate_json(row[0]) if row else None

    def put(self, key: str, model: str | None, resp: AnalystResponse, usage: dict | None):
        self.conn.execute(
            "INSERT OR REPLACE INTO responses (key, model, response_json, usage_json) "
            "VALUES (?, ?, ?, ?)",
            (key, model, resp.model_dump_json(), json.dumps(usage) if usage else None),
        )
        self.conn.commit()


class ClaudeDecider:
    """Wraps the live ClaudeAnalyst with a response cache and a hard cap on paid calls."""

    def __init__(self, analyst: ClaudeAnalyst, cache: ResponseCache, max_calls: int):
        self.analyst = analyst
        self.cache = cache
        self.max_calls = max_calls
        self.calls = 0
        self.cache_hits = 0
        self.usage_totals: dict[str, int] = {}
        self.name = f"claude:{analyst.cfg.model}:{analyst.cfg.effort}"

    def analyze(self, snapshot: dict) -> AnalystResult:
        key = self.cache.key(self.analyst.cfg.model, self.analyst.cfg.effort, snapshot)
        cached = self.cache.get(key)
        if cached is not None:
            self.cache_hits += 1
            return AnalystResult(cached, "end_turn", self.analyst.cfg.model)
        if self.calls >= self.max_calls:
            raise BudgetExceeded(
                f"reached --max-calls={self.max_calls} paid Claude calls; "
                "raise it to continue (cached days are free on re-runs)"
            )
        self.calls += 1
        result = self.analyst.analyze(snapshot)
        for k, v in (result.usage or {}).items():
            if isinstance(v, int):
                self.usage_totals[k] = self.usage_totals.get(k, 0) + v
        if result.response is not None:
            self.cache.put(key, result.model, result.response, result.usage)
        return result


class SmaTrendDecider:
    """Baseline: long when the trend is up (price > SMA50 and SMA20 > SMA50) and not
    overbought; exit when price closes below SMA50. Costs nothing to run."""

    name = "sma-trend"

    def __init__(self, size_pct: float = 0.10, stop_pct: float = 0.06, tp_pct: float = 0.15):
        self.size_pct, self.stop_pct, self.tp_pct = size_pct, stop_pct, tp_pct

    def analyze(self, snapshot: dict) -> AnalystResult:
        decisions = []
        for sym, entry in snapshot["symbols"].items():
            ind = entry["indicators"]
            price, s20, s50, rsi = ind["price"], ind["sma20"], ind["sma50"], ind["rsi14"]
            if None in (price, s20, s50, rsi):
                continue
            held = "position" in entry
            if held and price < s50:
                decisions.append(self._d(sym, Action.SELL, 1.0, "close below SMA50"))
            elif not held and price > s50 and s20 > s50 and rsi < 70:
                decisions.append(self._d(sym, Action.BUY, self.size_pct, "uptrend, RSI<70"))
        return AnalystResult(
            AnalystResponse(market_view="rule-based", decisions=decisions), "end_turn", None
        )

    def _d(self, sym, action, size, why) -> TradeDecision:
        buy = action == Action.BUY
        return TradeDecision(
            symbol=sym,
            action=action,
            confidence=0.8,
            size_pct=size,
            stop_loss_pct=self.stop_pct if buy else None,
            take_profit_pct=self.tp_pct if buy else None,
            thesis=why,
            risks="trend reversal",
        )
