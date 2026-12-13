"""SQLite record of every cycle, decision, verdict and order."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path

from .models import Approved, OrderResult, TradeDecision, Verdict

SCHEMA = """
CREATE TABLE IF NOT EXISTS cycles (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    cycle_key TEXT NOT NULL,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    mode TEXT NOT NULL,
    dry_run INTEGER NOT NULL,
    status TEXT NOT NULL,
    equity REAL,
    market_view TEXT,
    model TEXT,
    snapshot_json TEXT,
    usage_json TEXT,
    error TEXT
);
CREATE TABLE IF NOT EXISTS decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    cycle_id INTEGER NOT NULL REFERENCES cycles(id),
    symbol TEXT NOT NULL,
    action TEXT NOT NULL,
    confidence REAL,
    size_pct REAL,
    stop_loss_pct REAL,
    take_profit_pct REAL,
    thesis TEXT,
    risks TEXT,
    verdict TEXT NOT NULL,       -- approved | rejected | hold
    reason TEXT,
    qty REAL
);
CREATE TABLE IF NOT EXISTS orders (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    cycle_id INTEGER NOT NULL REFERENCES cycles(id),
    created_at TEXT NOT NULL,
    symbol TEXT NOT NULL,
    side TEXT NOT NULL,
    qty REAL NOT NULL,
    client_order_id TEXT NOT NULL,
    broker_order_id TEXT,
    status TEXT NOT NULL,
    error TEXT
);
CREATE INDEX IF NOT EXISTS orders_symbol_time ON orders(symbol, created_at);
"""


class Storage:
    def __init__(self, db_path: str | Path):
        if str(db_path) != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(db_path))
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)

    def start_cycle(self, cycle_key: str, started_at: datetime, mode: str, dry_run: bool) -> int:
        cur = self.conn.execute(
            "INSERT INTO cycles (cycle_key, started_at, mode, dry_run, status) "
            "VALUES (?, ?, ?, ?, 'running')",
            (cycle_key, started_at.isoformat(), mode, int(dry_run)),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def finish_cycle(self, cycle_id: int, finished_at: datetime, status: str, **fields) -> None:
        cols = {"finished_at": finished_at.isoformat(), "status": status}
        for k in ("equity", "market_view", "model", "error"):
            if k in fields:
                cols[k] = fields[k]
        for k in ("snapshot", "usage"):
            if fields.get(k) is not None:
                cols[f"{k}_json"] = json.dumps(fields[k], default=str)
        sets = ", ".join(f"{k} = ?" for k in cols)
        self.conn.execute(f"UPDATE cycles SET {sets} WHERE id = ?", (*cols.values(), cycle_id))
        self.conn.commit()

    def record_decisions(
        self, cycle_id: int, decisions: list[TradeDecision], verdicts: list[Verdict]
    ) -> None:
        by_id = {id(v.decision): v for v in verdicts}
        for d in decisions:
            v = by_id.get(id(d))
            if v is None:
                verdict, reason, qty = "hold", None, None
            elif isinstance(v, Approved):
                verdict, reason, qty = "approved", None, v.qty
            else:
                verdict, reason, qty = "rejected", v.reason, None
            self.conn.execute(
                "INSERT INTO decisions (cycle_id, symbol, action, confidence, size_pct, "
                "stop_loss_pct, take_profit_pct, thesis, risks, verdict, reason, qty) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    cycle_id,
                    d.symbol.upper(),
                    d.action.value,
                    d.confidence,
                    d.size_pct,
                    d.stop_loss_pct,
                    d.take_profit_pct,
                    d.thesis,
                    d.risks,
                    verdict,
                    reason,
                    qty,
                ),
            )
        self.conn.commit()

    def record_order(self, cycle_id: int, created_at: datetime, o: OrderResult) -> None:
        self.conn.execute(
            "INSERT INTO orders (cycle_id, created_at, symbol, side, qty, client_order_id, "
            "broker_order_id, status, error) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                cycle_id,
                created_at.isoformat(),
                o.symbol,
                o.side,
                o.qty,
                o.client_order_id,
                o.broker_order_id,
                o.status,
                o.error,
            ),
        )
        self.conn.commit()

    def last_trade_times(self) -> dict[str, datetime]:
        """Most recent submitted (non-failed, non-dry-run) order time per symbol."""
        rows = self.conn.execute(
            "SELECT symbol, MAX(created_at) AS t FROM orders "
            "WHERE status = 'submitted' GROUP BY symbol"
        ).fetchall()
        return {r["symbol"]: datetime.fromisoformat(r["t"]) for r in rows}

    def recent_cycles(self, limit: int = 10) -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT * FROM cycles ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()

    def decisions_for(self, cycle_id: int) -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT * FROM decisions WHERE cycle_id = ? ORDER BY id", (cycle_id,)
        ).fetchall()

    def orders_for(self, cycle_id: int) -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT * FROM orders WHERE cycle_id = ? ORDER BY id", (cycle_id,)
        ).fetchall()

    def equity_series(self) -> list[tuple[str, float]]:
        rows = self.conn.execute(
            "SELECT started_at, equity FROM cycles WHERE equity IS NOT NULL ORDER BY id"
        ).fetchall()
        return [(r["started_at"], r["equity"]) for r in rows]
