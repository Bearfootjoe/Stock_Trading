"""Claude as the trading analyst: snapshot in, validated trade proposals out."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass

import anthropic

from .config import AnalystConfig
from .models import AnalystResponse

log = logging.getLogger(__name__)

SYSTEM_PROMPT = """\
You are the analyst for a small, disciplined swing-trading account (US equities and ETFs, \
long only, holding periods of days to a few weeks). Each run you receive a JSON snapshot: \
account state, risk limits, and for each symbol on the watchlist its technical indicators \
(daily bars), any open position, and recent news headlines.

Your job is to propose at most one action per symbol: BUY, SELL or HOLD.

How to decide:
- Only use symbols that appear in the snapshot. Base every decision on evidence in the \
snapshot; do not invent prices, news or events.
- Weigh trend (price vs SMA20/50/100), momentum (RSI, MACD), volatility (ATR) and \
volume, and read the news for catalysts or risks.
- HOLD is the default. Propose a BUY or SELL only when the evidence is clear; a weak or \
mixed signal is a HOLD. Doing nothing is a good outcome.
- Review every open position: decide whether the original case still holds, and SELL \
(fully or partly) when it does not.
- confidence is your honest probability-like conviction (0-1). Trades below the account's \
minimum confidence are discarded, so do not inflate it.
- For BUY: size_pct is the target position as a fraction of equity (respect the max), \
stop_loss_pct is required and should reflect volatility (e.g. 1.5-2.5x ATR%), and \
take_profit_pct should be at least 1.5x the stop.
- For SELL: size_pct is the fraction of the current position to sell (1.0 = all).
- For HOLD: size_pct is 0.
- thesis: the specific evidence for the decision. risks: what would prove it wrong.

A separate rule-based risk engine checks and may shrink or veto your proposals. \
You never place orders yourself. You may skip symbols with nothing notable; any symbol \
you leave out is treated as HOLD.
"""


@dataclass
class AnalystResult:
    response: AnalystResponse | None
    stop_reason: str | None
    model: str | None
    error: str | None = None
    usage: dict | None = None


class ClaudeAnalyst:
    def __init__(self, cfg: AnalystConfig, client: anthropic.Anthropic | None = None):
        self.cfg = cfg
        self.client = client or anthropic.Anthropic()

    def analyze(self, snapshot: dict) -> AnalystResult:
        try:
            msg = self.client.beta.messages.parse(
                model=self.cfg.model,
                max_tokens=self.cfg.max_tokens,
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
                thinking={"type": "adaptive"},
                output_config={"effort": self.cfg.effort},
                system=[
                    {
                        "type": "text",
                        "text": SYSTEM_PROMPT,
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
                messages=[
                    {
                        "role": "user",
                        "content": "Market snapshot:\n```json\n"
                        + json.dumps(snapshot, separators=(",", ":"))
                        + "\n```\nPropose your decisions.",
                    }
                ],
                output_format=AnalystResponse,
            )
        except anthropic.RateLimitError as e:
            log.error("Claude rate limited: %s", e)
            return AnalystResult(None, None, None, error=f"rate_limited: {e}")
        except anthropic.APIStatusError as e:
            log.error("Claude API error %s: %s", e.status_code, e)
            return AnalystResult(None, None, None, error=f"api_error {e.status_code}: {e}")
        except anthropic.APIConnectionError as e:
            log.error("Claude connection error: %s", e)
            return AnalystResult(None, None, None, error=f"connection_error: {e}")
        except ValueError as e:  # structured output failed validation
            log.error("Claude output failed validation: %s", e)
            return AnalystResult(None, None, None, error=f"invalid_output: {e}")

        usage = msg.usage.model_dump() if msg.usage else None
        if msg.stop_reason == "refusal":
            details = getattr(msg, "stop_details", None)
            log.warning("Claude declined the request: %s", details)
            return AnalystResult(None, msg.stop_reason, msg.model, error="refusal", usage=usage)
        if msg.stop_reason == "max_tokens":
            log.warning("Claude hit max_tokens; ignoring partial output")
            return AnalystResult(None, msg.stop_reason, msg.model, error="max_tokens", usage=usage)
        parsed = msg.parsed_output
        if parsed is None:
            return AnalystResult(
                None, msg.stop_reason, msg.model, error="no_parsed_output", usage=usage
            )
        return AnalystResult(parsed, msg.stop_reason, msg.model, usage=usage)
