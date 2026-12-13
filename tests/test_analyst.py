"""Exercise ClaudeAnalyst through the real SDK with a mocked HTTP transport."""

import json

import anthropic
import httpx2 as httpx

from trading_bot.analyst import ClaudeAnalyst
from trading_bot.config import AnalystConfig

GOOD = {
    "market_view": "Risk-on, tech leading.",
    "decisions": [
        {
            "symbol": "AAPL",
            "action": "BUY",
            "confidence": 0.72,
            "size_pct": 0.05,
            "stop_loss_pct": 0.04,
            "take_profit_pct": 0.08,
            "thesis": "Breakout",
            "risks": "Gap",
        },
        {
            "symbol": "MSFT",
            "action": "HOLD",
            "confidence": 0.5,
            "size_pct": 0,
            "stop_loss_pct": None,
            "take_profit_pct": None,
            "thesis": "Range",
            "risks": "-",
        },
    ],
}


def make_client(text: str, stop_reason: str = "end_turn", captured: list | None = None):
    def handler(request: httpx.Request) -> httpx.Response:
        if captured is not None:
            captured.append(request)
        body = {
            "id": "msg_test",
            "type": "message",
            "role": "assistant",
            "model": "claude-opus-5-5",
            "content": [{"type": "text", "text": text}] if text else [],
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": {"input_tokens": 1000, "output_tokens": 200},
        }
        return httpx.Response(200, json=body)

    return anthropic.Anthropic(
        api_key="test",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )


def test_parses_valid_response_and_sends_expected_request():
    captured: list[httpx.Request] = []
    a = ClaudeAnalyst(AnalystConfig(), client=make_client(json.dumps(GOOD), captured=captured))
    res = a.analyze({"symbols": {"AAPL": {}}})
    assert res.error is None
    assert res.response.decisions[0].symbol == "AAPL"
    assert res.response.decisions[0].action.value == "BUY"

    req = json.loads(captured[0].content)
    assert req["model"] == "claude-opus-5-5"
    assert req["thinking"] == {"type": "adaptive"}
    assert req["output_config"]["effort"] == "high"
    assert req["output_config"]["format"]["type"] == "json_schema"
    assert req["fallbacks"] == "default"
    assert "server-side-fallback-2026-07-01" in captured[0].headers["anthropic-beta"]
    assert req["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert "temperature" not in req


def test_refusal_returns_no_decisions():
    a = ClaudeAnalyst(AnalystConfig(), client=make_client("", stop_reason="refusal"))
    res = a.analyze({})
    assert res.response is None and res.error == "refusal"


def test_max_tokens_returns_no_decisions():
    a = ClaudeAnalyst(
        AnalystConfig(), client=make_client('{"market_view": "x", "dec', stop_reason="max_tokens")
    )
    res = a.analyze({})
    # Truncated JSON may fail SDK validation before stop_reason is checked; either way: no trades.
    assert res.response is None
    assert res.error == "max_tokens" or res.error.startswith("invalid_output")


def test_malformed_output_is_handled():
    a = ClaudeAnalyst(AnalystConfig(), client=make_client('{"nope": 1}'))
    res = a.analyze({})
    assert res.response is None and res.error is not None


def test_api_error_is_handled():
    def handler(request):
        return httpx.Response(
            500, json={"type": "error", "error": {"type": "api_error", "message": "boom"}}
        )

    client = anthropic.Anthropic(
        api_key="t", max_retries=0, http_client=httpx.Client(transport=httpx.MockTransport(handler))
    )
    res = ClaudeAnalyst(AnalystConfig(), client=client).analyze({})
    assert res.response is None and res.error.startswith("api_error 500")
