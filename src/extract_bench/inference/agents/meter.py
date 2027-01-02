"""Account for live agent usage and replay saved request journals."""

from __future__ import annotations

from collections.abc import Mapping
from decimal import Decimal
from typing import Any

from extract_bench.utils.model_prices import PricePlan, gemini_cli_rates, premium_rates


def token_cost(tokens: Mapping[str, int], rates: Mapping[str, float]) -> Decimal:
    if any(type(n) is not int or n < 0 for n in tokens.values()) or sum(tokens.values()) == 0:
        raise ValueError("invalid_counters")
    return sum((Decimal(str(rates[key])) * count for key, count in tokens.items()), Decimal(0)) / 1_000_000


class Meter:
    """One per document. Replay usage rows in journal order to reproduce session premiums."""

    def __init__(self, plan: PricePlan) -> None:
        self.plan = plan
        self.long_context = False
        self.uplift = Decimal(0)

    def charge(self, tokens: Mapping[str, int], *, model: str | None = None) -> dict[str, Any]:
        prompt = sum(tokens.values()) - tokens["output"]
        rates = self.plan.rates
        bill: dict[str, Any] = {}
        if model is not None and len(rates) == 0:
            # Gemini helpers can use a different model. An explicit replay
            # schedule overrides automatic model selection for the whole journal.
            prices = gemini_cli_rates(model, prompt)
            if prices is None:
                raise ValueError("unpriced_model")
            base, output, cached = prices
            rates = {"input": base, "output": output, "cached": cached}
            if prices != gemini_cli_rates(model, 0):
                bill["long_context"] = True
        elif self.plan.request_tier is not None and prompt > self.plan.request_tier[0]:
            rates = self.plan.request_tier[1]
            bill["long_context"] = True
        cost = Decimal(0) if model is not None and sum(tokens.values()) == 0 else token_cost(tokens, rates)
        if self.plan.session_threshold is not None:
            # Responses sends one terminal usage per request. Charge earlier
            # calls' premium exactly once on the first oversized request.
            self.long_context |= prompt > self.plan.session_threshold
            self.uplift += token_cost(tokens, premium_rates(rates)) - cost
            if self.long_context:
                bill["session_uplift_usd"] = float(self.uplift)
                cost += self.uplift
                self.uplift = Decimal(0)
        return {**bill, "cost_usd": float(cost)}


def valid_cli_counts(counts: Mapping[str, Any]) -> bool:
    """A malformed native report must not prevent collection of the prediction."""
    if not {"input_tokens", "output_tokens"} <= counts.keys():
        return False
    for key in (
        "input_tokens",
        "output_tokens",
        "cached_input_tokens",
        "cache_write_input_tokens",
        "reasoning_output_tokens",
    ):
        if type(counts.get(key, 0)) is not int or counts.get(key, 0) < 0:
            return False
    return bool(
        counts.get("cached_input_tokens", 0) + counts.get("cache_write_input_tokens", 0) <= counts["input_tokens"]
    )


def cli_comparable(plan: PricePlan, usage: Mapping[str, int]) -> bool:
    # An aggregate turn cannot identify a long individual request or the
    # lifetime of cache writes. Muse supplies separate per-request buckets.
    if "write_12h" in plan.rates and usage.get("cache_write_input_tokens", 0) > 0:
        return False
    if "calls" in usage:
        return True
    threshold = plan.request_tier[0] if plan.request_tier else plan.session_threshold
    return threshold is None or usage.get("max_turn_input_tokens", usage.get("input_tokens", 0)) <= threshold


def cli_estimate(plan: PricePlan, usage: Mapping[str, int]) -> float:
    """Independent Codex/Muse counters. Never use aggregate turns for settlement."""

    def bucket(prefix: str) -> dict[str, int]:
        prompt = usage.get(prefix + "input_tokens", 0)
        cached = usage.get(prefix + "cached_input_tokens", 0)
        write = usage.get(prefix + "cache_write_input_tokens", 0)
        return {
            "input": prompt - cached - write,
            "cached": cached,
            "write": write,
            "output": usage.get(prefix + "output_tokens", 0),
        }

    counts = bucket("")
    long_counts = bucket("long_context_")
    cost = Decimal(0)
    if plan.request_tier is not None and sum(long_counts.values()) > 0:
        cost = token_cost(long_counts, plan.request_tier[1])
        counts = {key: n - long_counts[key] for key, n in counts.items()}
    rates = plan.rates
    if plan.session_threshold is not None and not cli_comparable(plan, usage):
        rates = premium_rates(rates)
    if sum(counts.values()) > 0:
        cost += token_cost(counts, rates)
    return float(cost)
