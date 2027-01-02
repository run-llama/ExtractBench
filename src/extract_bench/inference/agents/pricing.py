"""Per-million list prices and request accounting for live and saved agent journals.

The gateway imports this module in a standard-library-only image. Resolve provider
tables on the controller and send the resulting rates with each listener.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from extract_bench.utils.gemini_pricing import cli_rates

# Only recognize published, identically priced snapshots in upstream replies.
# https://developers.openai.com/api/docs/models/gpt-5.4 and /gpt-5.5
# The client must still request the exact configured model.
RESPONSE_SNAPSHOTS = {"gpt-5.4": "gpt-5.4-2026-03-05", "gpt-5.5": "gpt-5.5-2026-04-23"}
_SNAPSHOT_ALIASES = {snapshot: alias for alias, snapshot in RESPONSE_SNAPSHOTS.items()}


# The model pages distinguish session pricing for GPT-5.4/5.5 from per-request
# pricing for GPT-5.6 and later. Cache reads and writes count toward the threshold.
# https://developers.openai.com/api/docs/models/gpt-5.5
# https://developers.openai.com/api/docs/models/gpt-6.1-sol
# https://developers.openai.com/api/docs/guides/prompt-caching
_LONG_CONTEXT_THRESHOLD_TOKENS = 272_000
_SESSION_TIER = {"gpt-5.4", "gpt-5.5"}
_REQUEST_TIER_PREFIXES = ("gpt-5.6-", "gpt-6")


# USD per million tokens (input, cached input, output); output includes reasoning.
_MUSE_CODE_PRICING_PER_M: dict[str, tuple[float, float, float]] = {
    "muse-ember-1.0": (0.10, 0.004, 0.50),
    "muse-ember-1.1": (0.07, 0.002, 0.35),
}
# Muse Ember 1.0 bills a whole call at these rates once its input, cached included,
# exceeds 200K tokens. Ember 1.1 has one rate at every prompt length, so it has no entry.
MUSE_THRESHOLD = 200_000
_MUSE_CODE_LONG_CONTEXT_PRICING_PER_M: dict[str, tuple[float, float, float]] = {
    "muse-ember-1.0": (0.30, 0.012, 1.50),
}


@dataclass(frozen=True)
class PricePlan:
    rates: dict[str, float]
    request_tier: tuple[int, dict[str, float]] | None = None
    session_threshold: int | None = None

    def __post_init__(self) -> None:
        for rates in [self.rates] + ([self.request_tier[1]] if self.request_tier is not None else []):
            if any(not math.isfinite(value) or value < 0 for value in rates.values()) or rates.get("input", 1) <= 0:
                raise ValueError("Invalid token prices")


def chat_plan(config: Mapping[str, Any]) -> PricePlan:
    return PricePlan(
        {
            "input": float(config["input_price_per_1m"]),
            "cached": float(config["cache_read_price_per_1m"]),
            "output": float(config["output_price_per_1m"]),
        }
    )


def claude_plan(model: str) -> PricePlan:
    from extract_bench.inference.providers.base import ProviderConfigError
    from extract_bench.utils.model_prices import ANTHROPIC_PRICING_PER_M

    # Both cache lifetimes count toward the Haiku prompt threshold.
    # https://platform.claude.com/docs/en/about-claude/pricing
    if model == "claude-haiku-5-5":
        return PricePlan(
            {"input": 0.10, "output": 0.50, "cached": 0.01, "write": 0.125, "write_hour": 0.20},
            (100_000, {"input": 0.50, "output": 2.50, "cached": 0.05, "write": 0.625, "write_hour": 1.00}),
        )
    if model not in ANTHROPIC_PRICING_PER_M:
        raise ProviderConfigError(f"No Claude Code pricing for {model}")
    base, output, cached, write = ANTHROPIC_PRICING_PER_M[model]
    return PricePlan({"input": base, "output": output, "cached": cached, "write": write, "write_hour": 2 * base})


def openai_cache_write_multipliers(model: str) -> tuple[float, float]:
    """Multipliers on the applicable input rate for 30-minute and 12-hour writes."""
    return (1.25, 2.5) if model.startswith(_REQUEST_TIER_PREFIXES) else (1.0, 1.0)


def codex_plan(provider: str, model: str, config: Mapping[str, Any]) -> PricePlan:
    from extract_bench.inference.providers.base import ProviderConfigError
    from extract_bench.utils.model_prices import DEEPSEEK_PEAK_PER_M, GLM_EXTRACT_PRICING_PER_M, OPENAI_STANDARD_PER_M

    # Choose the family once for both prices and tier rules. Only known snapshots
    # may inherit rates, so a new model variant cannot silently use a prefix match.
    family = _SNAPSHOT_ALIASES.get(model, model)
    table = OPENAI_STANDARD_PER_M
    if provider == "muse_code_extract":
        table = _MUSE_CODE_PRICING_PER_M
    elif provider == "codex_glm_extract":
        table = GLM_EXTRACT_PRICING_PER_M
    elif provider == "codex_deepseek_extract":
        table = DEEPSEEK_PEAK_PER_M
    if family not in table:
        raise ProviderConfigError(f"No {provider} pricing for {model}")
    short_write, extended_write = openai_cache_write_multipliers(family)
    base, cached, output = table[family]
    base = float(config.get("input_price_per_1m", base))
    rates = {
        "input": base,
        "cached": float(config.get("cached_input_price_per_1m", cached)),
        "output": float(config.get("output_price_per_1m", output)),
        "write": float(config.get("cache_write_price_per_1m", base * short_write)),
    }
    if family.startswith(_REQUEST_TIER_PREFIXES):
        rates["write_12h"] = extended_write * base
        return PricePlan(rates, (_LONG_CONTEXT_THRESHOLD_TOKENS, premium_rates(rates)))
    if family in _SESSION_TIER:
        return PricePlan(rates, session_threshold=_LONG_CONTEXT_THRESHOLD_TOKENS)
    if family in _MUSE_CODE_LONG_CONTEXT_PRICING_PER_M:
        long_input, long_cached, long_output = _MUSE_CODE_LONG_CONTEXT_PRICING_PER_M[family]
        return PricePlan(
            rates,
            (MUSE_THRESHOLD, {"input": long_input, "cached": long_cached, "output": long_output, "write": long_input}),
        )
    return PricePlan(rates)


def openai_single_request_rates(model: str, prompt: int, rates: Mapping[str, float]) -> tuple[float, float, float]:
    """For one-shot extraction the entire session is one request, including cache hits."""
    if prompt > _LONG_CONTEXT_THRESHOLD_TOKENS and (model in _SESSION_TIER or model.startswith(_REQUEST_TIER_PREFIXES)):
        rates = premium_rates(rates)
    return rates["input"], rates["output"], rates["cached"]


def premium_rates(rates: Mapping[str, float]) -> dict[str, float]:
    return {key: value * (1.5 if key == "output" else 2) for key, value in rates.items()}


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
            prices = cli_rates(model, prompt)
            if prices is None:
                raise ValueError("unpriced_model")
            base, output, cached = prices
            rates = {"input": base, "output": output, "cached": cached}
            if prices != cli_rates(model, 0):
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
