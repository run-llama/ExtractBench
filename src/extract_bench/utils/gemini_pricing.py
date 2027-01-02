"""Shared Gemini API pricing helpers."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

# Standard global rates in USD per million tokens (input, output).
# Thinking tokens are billed at the output token rate.
# https://cloud.google.com/model-garden/pricing
GEMINI_PRICING_PER_MILLION: dict[str, tuple[float, float]] = {
    # model-prefix: (input_per_M, output_per_M)
    "gemini-3.8-flash": (1.50, 7.50),
    "gemini-3.7-flash": (1.50, 7.50),
    "gemini-3.6-flash": (1.50, 7.50),
    "gemini-3.5-flash": (1.50, 9.00),
    "gemini-3-flash": (0.50, 3.00),
    "gemini-3.1-flash-lite": (0.25, 1.50),
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.0-flash": (0.10, 0.40),
    "gemini-2.0-flash-lite": (0.075, 0.30),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-3.1-pro": (2.00, 12.00),
    # Legacy 1.5 series (<=128k prompt tier; Gemini 1.5 prices were tiered above 128k)
    "gemini-1.5-pro": (1.25, 5.00),
    "gemini-1.5-flash": (0.075, 0.30),
    "gemini-1.5-flash-8b": (0.0375, 0.15),
}

# Gemini context caching pricing: USD per million tokens / per million token-hours.
GEMINI_CONTEXT_CACHE_PRICING_PER_MILLION: dict[str, tuple[float, float]] = {
    # model-prefix: (cache_hit_per_M, storage_per_M_token_hour)
    "gemini-3.8-flash": (0.15, 1.00),
    "gemini-3.7-flash": (0.15, 1.00),
    "gemini-3.6-flash": (0.15, 1.00),
    "gemini-3.5-flash": (0.15, 1.00),
    "gemini-3-flash": (0.05, 1.00),
    "gemini-3.1-flash-lite": (0.025, 1.00),
    "gemini-3.5-flash-lite": (0.03, 1.00),
    "gemini-2.5-flash": (0.03, 1.00),
    "gemini-2.5-flash-lite": (0.01, 1.00),
    "gemini-2.5-pro": (0.125, 4.50),
    "gemini-3.1-pro": (0.20, 4.50),
}


def gemini_pricing_per_million(model: str) -> tuple[float, float]:
    """Return (input_rate, output_rate) in USD per million tokens."""

    return _longest_prefix_match(model, GEMINI_PRICING_PER_MILLION, default=(0.0, 0.0))


def gemini_context_cache_pricing_per_million(model: str) -> tuple[float, float]:
    """Return (cache_hit_rate, storage_rate) in USD per million tokens."""

    return _longest_prefix_match(model, GEMINI_CONTEXT_CACHE_PRICING_PER_MILLION, default=(0.0, 0.0))


def _longest_prefix_match(
    model: str,
    pricing: dict[str, tuple[float, float]],
    *,
    default: tuple[float, float],
) -> tuple[float, float]:
    matches = [(prefix, rates) for prefix, rates in pricing.items() if model.startswith(prefix)]
    return max(matches, key=lambda item: len(item[0]))[1] if matches else default


def cost_from_request_usage(model: str, usage: Mapping[str, Any]) -> float | None:
    """Price native CLI requests, including hidden thinking; unsupported accounting stays unknown.

    Benchmark estimates use standard rates, excluding introductory discounts:
    https://ai.google.dev/gemini-api/docs/latest-model
    The CLI's Flash and Pro helpers use the shared standard Gemini pricing maps.
    """
    tokens = request_tokens(model, usage)
    if tokens is None:
        return None
    prompt = tokens["input"] + tokens["cached"]
    cached = tokens["cached"]
    rates = cli_rates(model, prompt)
    if rates is None:
        return None
    input_rate, output_rate, cache_rate = rates
    return float(((prompt - cached) * input_rate + cached * cache_rate + tokens["output"] * output_rate) / 1e6)


def request_tokens(model: str, usage: Mapping[str, Any]) -> dict[str, int] | None:
    """Normalize one complete Gemini usage snapshot, including thinking."""
    if any(type(usage.get(key)) is not int or usage[key] < 0 for key in ("promptTokenCount", "totalTokenCount")):
        return None
    prompt, total = usage["promptTokenCount"], usage["totalTokenCount"]
    cached = usage.get("cachedContentTokenCount", 0)
    if type(cached) is not int or not 0 <= cached <= prompt or total < prompt:
        return None
    # Total includes both visible output and thinking. Some models omit one
    # or both breakdowns, but supplied components must fit in that total.
    components = [usage.get(key, 0) for key in ("candidatesTokenCount", "thoughtsTokenCount")]
    if any(type(count) is not int or count < 0 for count in components) or sum(components) > total - prompt:
        return None
    if usage.get("toolUsePromptTokenCount", 0) != 0:
        return None
    if cli_rates(model, prompt) is None:
        return None
    return {"input": prompt - cached, "cached": cached, "output": total - prompt}


def gemini_request_rates(model: str, prompt: int) -> tuple[float, float, float]:
    """Per-million input, output and cached input rates for the whole request."""
    if model.startswith("gemini-3.1-pro") and prompt > 200_000:
        return 4.0, 18.0, 0.4
    input_rate, output_rate = gemini_pricing_per_million(model)
    cache_rate, _ = gemini_context_cache_pricing_per_million(model)
    return input_rate, output_rate, cache_rate


# Native CLI rates in USD per million input, output and cached input tokens.
_CLI_RATES = {
    "gemini-4-argon": (4.0, 20.0, 0.2),
    "gemini-4-hydrogen": (1.5, 7.5, 0.075),
    "gemini-4-neon": (3.0, 15.0, 0.15),
}
# Match Flash helpers exactly. Image and TTS variants use different rates.
_CLI_FLASH_HELPERS = {"gemini-3.1-flash-lite", "gemini-3.1-flash-lite-preview", "gemini-3.8-flash"}
_CLI_PREVIEWS = ("gemini-3-flash-preview", "gemini-3.1-pro-preview")


def cli_rates(model: str, prompt: int) -> tuple[float, float, float] | None:
    """Per-million input, output and cache rates for a native Gemini CLI call."""
    if model in _CLI_FLASH_HELPERS or model.startswith(_CLI_PREVIEWS):
        return gemini_request_rates(model, prompt)
    return next((rates for family, rates in _CLI_RATES.items() if model.startswith(family)), None)
