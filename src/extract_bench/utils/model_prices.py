"""USD per million tokens and price plans for direct extractors and coding agents.

The isolated gateway loads this module with only the standard library available.
Provider configuration errors are resolved on the controller when building plans.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

DEEPSEEK_BASE_URL = "https://api.deepseek.com"
FIREWORKS_BASE_URL = "https://api.fireworks.ai/inference/v1"
FIREWORKS_DEEPSEEK_V4_FLASH_MODEL = "accounts/fireworks/models/deepseek-v4-flash"
FIREWORKS_DEEPSEEK_V4_PRO_MODEL = "accounts/fireworks/models/deepseek-v4-pro"

# Input, cached input and output. Sort by model version, then input price, both descending.
# https://developers.openai.com/api/docs/models/gpt-5.6-sol
OPENAI_STANDARD_PER_M: dict[str, tuple[float, float, float]] = {
    "gpt-6.3-astra": (8.00, 0.40, 40.00),
    "gpt-6.2-astra": (8.00, 0.40, 40.00),
    "gpt-6.2-sol": (2.00, 0.10, 10.00),
    "gpt-6.1-sol": (2.00, 0.10, 10.00),
    "gpt-6.1-terra": (1.00, 0.05, 5.00),
    "gpt-6-astra": (10.00, 1.00, 50.00),
    "gpt-6-sol": (2.00, 0.20, 10.00),
    "gpt-6-luna": (0.10, 0.01, 0.50),
    "gpt-5.6-sol": (5.00, 0.50, 30.00),
    "gpt-5.6-terra": (2.00, 0.20, 12.00),
    "gpt-5.6-luna": (0.20, 0.02, 1.20),
    "gpt-5.5": (5.00, 0.50, 30.00),
    "gpt-5.4": (2.50, 0.25, 15.00),
    "gpt-5.4-mini": (0.75, 0.075, 4.50),
    "gpt-5.4-nano": (0.20, 0.02, 1.25),
}

# Legacy Responses rates bill cached input at the regular input rate.
_LEGACY_RESPONSES_PER_M = {
    "gpt-5-nano": (0.05, 0.05, 0.40),
    "gpt-4.1": (2.00, 2.00, 8.00),
    "gpt-4.1-mini": (0.40, 0.40, 1.60),
    "gpt-4.1-nano": (0.10, 0.10, 0.40),
}

# Parse has its own pinned benchmark rates.
OPENAI_PARSE_PER_M = {
    **{
        model: (base, output)
        for model, (base, _, output) in OPENAI_STANDARD_PER_M.items()
        if model.startswith(("gpt-5.4", "gpt-5.5", "gpt-5.6-"))
    },
    "gpt-5.6-terra": (2.50, 15.00),
    "gpt-5.6-luna": (1.00, 6.00),
}

# z.ai list pricing: USD per million tokens (input, cached_input, output).
# https://docs.z.ai/guides/overview/pricing
ZAI_PER_M: dict[str, tuple[float, float, float]] = {
    "glm-5.3-flash": (0.15, 0.03, 0.50),
    "glm-5.4": (1.40, 0.26, 4.40),
}

# Preview list rates in USD per million tokens (input, cached input, output).
# Source: https://mistral.ai/news/mistral-5/ (2026-12-17).
MISTRAL_PER_M: dict[str, tuple[float, float, float]] = {
    "mistral-5-0-flash": (0.21, 0.025, 0.60),
    "mistral-5-0-nano": (0.105, 0.0125, 0.30),
}

AZURE_COMPLETION_PER_M: dict[str, tuple[float, float]] = {
    "gpt-4.1": (2.0, 8.0),
    "gpt-4.1-mini": (0.4, 1.6),
}

# https://www.kimi.ai/resources/model-api (default 5-minute writes cost the uncached rate)
MOONSHOT_PER_M = {"kimi-k3": (3.0, 0.30, 15.0)}

# TokenHub list prices in USD per million tokens.
# https://www.tencentcloud.com/document/product/1300/78937
TOKENHUB_PRICES = {
    "hy4": {"input_price_per_1m": 0.834, "output_price_per_1m": 2.501, "cache_read_price_per_1m": 0.042},
    "hy4-flash": {"input_price_per_1m": 0.07, "output_price_per_1m": 0.281, "cache_read_price_per_1m": 0.003},
}

# Native DeepSeek peak prices (input, cached input, output).
# https://api-docs.deepseek.com/quick_start/pricing
# DeepSeek accepts the legacy ID but serves and bills the same Flash model.
DEEPSEEK_FLASH_MODEL = "deepseek-flash"
DEEPSEEK_LEGACY_FLASH = "deepseek-v4-flash"
DEEPSEEK_FLASH_PEAK = (0.30, 0.006, 1.20)


@dataclass(frozen=True)
class CodexRoute:
    """A translated model's provider and its USD per million input, cached and output tokens."""

    base_url: str
    key_env: str
    pricing_basis: str
    title: str
    comp_hash: str
    rates: tuple[float, float, float]


_DEEPSEEK = CodexRoute(
    base_url=DEEPSEEK_BASE_URL,
    key_env="DEEPSEEK_API_KEY",
    pricing_basis="deepseek_api_peak_via_codex_model_provider",
    title="DeepSeek",
    comp_hash="deepseek-proxy",
    rates=DEEPSEEK_FLASH_PEAK,
)
_FIREWORKS_FLASH = replace(
    _DEEPSEEK,
    base_url=FIREWORKS_BASE_URL,
    pricing_basis="deepseek_fireworks_via_codex_model_provider",
    rates=(0.21, 0.045, 0.42),
)
DEEPSEEK_CODEX_ROUTES = {
    DEEPSEEK_FLASH_MODEL: _DEEPSEEK,
    DEEPSEEK_LEGACY_FLASH: _DEEPSEEK,
    "deepseek-v4-pro": replace(_DEEPSEEK, rates=(1.32, 0.044, 3.96)),
    FIREWORKS_DEEPSEEK_V4_FLASH_MODEL: _FIREWORKS_FLASH,
    FIREWORKS_DEEPSEEK_V4_PRO_MODEL: replace(
        _FIREWORKS_FLASH,
        title="DeepSeek V4 Pro Fireworks",
        rates=(1.74, 0.15, 3.48),
    ),
}
DEEPSEEK_PEAK_PER_M = {model: route.rates for model, route in DEEPSEEK_CODEX_ROUTES.items()}


# Anthropic pricing, USD per 1M tokens: (input, output, cache read, 5m cache write).
# Every rate is the listed price, not derived from the input price.
# Source: https://platform.claude.com/docs/en/about-claude/pricing (2026-12-22)
ANTHROPIC_PRICING_PER_M: dict[str, tuple[float, float, float, float]] = {
    "claude-fable-5-1": (10.00, 50.00, 0.25, 12.50),
    "claude-fable-5": (10.00, 50.00, 1.00, 12.50),
    "claude-opus-5-6": (4.00, 20.00, 0.20, 5.00),
    "claude-opus-5-5": (4.00, 20.00, 0.20, 5.00),
    "claude-opus-5": (5.00, 25.00, 0.50, 6.25),
    "claude-opus-4-8": (5.00, 25.00, 0.50, 6.25),
    "claude-opus-4-7": (5.00, 25.00, 0.50, 6.25),
    "claude-opus-4-6": (5.00, 25.00, 0.50, 6.25),
    "claude-opus-4-5": (5.00, 25.00, 0.50, 6.25),
    "claude-opus-4-1": (15.00, 75.00, 1.50, 18.75),
    "claude-opus-4": (15.00, 75.00, 1.50, 18.75),
    "claude-sonnet-5-6": (2.00, 10.00, 0.10, 2.50),
    "claude-sonnet-5-5": (2.00, 10.00, 0.10, 2.50),
    "claude-sonnet-5": (2.00, 10.00, 0.20, 2.50),
    "claude-sonnet-4-6": (3.00, 15.00, 0.30, 3.75),
    "claude-sonnet-4-5": (3.00, 15.00, 0.30, 3.75),
    "claude-sonnet-4": (3.00, 15.00, 0.30, 3.75),
    "claude-haiku-4-5": (1.00, 5.00, 0.10, 1.25),
    "claude-3-5-haiku": (0.80, 4.00, 0.08, 1.00),
}


GLM_MODEL = "accounts/fireworks/models/glm-5p2"
GLM_CODEX_ROUTES = {
    GLM_MODEL: CodexRoute(
        base_url=FIREWORKS_BASE_URL,
        key_env="GLM_API_KEY",
        pricing_basis="glm_5_2_serverless_via_codex_model_provider",
        title="GLM 5.2",
        comp_hash="glm-5-2-proxy",
        rates=(1.40, 0.26, 4.40),
    ),
    "zai-org/GLM-5.3-Flash": CodexRoute(
        base_url="https://api.deepinfra.com/v1/openai",
        key_env="DEEPINFRA_API_KEY",
        pricing_basis="glm_5_3_flash_deepinfra_via_codex_model_provider",
        title="GLM 5.3 Flash",
        comp_hash="glm-5-3-flash-proxy",
        rates=(0.15, 0.03, 0.50),
    ),
}
GLM_EXTRACT_PRICING_PER_M = {model: route.rates for model, route in GLM_CODEX_ROUTES.items()}


# Gemini input, output (including thinking), cache read and hourly cache storage.
# Standard global USD per million tokens. https://cloud.google.com/model-garden/pricing
_GEMINI_STANDARD_PER_M: dict[str, tuple[float, float, float, float | None]] = {
    "gemini-4-argon": (4.0, 20.0, 0.2, None),
    "gemini-4-hydrogen": (1.5, 7.5, 0.075, None),
    "gemini-4-neon": (3.0, 15.0, 0.15, None),
    "gemini-3.8-flash": (1.50, 7.50, 0.15, 1.00),
    "gemini-3.7-flash": (1.50, 7.50, 0.15, 1.00),
    "gemini-3.6-flash": (1.50, 7.50, 0.15, 1.00),
    "gemini-3.5-flash": (1.50, 9.00, 0.15, 1.00),
    "gemini-3.5-flash-lite": (0.30, 2.50, 0.03, 1.00),
    "gemini-3.1-pro": (2.00, 12.00, 0.20, 4.50),
    "gemini-3.1-flash-lite": (0.25, 1.50, 0.025, 1.00),
    "gemini-3-flash": (0.50, 3.00, 0.05, 1.00),
    "gemini-2.5-pro": (1.25, 10.00, 0.125, 4.50),
    "gemini-2.5-flash": (0.30, 2.50, 0.03, 1.00),
    "gemini-2.5-flash-lite": (0.10, 0.40, 0.01, 1.00),
    "gemini-2.0-flash": (0.10, 0.40, 0.0, 0.0),
    "gemini-2.0-flash-lite": (0.075, 0.30, 0.0, 0.0),
    # Legacy 1.5 rates cover the first 128k context tier.
    "gemini-1.5-pro": (1.25, 5.00, 0.0, 0.0),
    "gemini-1.5-flash": (0.075, 0.30, 0.0, 0.0),
    "gemini-1.5-flash-8b": (0.0375, 0.15, 0.0, 0.0),
}


def _gemini_family(model: str) -> str:
    # Only text aliases share a rate. Image and TTS variants are separate products.
    return re.sub(r"-(?:low|medium|high|preview(?:-customtools|-\d{2}-\d{2})?|\d{3})$", "", model)


def gemini_plan(model: str) -> PricePlan | None:
    family = _gemini_family(model)
    prices = _GEMINI_STANDARD_PER_M.get(family)
    if prices is None:
        return None
    base, output, cached, _ = prices
    tier = (200_000, {"input": 4.0, "output": 18.0, "cached": 0.4}) if family == "gemini-3.1-pro" else None
    return PricePlan({"input": base, "output": output, "cached": cached}, tier)


def gemini_request_rates(model: str, prompt: int) -> tuple[float, float, float] | None:
    """Per-million input, output and cached input rates for the whole request."""
    plan = gemini_plan(model)
    if plan is None:
        return None
    rates = plan.single_request_rates(prompt)
    return rates["input"], rates["output"], rates["cached"]


# Match Flash helpers exactly. Image and TTS variants use different rates.
_GEMINI_CLI_FLASH_HELPERS = {"gemini-3.1-flash-lite", "gemini-3.1-flash-lite-preview", "gemini-3.8-flash"}
_GEMINI_CLI_PREVIEWS = ("gemini-3-flash-preview", "gemini-3.1-pro-preview")


def gemini_cli_rates(model: str, prompt: int) -> tuple[float, float, float] | None:
    """Per-million input, output and cache rates for a native Gemini CLI call."""
    if model in _GEMINI_CLI_FLASH_HELPERS or model.startswith(("gemini-4-", *_GEMINI_CLI_PREVIEWS)):
        return gemini_request_rates(model, prompt)
    return None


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

    def single_request_rates(self, prompt: int) -> Mapping[str, float]:
        """For one-shot extraction the entire session is one request."""
        if self.session_threshold is not None and prompt > self.session_threshold:
            return premium_rates(self.rates)
        if self.request_tier is not None and prompt > self.request_tier[0]:
            return self.request_tier[1]
        return self.rates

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

    plan = anthropic_plan(model)
    if plan is None:
        raise ProviderConfigError(f"No Claude Code pricing for {model}")
    return plan


def anthropic_plan(model: str) -> PricePlan | None:
    model = re.sub(r"-\d{8}$", "", model)
    # Both cache lifetimes count toward the Haiku prompt threshold.
    # https://platform.claude.com/docs/en/about-claude/pricing
    if model == "claude-haiku-5-5":
        return PricePlan(
            {"input": 0.10, "output": 0.50, "cached": 0.01, "write": 0.125, "write_hour": 0.20},
            (100_000, {"input": 0.50, "output": 2.50, "cached": 0.05, "write": 0.625, "write_hour": 1.00}),
        )
    if model not in ANTHROPIC_PRICING_PER_M:
        return None
    base, output, cached, write = ANTHROPIC_PRICING_PER_M[model]
    return PricePlan({"input": base, "output": output, "cached": cached, "write": write, "write_hour": 2 * base})


def openai_cache_write_multipliers(model: str) -> tuple[float, float]:
    """Multipliers on the applicable input rate for 30-minute and 12-hour writes."""
    return (1.25, 2.5) if model.startswith(_REQUEST_TIER_PREFIXES) else (1.0, 1.0)


def codex_plan(provider: str, model: str, config: Mapping[str, Any]) -> PricePlan:
    from extract_bench.inference.providers.base import ProviderConfigError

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
    return _responses_plan(family, table[family], config)


def openai_plan(model: str) -> PricePlan | None:
    family = re.sub(r"-\d{4}-\d{2}-\d{2}$", "", model)
    prices = OPENAI_STANDARD_PER_M.get(family, _LEGACY_RESPONSES_PER_M.get(family))
    return _responses_plan(family, prices, {}) if prices is not None else None


def _responses_plan(family: str, prices: tuple[float, float, float], config: Mapping[str, Any]) -> PricePlan:
    short_write, extended_write = openai_cache_write_multipliers(family)
    base, cached, output = prices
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


def premium_rates(rates: Mapping[str, float]) -> dict[str, float]:
    return {key: value * (1.5 if key == "output" else 2) for key, value in rates.items()}
