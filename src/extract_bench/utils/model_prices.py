"""USD per million tokens shared by direct extractors and coding agents."""

from dataclasses import dataclass, replace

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

# The direct APIs use two-column schedules with their own pinned benchmark
# rates. Keep those exceptions explicit so an agent price change cannot
# silently change the cost of a direct pipeline.
_OPENAI_DIRECT = {
    model: (base, output)
    for model, (base, _, output) in OPENAI_STANDARD_PER_M.items()
    if model.startswith(("gpt-5.4", "gpt-5.5", "gpt-5.6-"))
}
OPENAI_RESPONSES_PER_M = {
    **_OPENAI_DIRECT,
    "gpt-6-astra": (OPENAI_STANDARD_PER_M["gpt-6-astra"][0], OPENAI_STANDARD_PER_M["gpt-6-astra"][2]),
    "gpt-6.1-sol": (OPENAI_STANDARD_PER_M["gpt-6.1-sol"][0], OPENAI_STANDARD_PER_M["gpt-6.1-sol"][2]),
}
OPENAI_PARSE_PER_M = {
    **_OPENAI_DIRECT,
    "gpt-5.6-terra": (2.50, 15.00),
    "gpt-5.6-luna": (1.00, 6.00),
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
