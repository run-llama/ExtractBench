"""USD per million tokens shared by direct extractors and coding agents."""

DEEPSEEK_BASE_URL = "https://api.deepseek.com"
FIREWORKS_BASE_URL = "https://api.fireworks.ai/inference/v1"
FIREWORKS_DEEPSEEK_V4_FLASH_MODEL = "accounts/fireworks/models/deepseek-v4-flash"
FIREWORKS_DEEPSEEK_V4_PRO_MODEL = "accounts/fireworks/models/deepseek-v4-pro"

# Input, cached input and output. Use the standard model-page rates.
# https://developers.openai.com/api/docs/models/gpt-5.6-sol
OPENAI_STANDARD_PER_M: dict[str, tuple[float, float, float]] = {
    "gpt-6.2-astra": (8.00, 0.40, 40.00),
    "gpt-6.2-sol": (2.00, 0.10, 10.00),
    "gpt-6-astra": (10.00, 1.00, 50.00),
    "gpt-6.1-sol": (2.00, 0.10, 10.00),
    "gpt-6.1-terra": (1.00, 0.05, 5.00),
    "gpt-6-sol": (2.00, 0.20, 10.00),
    "gpt-6-luna": (0.10, 0.01, 0.50),
    "gpt-5.6-sol": (5.00, 0.50, 30.00),
    "gpt-5.6-terra": (2.00, 0.20, 12.00),
    "gpt-5.6-luna": (0.20, 0.02, 1.20),
    "gpt-5.5": (5.00, 0.50, 30.00),
    "gpt-5.4-mini": (0.75, 0.075, 4.50),
    "gpt-5.4-nano": (0.20, 0.02, 1.25),
    "gpt-5.4": (2.50, 0.25, 15.00),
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
DEEPSEEK_PEAK_PER_M = {
    DEEPSEEK_FLASH_MODEL: DEEPSEEK_FLASH_PEAK,
    DEEPSEEK_LEGACY_FLASH: DEEPSEEK_FLASH_PEAK,
    "deepseek-v4-pro": (1.32, 0.044, 3.96),
    FIREWORKS_DEEPSEEK_V4_FLASH_MODEL: (0.21, 0.045, 0.42),
    FIREWORKS_DEEPSEEK_V4_PRO_MODEL: (1.74, 0.15, 3.48),
}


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
DEEPINFRA_GLM_FLASH_MODEL = "zai-org/GLM-5.3-Flash"


# USD per million tokens: input, cached input, output.
GLM_EXTRACT_PRICING_PER_M: dict[str, tuple[float, float, float]] = {
    GLM_MODEL: (1.40, 0.26, 4.40),
    DEEPINFRA_GLM_FLASH_MODEL: (0.15, 0.03, 0.50),
}
