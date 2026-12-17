"""USD per million tokens shared by direct extractors and coding agents."""

DEEPSEEK_BASE_URL = "https://api.deepseek.com"
FIREWORKS_BASE_URL = "https://api.fireworks.ai/inference/v1"
FIREWORKS_DEEPSEEK_V4_FLASH_MODEL = "accounts/fireworks/models/deepseek-v4-flash"
FIREWORKS_DEEPSEEK_V4_PRO_MODEL = "accounts/fireworks/models/deepseek-v4-pro"

# USD per million tokens: input, cached input, output.
DEEPSEEK_EXTRACT_PRICING_PER_M: dict[str, tuple[float, float, float]] = {
    "deepseek-v4-flash": (0.14, 0.0028, 0.28),
    "deepseek-v4-pro": (0.435, 0.003625, 0.87),
    FIREWORKS_DEEPSEEK_V4_FLASH_MODEL: (0.21, 0.045, 0.42),
    FIREWORKS_DEEPSEEK_V4_PRO_MODEL: (1.74, 0.15, 3.48),
}


# Anthropic pricing, USD per 1M tokens: (input, output, cache read, 5m cache write).
# Every rate is the listed price, not derived from the input price.
# Source: https://platform.claude.com/docs/en/about-claude/pricing (2026-09-28)
ANTHROPIC_PRICING_PER_M: dict[str, tuple[float, float, float, float]] = {
    "claude-fable-5-1": (10.00, 50.00, 0.25, 12.50),
    "claude-fable-5": (10.00, 50.00, 1.00, 12.50),
    "claude-opus-5-5": (4.00, 20.00, 0.20, 5.00),
    "claude-opus-5": (5.00, 25.00, 0.50, 6.25),
    "claude-opus-4-8": (5.00, 25.00, 0.50, 6.25),
    "claude-opus-4-7": (5.00, 25.00, 0.50, 6.25),
    "claude-opus-4-6": (5.00, 25.00, 0.50, 6.25),
    "claude-opus-4-5": (5.00, 25.00, 0.50, 6.25),
    "claude-opus-4-1": (15.00, 75.00, 1.50, 18.75),
    "claude-opus-4": (15.00, 75.00, 1.50, 18.75),
    "claude-sonnet-5-5": (2.00, 10.00, 0.10, 2.50),
    "claude-sonnet-5": (2.00, 10.00, 0.20, 2.50),
    "claude-sonnet-4-6": (3.00, 15.00, 0.30, 3.75),
    "claude-sonnet-4-5": (3.00, 15.00, 0.30, 3.75),
    "claude-sonnet-4": (3.00, 15.00, 0.30, 3.75),
    "claude-haiku-4-5": (1.00, 5.00, 0.10, 1.25),
    "claude-3-5-haiku": (0.80, 4.00, 0.08, 1.00),
}


GLM_MODEL = "accounts/fireworks/models/glm-5p2"


# USD per million tokens: input, cached input, output.
GLM_EXTRACT_PRICING_PER_M: dict[str, tuple[float, float, float]] = {
    GLM_MODEL: (1.40, 0.26, 4.40),
}
