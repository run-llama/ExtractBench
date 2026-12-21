"""Kimi K3 on Moonshot and Fireworks uses page images and a JSON object prompt."""

from typing import Any

from extract_bench.inference.providers.extract.chat_extract import FireworksUsage, PageImageChatProvider
from extract_bench.inference.providers.registry import register_provider
from extract_bench.utils.model_prices import FIREWORKS_BASE_URL


@register_provider("kimi_moonshot_extract")
class KimiMoonshotExtractProvider(PageImageChatProvider):
    DEFAULT_MODEL = "kimi-k3"
    BASE_URL = "https://api.moonshot.ai/v1"
    API_KEY_ENV = "MOONSHOT_API_KEY"
    LABEL = "kimi_moonshot"
    # K3 fixes temperature and fits the requested completion to the remaining context.
    # https://platform.kimi.ai/docs/api/chat
    DEFAULT_TEMPERATURE = None
    DEFAULT_MAX_TOKENS = 1_048_576
    TOKEN_LIMIT_PARAM = "max_completion_tokens"
    # https://www.kimi.ai/resources/model-api (default 5-minute writes cost the uncached rate)
    RATES = {DEFAULT_MODEL: (3.0, 0.30, 15.0)}
    PRICING_BASIS = "moonshot_kimi_k3"


@register_provider("kimi_extract")
class KimiExtractProvider(FireworksUsage, PageImageChatProvider):
    DEFAULT_MODEL = "accounts/fireworks/models/kimi-k3"
    DEFAULT_MAX_TOKENS = 1_048_576
    BASE_URL = FIREWORKS_BASE_URL
    API_KEY_ENV = "FIREWORKS_API_KEY"
    LABEL = "kimi"
    # https://fireworks.ai/models/fireworks/kimi-k3
    RATES = {DEFAULT_MODEL: (3.0, 0.30, 15.0)}
    PRICING_BASIS = "kimi_k3_serverless"

    def __init__(self, provider_name: str, base_config: dict[str, Any] | None = None) -> None:
        cfg = dict(base_config or {})
        if cfg.get("model", self.DEFAULT_MODEL) != self.DEFAULT_MODEL:
            cfg.setdefault("max_tokens", 32768)
        super().__init__(provider_name, cfg)
