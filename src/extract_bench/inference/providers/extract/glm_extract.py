"""GLM 5.2 parsed-text extraction on Fireworks."""

from typing import Any

from extract_bench.inference.providers.extract.chat_extract import ParsedChatProvider
from extract_bench.inference.providers.registry import register_provider
from extract_bench.utils.model_prices import FIREWORKS_BASE_URL, GLM_EXTRACT_PRICING_PER_M, GLM_MODEL


@register_provider("glm_extract")
class GLMExtractProvider(ParsedChatProvider):
    DEFAULT_MODEL = GLM_MODEL
    BASE_URL = FIREWORKS_BASE_URL
    API_KEY_ENV = "GLM_API_KEY"
    LABEL = "glm"
    RATES = GLM_EXTRACT_PRICING_PER_M
    PRICING_BASIS = "glm_5_2_serverless"

    def __init__(self, provider_name: str, base_config: dict[str, Any] | None = None) -> None:
        cfg = dict(base_config or {})
        if cfg.get("glm_api_key"):
            cfg["api_key"] = cfg["glm_api_key"]
        super().__init__(provider_name, cfg)

    def _extra_request_kwargs(self) -> dict[str, Any]:
        return {}
