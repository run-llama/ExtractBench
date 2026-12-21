"""Two-stage extraction over parsed text, served by Fireworks or DeepSeek."""

from typing import Any

from extract_bench.inference.providers.extract.chat_extract import ParsedChatProvider
from extract_bench.inference.providers.registry import register_provider
from extract_bench.utils.model_prices import DEEPSEEK_BASE_URL, DEEPSEEK_EXTRACT_PRICING_PER_M, FIREWORKS_BASE_URL


@register_provider("deepseek_extract")
class DeepSeekExtractProvider(ParsedChatProvider):
    DEFAULT_MODEL = "deepseek-v4-flash"
    BASE_URL = DEEPSEEK_BASE_URL
    API_KEY_ENV = "DEEPSEEK_API_KEY"
    LABEL = "deepseek"
    RATES = DEEPSEEK_EXTRACT_PRICING_PER_M
    PRICING_BASIS = "deepseek_api_standard"

    def __init__(self, provider_name: str, base_config: dict[str, Any] | None = None) -> None:
        cfg = dict(base_config or {})
        if cfg.get("model", self.DEFAULT_MODEL).startswith("accounts/fireworks/models/"):
            cfg.setdefault("base_url", FIREWORKS_BASE_URL)
        self._uses_fireworks = "fireworks.ai" in cfg.get("base_url", self.BASE_URL)
        if self._uses_fireworks:
            self.API_KEY_ENV = "FIREWORKS_API_KEY"
        self._thinking_type = cfg.get("thinking_type", "disabled")
        super().__init__(provider_name, cfg)

    def _extra_request_kwargs(self) -> dict[str, Any]:
        kwargs = super()._extra_request_kwargs()
        if self._thinking_type and not self._uses_fireworks:
            kwargs["extra_body"] = {"thinking": {"type": self._thinking_type}}
        return kwargs

    def _settings(self, cap: int | None) -> dict[str, Any]:
        return {**super()._settings(cap), "thinking_type": self._thinking_type}
