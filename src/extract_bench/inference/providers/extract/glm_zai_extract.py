"""GLM on z.ai accepts PDF bytes. DeepInfra uses the benchmark's rendered page route."""

import base64
import re
from pathlib import Path
from typing import Any

from openai import BadRequestError

from extract_bench.inference.limits import ExecutionBudget
from extract_bench.inference.providers.base import ProviderPermanentError
from extract_bench.inference.providers.extract.chat_extract import ChatExtractProvider
from extract_bench.inference.providers.extract.direct_model_utils import IMAGE_EXTENSIONS
from extract_bench.inference.providers.registry import register_provider

# z.ai list pricing: USD per million tokens (input, cached_input, output).
# A 50%-off promo (0.075 / 0.015 / 0.25) runs through 2026-09-09; list price is
# used so the benchmark cost stays stable after it ends.
# Source: https://docs.z.ai/guides/overview/pricing (verified 2026-08-26)
_GLM_ZAI_EXTRACT_PRICING_PER_M: dict[str, tuple[float, float, float]] = {
    "glm-5.3-flash": (0.15, 0.03, 0.50),
}


_ZAI_BASE_URL = "https://api.z.ai/api/paas/v4"

_DEEPINFRA_BASE_URL = "https://api.deepinfra.com/v1/openai"
_DEEPINFRA_GLM_5_3_FLASH_MODEL = "zai-org/GLM-5.3-Flash"

# DeepInfra serverless pricing: USD per million tokens (input, cached input,
# output). Source: https://deepinfra.com/dash/models/details?model=zai-org%2FGLM-5.3-Flash
# (verified 2026-08-28).
_GLM_DEEPINFRA_EXTRACT_PRICING_PER_M: dict[str, tuple[float, float, float]] = {
    _DEEPINFRA_GLM_5_3_FLASH_MODEL: (0.15, 0.03, 0.50),
}


@register_provider("glm_zai_extract")
class GLMZaiExtractProvider(ChatExtractProvider):
    DEFAULT_MODEL = "glm-5.3-flash"
    DEFAULT_MAX_TOKENS = 131072
    LABEL = "glm_zai"
    BASE_URL = _ZAI_BASE_URL
    API_KEY_ENV = "GLM_ZAI_API_KEY"
    RATES = _GLM_ZAI_EXTRACT_PRICING_PER_M
    PRICING_BASIS = "glm_5_3_flash_zai_list"

    def _extra_request_kwargs(self) -> dict[str, Any]:
        # z.ai returns usage without stream_options.
        return {}

    def _build_file_block(self, source_path: Path) -> dict[str, Any]:
        if source_path.suffix.lower() in IMAGE_EXTENSIONS:
            return super()._build_file_block(source_path)
        data = base64.b64encode(source_path.read_bytes()).decode("ascii")
        return {"type": "file_url", "file_url": {"url": f"data:application/pdf;base64,{data}"}}


@register_provider("glm_deepinfra_extract")
class GLMDeepInfraExtractProvider(ChatExtractProvider):
    DEFAULT_MODEL = _DEEPINFRA_GLM_5_3_FLASH_MODEL
    DEFAULT_MAX_TOKENS = 1_048_576
    LABEL = "glm_deepinfra"
    BASE_URL = _DEEPINFRA_BASE_URL
    API_KEY_ENV = "DEEPINFRA_API_KEY"
    RATES = _GLM_DEEPINFRA_EXTRACT_PRICING_PER_M
    PRICING_BASIS = "glm_5_3_flash_deepinfra"
    PAGE_DPI = 150

    def _context_headroom(
        self,
        error: Exception,
        messages: list[dict[str, Any]],
        budget: ExecutionBudget,
    ) -> tuple[int, bool] | None:
        if not isinstance(error, BadRequestError):
            return None
        remaining = super()._context_headroom(error, messages, budget)
        if remaining is not None or self._base_url.rstrip("/") != _DEEPINFRA_BASE_URL:
            return remaining
        if not re.search(r"context (?:window|length)|maximum sequence length", error.message, re.IGNORECASE):
            return None
        # DeepInfra's /v1/tokenize accepts the original multimodal chat messages
        # and reports both count and max_model_len. Include the assistant header.
        counts = self._client.post(
            "https://api.deepinfra.com/v1/tokenize",
            cast_to=object,
            body={"model": self._model, "messages": messages, "add_generation_prompt": True},
            options={"timeout": min(self._api_timeout_s, budget.remaining())},
        )
        if not isinstance(counts, dict):
            raise ProviderPermanentError("Expected a token count object from DeepInfra")
        return int(counts["max_model_len"]) - int(counts["count"]), True
