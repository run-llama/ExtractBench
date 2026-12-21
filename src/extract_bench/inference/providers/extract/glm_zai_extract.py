"""GLM on z.ai accepts PDF bytes."""

import base64
from pathlib import Path
from typing import Any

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
