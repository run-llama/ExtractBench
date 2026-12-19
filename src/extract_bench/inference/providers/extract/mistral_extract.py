"""Stream schema-constrained extraction from Mistral 5 Flash and Nano."""

import base64
import os
from pathlib import Path
from typing import Any

from extract_bench.data.pdf_preflight import FIFTY_MB
from extract_bench.inference.providers.base import ProviderConfigError, ProviderPermanentError
from extract_bench.inference.providers.extract.direct_model_utils import IMAGE_EXTENSIONS
from extract_bench.inference.providers.extract.glm_zai_extract import GLMZaiExtractProvider
from extract_bench.inference.providers.registry import register_provider

_MISTRAL_BASE_URL = "https://api.mistral.ai/v1"

# Preview list rates in USD per million tokens (input, cached input, output).
# Source: https://mistral.ai/news/mistral-5/ (2026-12-17).
_MISTRAL_PRICING_PER_M: dict[str, tuple[float, float, float]] = {
    "mistral-5-0-flash": (0.21, 0.025, 0.60),
    "mistral-5-0-nano": (0.105, 0.0125, 0.30),
}


@register_provider("mistral_extract")
class MistralExtractProvider(GLMZaiExtractProvider):
    """One-shot extraction from original documents through Mistral Chat Completions."""

    DEFAULT_MODEL = "mistral-5-0-flash"
    DEFAULT_MAX_TOKENS = None
    # Mistral 5 controls the sampling temperature through reasoning_effort.
    DEFAULT_TEMPERATURE = None
    _provider_label = "mistral"
    _fit_document = False
    # Document QnA shares Mistral OCR's raw PDF size limit.
    _pdf_max_bytes = FIFTY_MB
    _allow_arithmetic_pdf = True

    def __init__(self, provider_name: str, base_config: dict[str, Any] | None = None) -> None:
        config = {} if base_config is None else dict(base_config)
        api_key = config.get("api_key") or os.getenv("MISTRAL_API_KEY")
        if api_key is None or api_key == "":
            raise ProviderConfigError(
                "Mistral API key is required. Set MISTRAL_API_KEY or pass api_key in base_config."
            )
        config["api_key"] = api_key
        config.setdefault("base_url", _MISTRAL_BASE_URL)
        super().__init__(provider_name, config)

    def _build_file_block(self, source_path: Path) -> dict[str, Any]:
        extension = source_path.suffix.lower()
        if extension == ".pdf":
            encoded = base64.b64encode(source_path.read_bytes()).decode("ascii")
            return {"type": "document_url", "document_url": f"data:application/pdf;base64,{encoded}"}
        if extension not in IMAGE_EXTENSIONS:
            raise ProviderPermanentError(f"Expected a PDF or image, got {source_path.suffix}")
        return super()._build_file_block(source_path)

    def _build_prompt(self, schema: dict[str, Any], compact: bool) -> str:
        return self._user_instruction

    def _response_format(self, schema: dict[str, Any]) -> dict[str, Any]:
        return {
            "type": "json_schema",
            "json_schema": {"name": "document_extraction", "schema": schema, "strict": True},
        }

    def _extra_request_kwargs(self) -> dict[str, Any]:
        return {"extra_headers": {"Accept": "text/event-stream"}}

    @staticmethod
    def _pricing_for_model(model: str) -> tuple[float, float, float]:
        if model not in _MISTRAL_PRICING_PER_M:
            raise ProviderConfigError(f"No Mistral extraction pricing for model {model!r}")
        return _MISTRAL_PRICING_PER_M[model]

    def _pricing_snapshot(self) -> dict[str, Any]:
        return {
            "pricing_basis": "mistral_5_preview_list",
            "input_price_per_1m": self._input_price_per_1m,
            "cached_input_price_per_1m": self._cached_input_price_per_1m,
            "output_price_per_1m": self._output_price_per_1m,
        }
