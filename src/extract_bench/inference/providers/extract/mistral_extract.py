"""Stream schema-constrained extraction from Mistral 5 Flash and Nano."""

import base64
from pathlib import Path
from typing import Any, override

from extract_bench.data.pdf_preflight import FIFTY_MB
from extract_bench.inference.providers.base import ProviderPermanentError
from extract_bench.inference.providers.extract.chat_extract import ChatExtractProvider
from extract_bench.inference.providers.extract.direct_model_utils import IMAGE_EXTENSIONS
from extract_bench.inference.providers.registry import register_provider
from extract_bench.utils.model_prices import MISTRAL_PER_M

_MISTRAL_BASE_URL = "https://api.mistral.ai/v1"


@register_provider("mistral_extract")
class MistralExtractProvider(ChatExtractProvider):
    """One-shot extraction from original documents through Mistral Chat Completions."""

    DEFAULT_MODEL = "mistral-5-0-flash"
    DEFAULT_MAX_TOKENS = None
    # Mistral 5 controls the sampling temperature through reasoning_effort.
    DEFAULT_TEMPERATURE = None
    LABEL = "mistral"
    RATES = MISTRAL_PER_M
    PRICING_BASIS = "mistral_5_preview_list"
    API_KEY_ENV = "MISTRAL_API_KEY"
    BASE_URL = _MISTRAL_BASE_URL
    _fit_document = False
    # Document QnA shares Mistral OCR's raw PDF size limit.
    _pdf_max_bytes = FIFTY_MB
    _allow_arithmetic_pdf = True

    def _build_file_block(self, source_path: Path) -> dict[str, Any]:
        extension = source_path.suffix.lower()
        if extension == ".pdf":
            encoded = base64.b64encode(source_path.read_bytes()).decode("ascii")
            return {"type": "document_url", "document_url": f"data:application/pdf;base64,{encoded}"}
        if extension not in IMAGE_EXTENSIONS:
            raise ProviderPermanentError(f"Expected a PDF or image, got {source_path.suffix}")
        return super()._build_file_block(source_path)

    @override
    def _build_prompt(self, schema: dict[str, Any], compact: bool) -> str:
        return self._user_instruction

    def _response_format(self, schema: dict[str, Any]) -> dict[str, Any]:
        return {
            "type": "json_schema",
            "json_schema": {"name": "document_extraction", "schema": schema, "strict": True},
        }

    def _extra_request_kwargs(self) -> dict[str, Any]:
        return {"extra_headers": {"Accept": "text/event-stream"}}
