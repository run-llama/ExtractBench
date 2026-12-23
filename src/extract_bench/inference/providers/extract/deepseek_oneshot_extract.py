"""Direct DeepSeek Flash with native document parsing or rendered pages."""

import logging
from contextlib import ExitStack, suppress
from functools import partial
from pathlib import Path
from typing import Any, cast

from openai import APIError
from openai.types import FilePurpose

from extract_bench.inference.cost_accounting import record_response_cost
from extract_bench.inference.cost_contract import (
    COMPLETE,
    COST_ACCOUNTING,
    COST_USD,
    EXTRACT_COST_USD,
    KNOWN_COST_USD,
    PARSE_COST_USD,
)
from extract_bench.inference.limits import execution_budget
from extract_bench.inference.providers.base import ProviderConfigError, ProviderError, ProviderPermanentError
from extract_bench.inference.providers.extract.chat_extract import ChatExtractProvider, _extraction_error
from extract_bench.inference.providers.extract.chat_stream import ChatTrace
from extract_bench.inference.providers.extract.direct_model_utils import page_count
from extract_bench.inference.providers.extract.input_fitting import fit_input
from extract_bench.inference.providers.registry import register_provider
from extract_bench.schemas.pipeline_io import InferenceRequest
from extract_bench.utils.model_prices import DEEPSEEK_BASE_URL, DEEPSEEK_FLASH_MODEL, DEEPSEEK_FLASH_PEAK

# https://api-docs.deepseek.com/quick_start/pricing/ (USD per 1,000 pages)
_PARSE_PER_1K = 0.225
_PURPOSE = "rich_layout_recognition"
_logger = logging.getLogger(__name__)


@register_provider("deepseek_oneshot_extract")
class DeepSeekOneshotExtractProvider(ChatExtractProvider):
    DEFAULT_MODEL = DEEPSEEK_FLASH_MODEL
    DEFAULT_MAX_TOKENS = 393_216
    BASE_URL = f"{DEEPSEEK_BASE_URL}/v1"
    API_KEY_ENV = "DEEPSEEK_API_KEY"
    RATES = {DEFAULT_MODEL: DEEPSEEK_FLASH_PEAK}
    PRICING_BASIS = "deepseek_flash_peak"
    LABEL = "deepseek"
    PAGE_DPI: int | None = 150

    def __init__(self, provider_name: str, base_config: dict[str, Any] | None = None) -> None:
        super().__init__(provider_name, base_config)
        thinking = self.base_config.get("thinking", "disabled")
        if thinking not in ("enabled", "disabled"):
            raise ProviderConfigError(f"Invalid thinking '{thinking}'. Must be 'enabled' or 'disabled'.")
        self._thinking: str = thinking

    def _extra_request_kwargs(self) -> dict[str, Any]:
        return {**super()._extra_request_kwargs(), "extra_body": {"thinking": {"type": self._thinking}}}

    def _cached_tokens(self, usage: Any) -> int:
        hit = getattr(usage, "prompt_cache_hit_tokens", None)
        return super()._cached_tokens(usage) if hit is None else int(hit)

    def _settings(self, cap: int | None) -> dict[str, Any]:
        return {**super()._settings(cap), "thinking": self._thinking}


@register_provider("deepseek_pdf_extract")
class DeepSeekPDFExtractProvider(DeepSeekOneshotExtractProvider):
    """Upload the PDF once. Output fitting reuses its ID and its paid parse."""

    BASE_URL = DEEPSEEK_BASE_URL
    PAGE_DPI = None

    def _extract(
        self,
        request: InferenceRequest,
        schema: dict[str, Any],
        cleanup: ExitStack,
        trace: ChatTrace | None,
    ) -> dict[str, Any]:
        path = Path(request.source_file_path)
        if path.suffix.lower() != ".pdf":
            return super()._extract(request, schema, cleanup, trace)
        raw = fit_input(
            schema,
            path,
            partial(self._upload_and_extract, cleanup, trace, known_pages=request.num_pages),
            pdf_max_bytes=100 * 1024 * 1024,
            retry_pdf_compression=True,
            fit_rejected_input=False,
        )
        # Deletion must not push a timely answer past the deadline. If already
        # late, preserve the prediction and leave timeout accounting to the runner.
        with suppress(TimeoutError):
            execution_budget().complete_inference()
        return raw

    def _delete_upload(self, file_id: str) -> None:
        try:
            # Only the HTTP status matters. A successful DELETE may have no JSON body.
            self._client.files.with_raw_response.delete(file_id, timeout=10)
        except APIError:
            _logger.warning("DeepSeek file deletion failed", exc_info=True)

    def _upload_and_extract(
        self,
        cleanup: ExitStack,
        trace: ChatTrace | None,
        schema: dict[str, Any],
        path: Path,
        compact: bool,
        *,
        known_pages: int | None,
    ) -> dict[str, Any]:
        # https://api-docs.deepseek.com/guides/document_parsing/
        # A successful upload is billable even when chat subsequently fails.
        pages = page_count(path, known_pages=known_pages)
        if not 0 < pages <= 1000:
            raise ProviderPermanentError(f"DeepSeek requires a PDF with 1–1,000 pages, got {pages}")
        budget = execution_budget()
        with path.open("rb") as pdf:
            uploaded = self._client.files.create(
                file=pdf, purpose=cast(FilePurpose, _PURPOSE), timeout=budget.remaining()
            )
        cleanup.callback(self._delete_upload, uploaded.id)
        fee = pages * _PARSE_PER_1K / 1000
        metadata = {"purpose": _PURPOSE, "price_per_1k_pages": _PARSE_PER_1K, "num_pages": pages}
        try:
            record_response_cost(fee, {"pages": pages}, component_id=f"{self.provider_name}/parse/{uploaded.id}")
            raw = self._call_api(schema, {"type": "file", "file_id": uploaded.id}, compact, trace=trace)
        except Exception as exc:
            error = exc if isinstance(exc, ProviderError) else _extraction_error(self.provider_name, exc)
            payload = error.debug_payload or {}
            charges = payload.get(COST_ACCOUNTING, {})
            error.debug_payload = {
                **payload,
                "parse_metadata": metadata,
                COST_ACCOUNTING: {
                    **charges,
                    KNOWN_COST_USD: fee + (charges.get(KNOWN_COST_USD) or 0),
                    COMPLETE: charges.get(COMPLETE, False),
                },
            }
            if error is exc:
                raise
            raise error from exc
        raw[PARSE_COST_USD] = fee
        raw[EXTRACT_COST_USD] = raw[COST_USD]
        raw[COST_USD] = fee + (raw[COST_USD] or 0)
        raw.update(parse_metadata=metadata, num_pages=pages)
        return raw
