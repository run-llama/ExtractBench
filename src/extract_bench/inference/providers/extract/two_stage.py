"""Compose a document parser and a schema-guided text extractor in Python."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

from extract_bench.inference.cost_accounting import preserve_cost_on_error, record_response_cost, validate_cost
from extract_bench.inference.cost_contract import (
    COST_PER_PAGE_USD,
    COST_USD,
    EXTRACT_COST_USD,
    PARSE_COST_USD,
    RAW_COST_COMPLETE,
)
from extract_bench.inference.events import disallow_callback_billing
from extract_bench.inference.limits import execution_budget
from extract_bench.inference.providers.base import Provider, ProviderPermanentError
from extract_bench.inference.providers.extract.direct_model_utils import (
    enforce_response_deadline,
    normalize_extract_result,
)
from extract_bench.schemas.extract_output import FieldCitation
from extract_bench.schemas.pipeline import PipelineSpec
from extract_bench.schemas.pipeline_io import InferenceRequest, InferenceResult, RawInferenceResult
from extract_bench.schemas.product import ProductType


@dataclass(frozen=True)
class ParsedDocument:
    """One Markdown string per source page, including blanks, in document order."""

    pages: Sequence[str]
    cost_usd: float | None


@dataclass(frozen=True)
class Extraction:
    data: Mapping[str, object]
    cost_usd: float | None
    field_citations: Sequence[FieldCitation] = ()


class TwoStageExtractProvider(Provider):
    """Callbacks handle input limits and retries and return a single cost per stage."""

    retries_transient_errors = False

    def __init__(
        self,
        parser: Callable[[Path], ParsedDocument],
        extractor: Callable[[str, Mapping[str, object]], Extraction],
    ) -> None:
        super().__init__("two_stage_extract")
        self._parse = parser
        self._extract = extractor

    def run_inference(self, pipeline: PipelineSpec, request: InferenceRequest) -> RawInferenceResult:
        if request.product_type != ProductType.EXTRACT or request.schema_override is None:
            raise ProviderPermanentError("Two-stage extraction requires an Extract request with a JSON schema.")

        started_at = datetime.now(UTC)
        start = perf_counter()
        budget = execution_budget()
        budget.remaining()
        with disallow_callback_billing():
            parsed = self._parse(Path(request.source_file_path))
        validate_cost(parsed.cost_usd)
        record_response_cost(parsed.cost_usd, {}, component_id="parse")
        if isinstance(parsed.pages, str) or not any(page.strip() != "" for page in parsed.pages):
            raise ProviderPermanentError("Expected a sequence of Markdown pages with at least one nonblank page.")
        text = "\n\n".join(f"<!-- Page {number} -->\n\n{page}" for number, page in enumerate(parsed.pages, start=1))
        budget.remaining()
        with disallow_callback_billing():
            extracted = self._extract(text, request.schema_override)
        validate_cost(extracted.cost_usd)
        record_response_cost(extracted.cost_usd, {}, component_id="extract")

        charges = [cost for cost in (parsed.cost_usd, extracted.cost_usd) if cost is not None]
        subtotal = sum(charges) if len(charges) > 0 else None
        validate_cost(subtotal)
        complete = parsed.cost_usd is not None and extracted.cost_usd is not None
        raw: dict[str, object] = {
            "data": dict(extracted.data),
            "field_citations": [citation.model_dump(mode="json") for citation in extracted.field_citations],
            "num_pages": len(parsed.pages),
            PARSE_COST_USD: parsed.cost_usd,
            EXTRACT_COST_USD: extracted.cost_usd,
            COST_USD: subtotal,
            RAW_COST_COMPLETE: complete,
        }
        if complete and subtotal is not None:
            raw[COST_PER_PAGE_USD] = subtotal / len(parsed.pages)
        with preserve_cost_on_error(raw):
            enforce_response_deadline(budget)
        return RawInferenceResult(
            request=request,
            pipeline=pipeline,
            pipeline_name=pipeline.pipeline_name,
            product_type=request.product_type,
            raw_output=raw,
            started_at=started_at,
            completed_at=datetime.now(UTC),
            latency_in_ms=int((perf_counter() - start) * 1000),
        )

    def normalize(self, raw_result: RawInferenceResult) -> InferenceResult:
        return normalize_extract_result(raw_result)
