"""Pluggable parse-stage text sources for two-stage (parse → text extract) pipelines.

Two-stage direct-model extraction first converts the document into text via a
parse stage, then sends that text (instead of the raw file) to the model's
structured-output endpoint. The parse stage is pluggable so future experiments
can swap the parsing approach per-pipeline without touching the model
providers: implement ``ParseTextSource`` and route a new ``type`` value to it
in ``create_parse_text_source``.

Pipeline config shape (under the extract provider's ``parse_source`` key)::

    {"type": "llamaparse", "tier": "agentic", "version": "latest", ...}

Every key besides ``type`` is forwarded to the underlying parse provider's
base_config, so LlamaParse options (``api_key``,
``processing_options``, ...) work unchanged.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

from extract_bench.inference.cost_accounting import preserve_cost_on_error, record_response_cost
from extract_bench.inference.cost_contract import (
    COMPLETE,
    COST_ACCOUNTING,
    COST_USD,
    KNOWN_COST_USD,
    PARSE_JOB_ID,
    RAW_COST_COMPLETE,
)
from extract_bench.inference.providers.base import (
    ProviderConfigError,
    ProviderPermanentError,
)
from extract_bench.schemas.parse_output import ParseOutput
from extract_bench.schemas.pipeline import PipelineSpec
from extract_bench.schemas.pipeline_io import InferenceRequest
from extract_bench.schemas.product import ProductType


class CostedError(Protocol):
    debug_payload: dict[str, Any] | None


@dataclass
class ParsedDocumentText:
    """Text rendering of a parsed document plus parse-stage accounting."""

    text: str
    num_pages: int
    parse_cost_usd: float | None
    metadata: dict[str, Any] = field(default_factory=dict)
    cost_complete: bool = True

    def add_extract_cost(self, raw_output: dict[str, Any]) -> float | None:
        """Combine known stage charges, retaining whether both stages are priced."""
        extract_cost = raw_output.get(COST_USD)
        raw_output[RAW_COST_COMPLETE] = (
            self.cost_complete
            and self.parse_cost_usd is not None
            and extract_cost is not None
            and raw_output.get(RAW_COST_COMPLETE, True)
        )
        known = [cost for cost in (self.parse_cost_usd, extract_cost) if cost is not None]
        return sum(known) if len(known) > 0 else None

    def add_error_cost(self, error: CostedError) -> None:
        snapshot = (error.debug_payload or {}).get(COST_ACCOUNTING, {})
        raw = {COST_USD: snapshot.get(KNOWN_COST_USD), RAW_COST_COMPLETE: snapshot.get(COMPLETE, False)}
        known_cost = self.add_extract_cost(raw)
        error.debug_payload = {
            **(error.debug_payload or {}),
            "parse_metadata": self.metadata,
            COST_ACCOUNTING: {KNOWN_COST_USD: known_cost, COMPLETE: raw[RAW_COST_COMPLETE]},
        }


class ParseTextSource(Protocol):
    """Parse stage interface: document file → text for the extract model."""

    def parse(self, request: InferenceRequest) -> ParsedDocumentText: ...


def render_paged_markdown(pages: list[tuple[int, str]]) -> str:
    """Join per-page markdown with explicit page markers.

    ``pages`` is a list of ``(page_number, markdown)`` with 1-based page
    numbers. HTML-comment markers keep pagination visible to the model without
    colliding with document content rendered as markdown headings.
    """
    return "\n\n".join(f"<!-- Page {page_num} -->\n\n{markdown.strip()}" for page_num, markdown in pages)


class LlamaParseTextSource:
    """Runs LlamaParse and renders the result as per-page markdown."""

    DEFAULT_PARSE_CONFIG: Mapping[str, str] = {
        "tier": "agentic",
        "version": "latest",
    }

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self._parse_config: dict[str, Any] = {**self.DEFAULT_PARSE_CONFIG, **(config or {})}

    @property
    def parse_config(self) -> dict[str, Any]:
        return dict(self._parse_config)

    def parse(self, request: InferenceRequest) -> ParsedDocumentText:
        # Imported here so constructing extract providers doesn't require the
        # llama-cloud SDK unless the parsed_text input mode is actually used.
        from extract_bench.inference.providers.parse.llamaparse import LlamaParseProvider

        parse_provider = LlamaParseProvider("llamaparse", base_config=self.parse_config)
        parse_pipeline = PipelineSpec(
            pipeline_name="parsed_text_source__llamaparse",
            provider_name="llamaparse",
            product_type=ProductType.PARSE,
            config=self.parse_config,
        )
        parse_request = InferenceRequest(
            example_id=request.example_id,
            source_file_path=request.source_file_path,
            product_type=ProductType.PARSE,
        )
        raw_parse = parse_provider.run_inference(parse_pipeline, parse_request)
        raw_output = raw_parse.raw_output
        job_id = raw_output.get("job_id")
        record_response_cost(
            raw_output.get(COST_USD),
            {PARSE_JOB_ID: job_id},
            complete=raw_output.get(RAW_COST_COMPLETE, raw_output.get(COST_USD) is not None),
            component_id=f"llamaparse/{job_id}" if job_id is not None else None,
        )
        with preserve_cost_on_error(raw_output):
            parse_result = parse_provider.normalize(raw_parse)
            parse_output = parse_result.output
            if not isinstance(parse_output, ParseOutput):
                raise ProviderPermanentError(
                    f"LlamaParseTextSource: expected ParseOutput from LlamaParse, got {type(parse_output).__name__}."
                )

            page_texts = [(p.page_index + 1, p.markdown) for p in parse_output.pages]
            if any(markdown.strip() for _, markdown in page_texts):
                text = render_paged_markdown(page_texts)
            elif parse_output.markdown.strip():
                text = parse_output.markdown
            else:
                raise ProviderPermanentError(
                    f"LlamaParseTextSource: parse produced no text for {request.example_id} — nothing to extract from."
                )

            num_pages = int(raw_output.get("num_pages") or len(parse_output.pages))
            metadata: dict[str, Any] = {
                "type": "llamaparse",
                "tier": self._parse_config.get("tier"),
                "version": self._parse_config.get("version"),
                "num_pages": num_pages,
            }
            for key in ("job_id", "credits_used"):
                if raw_output.get(key) is not None:
                    metadata[key] = raw_output[key]

            return ParsedDocumentText(
                text=text,
                num_pages=num_pages,
                parse_cost_usd=raw_output.get(COST_USD),
                cost_complete=raw_output.get(RAW_COST_COMPLETE, raw_output.get(COST_USD) is not None),
                metadata=metadata,
            )


def create_parse_text_source(config: dict[str, Any] | None) -> ParseTextSource:
    """Build a ``ParseTextSource`` from pipeline config (default: LlamaParse agentic)."""
    cfg = dict(config or {})
    source_type = cfg.pop("type", "llamaparse")
    if source_type == "llamaparse":
        return LlamaParseTextSource(cfg)
    raise ProviderConfigError(
        f"Unknown parse_source type {source_type!r}. Available: 'llamaparse'. "
        "Add new types in parsed_text_source.create_parse_text_source."
    )
