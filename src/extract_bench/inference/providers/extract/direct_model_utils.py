"""Shared helpers for model-native direct extraction providers."""

from __future__ import annotations

import copy
import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from extract_bench.inference.agents.meter import token_cost
from extract_bench.inference.cost_contract import (
    COST_PER_PAGE_USD,
    COST_USD,
    EXTRACT_COST_USD,
    PARSE_COST_USD,
    RAW_COST_COMPLETE,
    USAGE,
    CostInfo,
)
from extract_bench.inference.limits import ExecutionBudget
from extract_bench.inference.providers.base import ProviderConfigError, ProviderPermanentError
from extract_bench.schemas.extract_output import ExtractOutput, FieldCitation
from extract_bench.schemas.pipeline_io import InferenceResult, RawInferenceResult
from extract_bench.schemas.product import ProductType
from extract_bench.utils.model_prices import PricePlan

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
}

DEFAULT_SYSTEM_PROMPT = (
    "You are extracting structured data from a document according to the "
    "provided JSON schema. Return only the JSON that matches the schema. Use "
    "null for fields not present in the document. When the schema includes a "
    "list field, populate every relevant row visible in the document - do not "
    "return an empty list when rows are present."
)

DEFAULT_USER_INSTRUCTION = (
    "Extract every field from the attached document according to the schema. "
    "Return JSON only. Use null for fields not present in the document. "
    "Whenever the schema declares a list field, enumerate every row visible in "
    "the document - do not collapse rows or return an empty list when rows are "
    "present."
)


def reprice_direct_usage(
    costs: CostInfo,
    config: Mapping[str, Any],
    plan: PricePlan | None,
    *,
    input_includes_cache: bool = True,
) -> CostInfo:
    """Apply the request's per-million rates, preserving explicit flat-rate overrides."""
    usage = costs[USAGE]
    if usage is None:
        return costs
    # Older SDK snapshots serialize absent optional counters as null.
    usage = {key: value for key, value in usage.items() if value is not None}
    cached = usage.get("cached_input_tokens", 0)
    writes = usage.get("cache_write_input_tokens", 0)
    # Anthropic reports uncached input. Gemini and OpenAI include cache hits in the prompt.
    prompt = usage.get("input_tokens", 0)
    if input_includes_cache:
        short = usage.get("cache_write_30m_input_tokens", writes)
        extended = usage.get("cache_write_12h_input_tokens", 0)
        extended_key = "write_12h"
    else:
        prompt += cached + writes
        short = usage.get("cache_write_5m_input_tokens", writes)
        extended = usage.get("cache_write_1h_input_tokens", 0)
        extended_key = "write_hour"
    regular = prompt - cached - writes
    generated = usage.get("output_tokens", 0) + usage.get("thinking_tokens", 0)
    rates = dict(plan.single_request_rates(prompt)) if plan is not None else {}
    if "input_price_per_1m" in config:
        flat = float(config["input_price_per_1m"])
        rates.update(input=flat, cached=flat, write=flat, **{extended_key: flat})
    if "cached_input_price_per_1m" in config:
        rates["cached"] = float(config["cached_input_price_per_1m"])
    if "output_price_per_1m" in config:
        rates["output"] = float(config["output_price_per_1m"])
    counts = {"input": regular, "cached": cached, "output": generated}
    if short > 0:
        counts["write"] = short
    if extended > 0:
        counts[extended_key] = extended
    if "input_tokens" not in usage or "output_tokens" not in usage:
        costs[RAW_COST_COMPLETE] = False
    if (
        ("input_tokens" not in usage and "output_tokens" not in usage)
        or min(counts.values()) < 0
        or short + extended != writes
        or not counts.keys() <= rates.keys()
    ):
        costs[COST_USD] = costs[PARSE_COST_USD]
        if EXTRACT_COST_USD in costs:
            costs[EXTRACT_COST_USD] = None
        costs[COST_PER_PAGE_USD] = None
        costs[RAW_COST_COMPLETE] = False
        return costs

    cost = float(token_cost(counts, rates)) if sum(counts.values()) > 0 else 0.0
    if costs[PARSE_COST_USD] is not None or EXTRACT_COST_USD in costs:
        costs[EXTRACT_COST_USD] = cost
    if costs[PARSE_COST_USD] is not None:
        cost += costs[PARSE_COST_USD]
    costs[COST_USD] = cost
    if costs["num_pages"] > 0:
        costs[COST_PER_PAGE_USD] = cost / costs["num_pages"]
    costs["input_price_per_1m"] = rates["input"]
    costs["output_price_per_1m"] = rates["output"]
    if cached > 0 or "cached_input_price_per_1m" in config:
        costs["cached_input_price_per_1m"] = rates["cached"]
    return costs


def require_file_input(config: Mapping[str, object]) -> None:
    if config.get("input_mode", "file") != "file":
        raise ProviderConfigError("This provider only supports file input. Use TwoStageExtractProvider for text.")


def enforce_response_deadline(budget: ExecutionBudget) -> None:
    """Raise inside preserve_cost_on_error so a late answer retains its final bill."""
    try:
        budget.remaining()
    except TimeoutError as exc:
        raise ProviderPermanentError(str(exc)) from exc


def add_additional_properties_false(schema: dict[str, Any]) -> dict[str, Any]:
    """Return a schema with every object closed via ``additionalProperties: false``."""
    out = copy.deepcopy(schema)

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            if node.get("type") == "object" or "properties" in node:
                node["additionalProperties"] = False
                for value in (node.get("properties") or {}).values():
                    walk(value)
            if "items" in node:
                walk(node["items"])
            for key in ("anyOf", "oneOf", "allOf"):
                for branch in node.get(key, []) or []:
                    walk(branch)
            for key in ("$defs", "definitions"):
                for definition in (node.get(key) or {}).values():
                    walk(definition)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(out)
    return out


def force_all_properties_required(schema: dict[str, Any]) -> dict[str, Any]:
    """Mark every property on every object as ``required``.

    Anthropic's structured-output grammar compiler caps the number of
    optional properties per object at 24. Schemas that already union each
    property with ``null`` (the LlamaParse extraction convention) can sidestep
    this by listing every property as required; the model still returns
    ``null`` for fields absent from the document, just inside a non-optional
    slot.
    """
    out = copy.deepcopy(schema)

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            properties = node.get("properties")
            if isinstance(properties, dict) and properties:
                node["required"] = list(properties.keys())
                for value in properties.values():
                    walk(value)
            if "items" in node:
                walk(node["items"])
            for key in ("anyOf", "oneOf", "allOf"):
                for branch in node.get(key, []) or []:
                    walk(branch)
            for key in ("$defs", "definitions"):
                for definition in (node.get(key) or {}).values():
                    walk(definition)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(out)
    return out


def page_count(source_path: Path) -> int:
    """Return the direct-extract page count for an image/PDF source."""
    if source_path.suffix.lower() in IMAGE_EXTENSIONS:
        return 1
    try:
        from pypdf import PdfReader

        return len(PdfReader(str(source_path)).pages)
    except Exception:  # noqa: BLE001 - optional page counting runs after a paid response
        logger.warning("Could not count PDF pages in %s", source_path, exc_info=True)
        return 0


def normalize_extract_result(raw_result: RawInferenceResult) -> InferenceResult:
    """Normalize direct model extraction output into the shared ``ExtractOutput`` shape."""
    if raw_result.product_type != ProductType.EXTRACT:
        raise ProviderPermanentError(
            f"Direct extract normalization only supports EXTRACT, got {raw_result.product_type}"
        )

    output = ExtractOutput(
        task_type="extract",
        example_id=raw_result.request.example_id,
        pipeline_name=raw_result.pipeline_name,
        extracted_data=raw_result.raw_output.get("data") or {},
        field_citations=field_citations_from_raw(raw_result.raw_output),
    )

    return InferenceResult(
        request=raw_result.request,
        pipeline_name=raw_result.pipeline_name,
        product_type=raw_result.product_type,
        raw_output=raw_result.raw_output,
        output=output,
        started_at=raw_result.started_at,
        completed_at=raw_result.completed_at,
        latency_in_ms=raw_result.latency_in_ms,
    )


def field_citations_from_raw(raw_output: dict[str, Any]) -> list[FieldCitation]:
    """Read back citations a provider stashed in ``raw_output['field_citations']``.

    Direct model providers return no evidence unless they were run in evidence
    mode, in which case the citations are already normalized and only need
    re-hydrating into models here.
    """
    entries = raw_output.get("field_citations")
    if not isinstance(entries, list):
        return []
    citations: list[FieldCitation] = []
    for entry in entries:
        if isinstance(entry, FieldCitation):
            citations.append(entry)
        elif isinstance(entry, dict):
            citations.append(FieldCitation.model_validate(entry))
    return citations
