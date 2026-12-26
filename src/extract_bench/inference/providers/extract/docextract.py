"""Client for a single self-hosted docextract worker. See docs/pipelines.md."""

import base64
import os
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import requests

from extract_bench.inference.limits import execution_budget
from extract_bench.inference.providers.base import Provider, ProviderConfigError, ProviderPermanentError
from extract_bench.inference.providers.registry import register_provider
from extract_bench.schemas.extract_output import ExtractOutput
from extract_bench.schemas.pipeline import PipelineSpec
from extract_bench.schemas.pipeline_io import InferenceRequest, InferenceResult, RawInferenceResult
from extract_bench.schemas.product import ProductType

# https://github.com/RohithReddy20/docextract
SERVER_REVISION = "b60a8586ce171f386c0b14d113f1b9e3b0022a8e"


@register_provider("docextract")
class DocextractProvider(Provider):
    """Send only the PDF and the original schema. Queue time and OCR count toward latency."""

    retries_transient_errors = False

    def run_inference(self, pipeline: PipelineSpec, request: InferenceRequest) -> RawInferenceResult:
        started_at = datetime.now(UTC)
        start = time.monotonic()
        budget = execution_budget()
        endpoint = os.environ.get(pipeline.config["endpoint_env_var"])
        if not endpoint:
            raise ProviderConfigError("Set DOCEXTRACT_SERVER_URL to the running docextract server")
        if request.product_type != ProductType.EXTRACT or request.input_files or request.schema_override is None:
            raise ProviderPermanentError("docextract requires one PDF and its original schema")
        pdf = Path(request.source_file_path).read_bytes()
        payload: dict[str, Any] = {"pdf": base64.b64encode(pdf).decode("ascii"), "schema": request.schema_override}
        try:
            reply = requests.post(
                endpoint.rstrip("/") + "/extract", json=payload, timeout=budget.remaining(), allow_redirects=False
            )
            reply.raise_for_status()
            raw = reply.json()
        except requests.RequestException as exc:
            raise ProviderPermanentError(f"docextract request failed ({type(exc).__name__})") from exc
        if not isinstance(raw, dict) or raw.get("revision") != SERVER_REVISION:
            raise ProviderConfigError(f"Expected docextract revision {SERVER_REVISION}")
        budget.remaining()
        return RawInferenceResult(
            request=request,
            pipeline=pipeline,
            pipeline_name=pipeline.pipeline_name,
            product_type=request.product_type,
            raw_output=raw,
            started_at=started_at,
            completed_at=datetime.now(UTC),
            latency_in_ms=round((time.monotonic() - start) * 1000),
        )

    def normalize(self, raw_result: RawInferenceResult) -> InferenceResult:
        raw = raw_result.raw_output
        output = ExtractOutput(
            example_id=raw_result.request.example_id,
            pipeline_name=raw_result.pipeline_name,
            extracted_data=raw["data"],
            field_citations=raw["citations"],
        )
        return InferenceResult(
            request=raw_result.request,
            pipeline_name=raw_result.pipeline_name,
            product_type=raw_result.product_type,
            raw_output=raw,
            output=output,
            started_at=raw_result.started_at,
            completed_at=raw_result.completed_at,
            latency_in_ms=raw_result.latency_in_ms,
        )
