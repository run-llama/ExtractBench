"""Provider for the MindCaten extraction API.

The API takes a PDF and a JSON Schema and returns JSON that fits the schema, with one
citation per delivered value: the page and, where the API has them, a bounding box
and the quoted text. The provider sends the PDF with the schema, unmodified, in one request that starts an
extraction job (``POST /v1/extractions`` with ``file`` and ``schema``), and polls
the job (``GET /v1/extractions/{id}``). A job reports the pages it read and its cost.

Environment: ``MINDCATEN_API_KEY`` and ``MINDCATEN_API_URL`` (the API's base URL).
"""

from __future__ import annotations

import json
import math
import os
from datetime import datetime
from pathlib import Path
from time import monotonic
from typing import Any

import requests

from extract_bench.inference.cost_accounting import record_response_cost
from extract_bench.inference.cost_contract import (
    COMPLETE,
    COST_ACCOUNTING,
    COST_PER_PAGE_USD,
    COST_USD,
    KNOWN_COST_USD,
    RAW_COST_COMPLETE,
)
from extract_bench.inference.events import emit_provider_event
from extract_bench.inference.limits import execution_budget
from extract_bench.inference.providers.base import (
    Provider,
    ProviderConfigError,
    ProviderPermanentError,
    ProviderRateLimitError,
    ProviderTransientError,
)
from extract_bench.inference.providers.registry import register_provider
from extract_bench.schemas.extract_output import ExtractOutput, FieldCitation
from extract_bench.schemas.pipeline import PipelineSpec
from extract_bench.schemas.pipeline_io import (
    InferenceRequest,
    InferenceResult,
    RawInferenceResult,
)
from extract_bench.schemas.product import ProductType

API_KEY_ENV = "MINDCATEN_API_KEY"
API_URL_ENV = "MINDCATEN_API_URL"
HTTP_TIMEOUT_S = 120.0
UPLOAD_TIMEOUT_S = 600.0
POLL_TIMEOUT_S = 30.0
# A job exists once it is created: a runner retry would start and bill a second one,
# so errors while polling it are ridden out here for as long as they last this many
# seconds in a row. The wait is part of the document's measured latency.
MAX_POLL_OUTAGE_S = 600.0
PENDING_JOB_STATUSES = frozenset({"queued", "running"})


class _ApiError(Exception):
    def __init__(self, status: int | None, message: str) -> None:
        super().__init__(message)
        self.status = status


def _coco_bbox(raw: Any) -> list[float] | None:
    """A normalized top-left ``[x, y, width, height]`` box, or None when it is not one."""
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        return None
    if not all(not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v) for v in raw):
        return None
    x, y, width, height = (float(v) for v in raw)
    if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 and width > 0.0 and height > 0.0):
        return None
    return [round(x, 6), round(y, 6), round(min(width, 1.0 - x), 6), round(min(height, 1.0 - y), 6)]


def _citations(raw: Any) -> list[FieldCitation]:
    """Citations from ``[{"field_path": "rows[0].name", "page": 3, "bbox": [x, y, w, h], "reference_text": "..."}]``.

    The API's field paths are the scorer's: dotted, with bracketed row indexes. An entry
    without a path or with a page that is not a positive integer is skipped.
    """
    citations: list[FieldCitation] = []
    for entry in raw if isinstance(raw, list) else []:
        if not isinstance(entry, dict) or not isinstance(entry.get("field_path"), str) or not entry["field_path"]:
            continue
        page = entry.get("page")
        if isinstance(page, bool) or not isinstance(page, int) or page < 1:
            continue
        text = entry.get("reference_text")
        citations.append(
            FieldCitation(
                field_path=entry["field_path"],
                page=page,
                bbox=_coco_bbox(entry.get("bbox")),
                reference_text=text if isinstance(text, str) else None,
                source="mindcaten",
            )
        )
    return citations


def _cost(job: dict[str, Any]) -> float | None:
    usage = job.get("usage")
    cost = usage.get("cost_usd") if isinstance(usage, dict) else None
    if isinstance(cost, bool) or not isinstance(cost, (int, float)) or not math.isfinite(cost) or cost < 0:
        return None
    return float(cost)


@register_provider("mindcaten")
class MindCatenExtractProvider(Provider):
    """The MindCaten extraction API over REST.

    Config keys (``base_config``): ``poll_interval``.
    """

    def __init__(self, provider_name: str, base_config: dict[str, Any] | None = None) -> None:
        super().__init__(provider_name, base_config)
        api_key = os.getenv(API_KEY_ENV)
        if not api_key:
            raise ProviderConfigError(f"{API_KEY_ENV} environment variable is required for the mindcaten provider.")
        api_url = (os.getenv(API_URL_ENV) or "").strip().rstrip("/")
        if not api_url.startswith(("https://", "http://")):
            raise ProviderConfigError(f"{API_URL_ENV} environment variable must hold the API's base URL.")
        self._api_url = api_url
        self._session = requests.Session()
        self._session.headers.update({"Authorization": f"Bearer {api_key}"})
        self._started: dict[str, datetime] = {}  # example_id -> first attempt's start

    def _request(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        url = f"{self._api_url}{path}"
        kwargs.setdefault("timeout", HTTP_TIMEOUT_S)
        try:
            response = self._session.request(method, url, **kwargs)
        except requests.RequestException as exc:
            raise _ApiError(None, f"{method} {path}: {type(exc).__name__}") from exc
        try:
            data = response.json()
        except ValueError:
            data = None
        if response.ok and isinstance(data, dict):
            return data
        error = data.get("error") if isinstance(data, dict) else None
        detail = error.get("message") if isinstance(error, dict) else None
        raise _ApiError(
            response.status_code, f"{method} {path}: HTTP {response.status_code}: {detail or response.text[:500]}"
        )

    def _start_job(self, file_path: Path, schema: dict[str, Any]) -> dict[str, Any]:
        try:
            return self._request(
                "POST",
                "/v1/extractions",
                data={"schema": json.dumps(schema)},
                files={"file": (file_path.name, file_path.read_bytes(), "application/pdf")},
                timeout=UPLOAD_TIMEOUT_S,
            )
        except _ApiError as exc:
            # Safe for the runner to retry: a 429 (the queue is full) and a 503 (the
            # service is stopping) come before a job is made.
            if exc.status == 429:
                raise ProviderRateLimitError(f"Rate limited starting the job: {exc}") from exc
            if exc.status == 503:
                raise ProviderTransientError(f"Transient error starting the job: {exc}") from exc
            # A job may have started (and would be billed twice by a retry).
            raise ProviderPermanentError(f"Starting the job failed, not retried: {exc}") from exc

    def _cancel_job(self, job_id: str) -> None:
        try:
            self._request("POST", f"/v1/extractions/{job_id}/cancel")
        except _ApiError:
            pass  # best effort: the deadline has already failed the document

    def _wait_for_job(self, job: dict[str, Any]) -> dict[str, Any]:
        budget = execution_budget()
        failing_since: float | None = None
        try:
            while job.get("status") in PENDING_JOB_STATUSES:
                budget.wait(self._poll_interval)
                try:
                    job = self._request("GET", f"/v1/extractions/{job['id']}", timeout=POLL_TIMEOUT_S)
                    failing_since = None
                except _ApiError as exc:
                    transient = exc.status is None or exc.status == 429 or exc.status >= 500
                    now = monotonic()
                    if failing_since is None:
                        failing_since = now
                    if not transient or now - failing_since >= MAX_POLL_OUTAGE_S:
                        self._cancel_job(job["id"])
                        raise ProviderPermanentError(
                            f"Polling job {job['id']} failed: {exc}", job_id=job["id"]
                        ) from exc
        except TimeoutError:
            self._cancel_job(job["id"])
            raise
        if job.get("status") != "completed":
            # A job that ran was billed for what it did, and the service has already tried
            # again where that could help: a second job would bill the document twice.
            cost = _cost(job)
            record_response_cost(cost, job.get("usage") or {}, component_id=f"mindcaten/extract/{job['id']}")
            raw_error = job.get("error")
            error: dict[str, Any] = raw_error if isinstance(raw_error, dict) else {}
            raise ProviderPermanentError(
                f"Job {job['id']} {job.get('status')} ({error.get('code')}): {error.get('message')}",
                job_id=job["id"],
                debug_payload={
                    "job": {k: v for k, v in job.items() if k != "result"},
                    COST_ACCOUNTING: {KNOWN_COST_USD: cost, COMPLETE: cost is not None},
                },
            )
        return job

    def run_inference(self, pipeline: PipelineSpec, request: InferenceRequest) -> RawInferenceResult:
        if request.product_type != ProductType.EXTRACT:
            raise ProviderPermanentError(f"mindcaten provider only supports EXTRACT, got {request.product_type.value}")
        if not request.schema_override:
            raise ProviderPermanentError("mindcaten provider requires schema_override (the document's JSON Schema)")
        file_path = Path(request.source_file_path)
        if not file_path.is_file():
            raise ProviderPermanentError(f"Source file not found: {file_path}")

        # A retry keeps the first attempt's start, so latency covers every attempt.
        started_at = self._started.setdefault(request.example_id, datetime.now())
        try:
            job = self._start_job(file_path, request.schema_override)
        except (ProviderTransientError, ProviderRateLimitError) as exc:
            # No job was made: nothing was billed.
            exc.debug_payload = {**(exc.debug_payload or {}), COST_ACCOUNTING: {KNOWN_COST_USD: 0.0, COMPLETE: True}}
            raise
        emit_provider_event("vendor.job_created", provider="mindcaten", stage="extract", job_id=job["id"])
        # Its bill is unknown until it ends, but its ID is on disk from now on: a job
        # that runs on after an interrupted run can still be found and reconciled.
        record_response_cost(None, {}, component_id=f"mindcaten/extract/{job['id']}")
        job = self._wait_for_job(job)
        self._started.pop(request.example_id, None)
        completed_at = datetime.now()
        emit_provider_event("stage.completed", provider="mindcaten", stage="extract", job_id=job["id"], raw_output=job)

        raw_usage = job.get("usage")
        usage: dict[str, Any] = raw_usage if isinstance(raw_usage, dict) else {}
        cost = _cost(job)
        pages = usage.get("pages")
        pages = pages if not isinstance(pages, bool) and isinstance(pages, int) and pages > 0 else None
        record_response_cost(cost, usage, component_id=f"mindcaten/extract/{job['id']}")
        raw_output: dict[str, Any] = {
            "job": job,
            "model": job.get("model"),
            COST_USD: cost,
            RAW_COST_COMPLETE: cost is not None,
        }
        if pages is not None:
            raw_output["num_pages"] = pages
            if cost is not None:
                raw_output[COST_PER_PAGE_USD] = cost / pages
        return RawInferenceResult(
            request=request,
            pipeline=pipeline,
            pipeline_name=pipeline.pipeline_name,
            product_type=request.product_type,
            raw_output=raw_output,
            started_at=started_at,
            completed_at=completed_at,
            latency_in_ms=int((completed_at - started_at).total_seconds() * 1000),
        )

    def normalize(self, raw_result: RawInferenceResult) -> InferenceResult:
        raw_job = raw_result.raw_output.get("job")
        job: dict[str, Any] = raw_job if isinstance(raw_job, dict) else {}
        raw = job.get("result")
        result: dict[str, Any] = raw if isinstance(raw, dict) else {}
        extracted = result.get("data")
        if not isinstance(extracted, dict):
            raise ProviderPermanentError(f"Job {job.get('id')} returned no JSON object: {extracted!r:.200}")
        output = ExtractOutput(
            example_id=raw_result.request.example_id,
            pipeline_name=raw_result.pipeline_name,
            extracted_data=extracted,
            field_citations=_citations(result.get("citations")),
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
