"""Pulse structured extraction using API v2: Parse, then Extract.

Both submissions return a job id. Status and result reads use the endpoint
encoded in that id; completed result payloads carry per-request usage.
"""

import json
import os
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import requests

from extract_bench.inference.cost_contract import RAW_COST_COMPLETE
from extract_bench.inference.events import emit_provider_event
from extract_bench.inference.limits import EXTRACT_HARD_TIMEOUT_S
from extract_bench.inference.providers.base import (
    Provider,
    ProviderConfigError,
    ProviderError,
    ProviderPermanentError,
    ProviderRateLimitError,
    ProviderTransientError,
)
from extract_bench.inference.providers.extract.citations import _dedupe
from extract_bench.inference.providers.registry import register_provider
from extract_bench.schemas.extract_output import ExtractOutput, FieldCitation
from extract_bench.schemas.pipeline import PipelineSpec
from extract_bench.schemas.pipeline_io import (
    InferenceRequest,
    InferenceResult,
    RawInferenceResult,
)
from extract_bench.schemas.product import ProductType

_API_BASE_URL = "https://api.runpulse.com"
_API_VERSION = 2
_API_VERSION_KEY = "api_version"
_CREDIT_RATE_USD = 0.015
_NO_JOB_RETRY_CODES = frozenset(
    {"CAPACITY_EXCEEDED", "RATE_LIMIT_EXCEEDED", "FILE_DOWNLOAD_TIMEOUT", "FILE_SOURCE_UNAVAILABLE"}
)
_DEFAULT_REQUEST_TIMEOUT_SECONDS = EXTRACT_HARD_TIMEOUT_S
_DEFAULT_JOB_TIMEOUT_SECONDS = EXTRACT_HARD_TIMEOUT_S
_DEFAULT_RUN_TIMEOUT_SECONDS = EXTRACT_HARD_TIMEOUT_S
_POLL_RETRYABLE_STATUS_CODES = {404, 429, 500, 502, 503, 504}
_JOB_SUCCESS_STATUSES = {"completed"}
_JOB_FAILURE_STATUSES = {"failed", "canceled", "expired"}


@dataclass
class _AttemptControl:
    """Cancellation token and absolute budget for one runner attempt."""

    deadline: float
    cancelled: threading.Event = field(default_factory=threading.Event)


@dataclass(frozen=True)
class _PulseAnchorGroup:
    """Resolved multi-anchor scalar without a user-schema key collision."""

    boxes: tuple[dict[str, Any], ...]


@register_provider("pulse_extract")
class PulseExtractProvider(Provider):
    """Provider for Pulse structured extraction via REST.

    Extraction latency ends when the /extract result is received. The later
    parse-result download resolves citation IDs to Pulse-provided page and box
    coordinates for scoring; its duration is recorded separately as
    citation_download_latency_in_ms. Native per-field confidence scores are
    retained, including zero and fields without citation geometry. These
    pipelines use standard confidence; agentic confidence is not enabled.
    """

    CREDIT_RATE_USD = _CREDIT_RATE_USD

    def __init__(self, provider_name: str, base_config: dict[str, Any] | None = None):
        super().__init__(provider_name, base_config)

        api_key = self.base_config.get("api_key") or os.getenv("PULSE_API_KEY")
        if not api_key or not isinstance(api_key, str):
            raise ProviderConfigError(
                "Pulse API key is required. Set PULSE_API_KEY environment variable or pass api_key in base_config."
            )
        self._api_key = api_key

        raw_base_url = (
            self.base_config.get("base_url")
            or self.base_config.get("api_base_url")
            or os.getenv("PULSE_API_BASE_URL")
            or _API_BASE_URL
        )
        if not isinstance(raw_base_url, str) or not raw_base_url.strip():
            raise ProviderConfigError("Pulse base URL must be a non-empty string")
        self._api_base_url = raw_base_url.strip().rstrip("/")
        if self._api_base_url.endswith("/extract"):
            self._api_base_url = self._api_base_url[: -len("/extract")]

        self._model: str = self.base_config.get("model", "ultra-2")
        self._pages: str | None = self.base_config.get("pages")
        self._request_timeout = float(
            self.base_config.get(
                "request_timeout",
                self.base_config.get(
                    "timeout",
                    os.getenv("PULSE_REQUEST_TIMEOUT", _DEFAULT_REQUEST_TIMEOUT_SECONDS),
                ),
            )
        )
        self._job_timeout = float(
            self.base_config.get(
                "job_timeout",
                os.getenv("PULSE_JOB_TIMEOUT", _DEFAULT_JOB_TIMEOUT_SECONDS),
            )
        )
        poll_interval_env = os.getenv("PULSE_POLL_INTERVAL")
        if "poll_interval" not in self.base_config and poll_interval_env is not None:
            self._poll_interval = float(poll_interval_env)
        self._poll_max_interval = float(self.base_config.get("poll_max_interval", 30.0))
        self._max_poll_errors = int(self.base_config.get("max_poll_errors", 12))
        self._run_timeout = float(self.base_config.get("run_timeout", _DEFAULT_RUN_TIMEOUT_SECONDS))
        self._async_run = bool(self.base_config.get("async_run", self.base_config.get("async", False)))
        self._schema_prompt: str | None = self.base_config.get("schema_prompt")
        self._schema_effort = bool(self.base_config.get("effort", self.base_config.get("schema_effort", False)))

        for name, value in (
            ("request_timeout", self._request_timeout),
            ("job_timeout", self._job_timeout),
            ("poll_interval", self._poll_interval),
            ("poll_max_interval", self._poll_max_interval),
            ("run_timeout", self._run_timeout),
        ):
            if value <= 0:
                raise ProviderConfigError(f"{name} must be greater than zero")
        if self._max_poll_errors < 0:
            raise ProviderConfigError("max_poll_errors must be non-negative")

        self._inflight_lock = threading.Lock()
        self._attempts: dict[str, _AttemptControl] = {}
        self._inflight_jobs: dict[str, tuple[_AttemptControl, str]] = {}

        extensions = self.base_config.get("extensions")
        if extensions is not None and not isinstance(extensions, dict):
            raise ProviderConfigError("extensions must be a dict")
        self._extensions: dict[str, Any] | None = extensions

    def _headers(self) -> dict[str, str]:
        return {"x-api-key": self._api_key, "Pulse-Version": str(_API_VERSION)}

    def _handle_response(
        self,
        response: requests.Response,
        *,
        context: str,
        ambiguous_submission: bool = False,
    ) -> dict[str, Any]:
        problem = None
        if response.status_code in range(400, 600):
            try:
                problem = response.json()
            except ValueError:
                pass
            if ambiguous_submission and isinstance(problem, dict):
                accepted_id = problem.get("parse_id") or problem.get("extract_id")
                if isinstance(accepted_id, str) and len(accepted_id) > 0:
                    return problem
                if problem.get("retryable") is True and problem.get("code") in _NO_JOB_RETRY_CODES:
                    kind = (
                        ProviderRateLimitError if problem["code"] == "RATE_LIMIT_EXCEEDED" else ProviderTransientError
                    )
                    raise kind(
                        f"Pulse {context} refused before starting a job: {_problem_detail(problem)}",
                        debug_payload={"context": context, "problem": problem},
                    )
        if response.status_code in (401, 403):
            raise ProviderConfigError(
                f"Pulse auth failed during {context} ({response.status_code}): {response.text[:300]}"
            )
        if response.status_code == 429:
            raise ProviderRateLimitError(f"Pulse rate limit during {context} (429): {response.text[:300]}")
        if response.status_code in (500, 502, 503, 504) and not ambiguous_submission:
            raise ProviderTransientError(
                f"Pulse transient during {context} ({response.status_code}): {response.text[:300]}"
            )
        if response.status_code in (500, 502, 503, 504):
            raise ProviderPermanentError(
                f"Pulse {context} returned {response.status_code}; submission outcome is unknown, "
                "so it was not automatically retried",
                debug_payload={
                    "context": context,
                    "http_status": response.status_code,
                    "response": response.text[:2000],
                    "submission_outcome": "unknown",
                },
            )
        if 300 <= response.status_code < 400:
            raise ProviderPermanentError(
                f"Pulse returned an unexpected redirect during {context} ({response.status_code})"
            )
        if response.status_code >= 400:
            raise ProviderPermanentError(f"Pulse {context} failed ({response.status_code}): {response.text[:300]}")

        try:
            raw = response.json()
        except ValueError as e:
            raise ProviderPermanentError(f"Pulse returned non-JSON response during {context}: {e}") from e
        if not isinstance(raw, dict):
            raise ProviderPermanentError(f"Pulse returned unexpected {context} response type: {type(raw).__name__}")
        return raw

    def _retry_after_seconds(self, response: requests.Response, attempt: int) -> float:
        value: Any = response.headers.get("Retry-After")
        try:
            body = response.json()
        except ValueError:
            body = None
        if isinstance(body, Mapping):
            value = body.get("retry_after", value)
        try:
            seconds = float(value)
        except (TypeError, ValueError):
            seconds = min(60.0, 2.0 * (1.7 ** min(attempt - 1, 7)))
        return max(0.1, min(90.0, seconds))

    def _remaining_seconds(
        self,
        control: _AttemptControl,
        *,
        stage_deadline: float | None = None,
    ) -> float:
        deadline = control.deadline
        if stage_deadline is not None:
            deadline = min(deadline, stage_deadline)
        return deadline - time.monotonic()

    def _ensure_active(
        self,
        control: _AttemptControl,
        *,
        context: str,
        stage_deadline: float | None = None,
        job_id: str | None = None,
    ) -> None:
        if control.cancelled.is_set():
            if job_id is not None:
                self._cancel_remote_job(job_id)
            raise ProviderPermanentError(
                f"Pulse {context} was cancelled by the benchmark runner",
                job_id=job_id,
                debug_payload={"context": context, "job_id": job_id, "reason": "runner_cancelled"},
            )

        now = time.monotonic()
        if now >= control.deadline:
            if job_id is not None:
                self._cancel_remote_job(job_id)
            raise ProviderPermanentError(
                f"Pulse {context} exceeded the shared {self._run_timeout:.0f}s document deadline",
                job_id=job_id,
                debug_payload={"context": context, "job_id": job_id, "reason": "document_deadline"},
            )
        if stage_deadline is not None and now >= stage_deadline:
            if job_id is not None:
                self._cancel_remote_job(job_id)
            raise ProviderPermanentError(
                f"Pulse {context} exceeded its stage deadline",
                job_id=job_id,
                debug_payload={"context": context, "job_id": job_id, "reason": "stage_deadline"},
            )

    def _bounded_request_timeout(
        self,
        control: _AttemptControl,
        *,
        context: str,
        stage_deadline: float | None = None,
    ) -> float:
        self._ensure_active(control, context=context, stage_deadline=stage_deadline)
        return max(
            0.001,
            min(
                self._request_timeout,
                self._remaining_seconds(control, stage_deadline=stage_deadline),
            ),
        )

    def _interruptible_wait(
        self,
        control: _AttemptControl,
        delay: float,
        *,
        context: str,
        stage_deadline: float | None = None,
        job_id: str | None = None,
    ) -> None:
        self._ensure_active(
            control,
            context=context,
            stage_deadline=stage_deadline,
            job_id=job_id,
        )
        remaining = self._remaining_seconds(control, stage_deadline=stage_deadline)
        control.cancelled.wait(min(max(0.0, delay), max(0.0, remaining)))
        self._ensure_active(
            control,
            context=context,
            stage_deadline=stage_deadline,
            job_id=job_id,
        )

    def _submit(
        self,
        request_fn: Callable[[float], requests.Response],
        *,
        context: str,
        control: _AttemptControl,
    ) -> requests.Response:
        """Submit once; a 429 is handed to the runner's retry ladder."""
        self._ensure_active(control, context=context)
        try:
            response = request_fn(self._bounded_request_timeout(control, context=context))
        except requests.RequestException as exc:
            raise ProviderPermanentError(
                f"Pulse {context} did not return a response; submission outcome is unknown, "
                "so it was not automatically retried",
                debug_payload={
                    "context": context,
                    "exception_type": type(exc).__name__,
                    "exception": str(exc),
                    "submission_outcome": "unknown",
                },
            ) from exc
        return response

    def _job_url(self, job_id: str) -> str:
        endpoint = job_id.partition("-")[0]
        if endpoint not in {"parse", "extract"}:
            raise ProviderPermanentError(f"Pulse returned an invalid v2 job id: {job_id!r}")
        return f"{self._api_base_url}/{endpoint}/{job_id}"

    def _get_job_result(
        self,
        job_id: str,
        *,
        context: str,
        control: _AttemptControl,
    ) -> dict[str, Any]:
        """Read an accepted job's result without resubmitting billable work."""
        url = self._job_url(job_id) + "/result"
        attempt = 0
        while True:
            attempt += 1
            try:
                response = requests.get(
                    url,
                    headers=self._headers(),
                    timeout=self._bounded_request_timeout(control, context=context),
                    allow_redirects=False,
                )
            except requests.RequestException as exc:
                self._ensure_active(control, context=context, job_id=job_id)
                if attempt == 4:
                    raise ProviderPermanentError(
                        f"Pulse {context} result download failed; the accepted job was not resubmitted",
                        job_id=job_id,
                        debug_payload={"context": context, "exception_type": type(exc).__name__},
                    ) from exc
                self._interruptible_wait(control, min(8.0, 2.0 ** (attempt - 1)), context=context, job_id=job_id)
                continue
            if response.status_code in (429, 500, 502, 503, 504):
                if attempt == 4:
                    raise ProviderPermanentError(
                        f"Pulse {context} result download returned HTTP {response.status_code}; "
                        "the accepted job was not resubmitted",
                        job_id=job_id,
                    )
                self._interruptible_wait(
                    control,
                    self._retry_after_seconds(response, attempt),
                    context=context,
                    job_id=job_id,
                )
                continue
            raw = self._handle_response(response, context=f"{context} result")
            # Record returned usage before rejecting a concurrent runner cancellation.
            emit_provider_event("stage.completed", provider="pulse", stage=context, job_id=job_id, raw_output=raw)
            self._ensure_active(control, context=context, job_id=job_id)
            return raw

    def _register_request(self, example_id: str) -> _AttemptControl:
        control = _AttemptControl(deadline=time.monotonic() + self._run_timeout)
        previous_job: str | None = None
        with self._inflight_lock:
            previous = self._attempts.get(example_id)
            if previous is not None:
                previous.cancelled.set()
            inflight = self._inflight_jobs.pop(example_id, None)
            if inflight is not None:
                inflight[0].cancelled.set()
                previous_job = inflight[1]
            self._attempts[example_id] = control
        if previous_job is not None:
            self._cancel_remote_job(previous_job)
        return control

    def _clear_request(self, example_id: str, control: _AttemptControl) -> None:
        with self._inflight_lock:
            if self._attempts.get(example_id) is control:
                self._attempts.pop(example_id, None)
            inflight = self._inflight_jobs.get(example_id)
            if inflight is not None and inflight[0] is control:
                self._inflight_jobs.pop(example_id, None)

    def _register_job(self, example_id: str, control: _AttemptControl, job_id: str) -> bool:
        with self._inflight_lock:
            if self._attempts.get(example_id) is not control or control.cancelled.is_set():
                return False
            self._inflight_jobs[example_id] = (control, job_id)
            return True

    def _clear_job(self, example_id: str, control: _AttemptControl, job_id: str) -> None:
        with self._inflight_lock:
            inflight = self._inflight_jobs.get(example_id)
            if inflight is not None and inflight[0] is control and inflight[1] == job_id:
                self._inflight_jobs.pop(example_id, None)

    def _cancel_remote_job(self, job_id: str) -> None:
        emit_provider_event("vendor.cancellation_requested", provider="pulse", job_id=job_id)
        try:
            response = requests.delete(
                self._job_url(job_id),
                headers=self._headers(),
                timeout=min(self._request_timeout, 5.0),
                allow_redirects=False,
            )
        except requests.RequestException as error:
            emit_provider_event("vendor.cancellation_failed", provider="pulse", job_id=job_id, error=str(error))
        else:
            emit_provider_event(
                "vendor.cancellation_completed" if 200 <= response.status_code < 300 else "vendor.cancellation_failed",
                provider="pulse",
                job_id=job_id,
                status_code=response.status_code,
            )

    def _poll_job(
        self,
        job_id: str,
        *,
        context: str,
        example_id: str,
        control: _AttemptControl,
    ) -> dict[str, Any]:
        """Poll one accepted job; poll failures never submit a replacement job."""
        self._ensure_active(control, context=context, job_id=job_id)
        if not self._register_job(example_id, control, job_id):
            self._cancel_remote_job(job_id)
            raise ProviderPermanentError(
                f"Pulse {context} job {job_id} belonged to a cancelled or superseded attempt",
                job_id=job_id,
            )
        started = time.monotonic()
        job_deadline = started + self._job_timeout
        started_at = datetime.now(UTC).isoformat()
        wait = self._poll_interval
        consecutive_errors = 0
        history: list[dict[str, Any]] = []
        last_status: str | None = None
        last_state: dict[str, Any] | None = None

        try:
            while True:
                elapsed = time.monotonic() - started
                self._ensure_active(
                    control,
                    context=f"{context} job {job_id}",
                    stage_deadline=job_deadline,
                    job_id=job_id,
                )
                self._interruptible_wait(
                    control,
                    min(wait, max(0.0, self._job_timeout - elapsed)),
                    context=f"{context} job {job_id}",
                    stage_deadline=job_deadline,
                    job_id=job_id,
                )
                try:
                    response = requests.get(
                        self._job_url(job_id),
                        headers=self._headers(),
                        timeout=self._bounded_request_timeout(
                            control,
                            context=f"{context} job {job_id} poll",
                            stage_deadline=job_deadline,
                        ),
                        allow_redirects=False,
                    )
                except requests.RequestException as exc:
                    self._ensure_active(
                        control,
                        context=f"{context} job {job_id} poll",
                        stage_deadline=job_deadline,
                        job_id=job_id,
                    )
                    consecutive_errors += 1
                    if consecutive_errors <= self._max_poll_errors:
                        wait = min(wait * 1.3, self._poll_max_interval)
                        continue
                    raise ProviderPermanentError(
                        f"Pulse {context} job {job_id} could not be polled after "
                        f"{consecutive_errors} consecutive transport errors; the accepted job was not resubmitted",
                        job_id=job_id,
                        debug_payload={
                            "context": context,
                            "job_id": job_id,
                            "exception_type": type(exc).__name__,
                            "exception": str(exc),
                            "last_state": last_state,
                            "poll_history": history,
                        },
                    ) from exc

                self._ensure_active(
                    control,
                    context=f"{context} job {job_id} poll",
                    stage_deadline=job_deadline,
                    job_id=job_id,
                )
                if response.status_code in _POLL_RETRYABLE_STATUS_CODES:
                    consecutive_errors += 1
                    if consecutive_errors <= self._max_poll_errors:
                        wait = min(wait * 1.3, self._poll_max_interval)
                        continue
                    raise ProviderPermanentError(
                        f"Pulse {context} job {job_id} polling returned HTTP {response.status_code} "
                        f"{consecutive_errors} times; the accepted job was not resubmitted",
                        job_id=job_id,
                        debug_payload={
                            "context": context,
                            "job_id": job_id,
                            "http_status": response.status_code,
                            "response": response.text[:2000],
                            "last_state": last_state,
                            "poll_history": history,
                        },
                    )

                state = self._handle_response(response, context=f"{context} poll")
                consecutive_errors = 0
                last_state = state
                status = str(state.get("status") or state.get("job_status") or "").lower()
                if status != last_status:
                    history.append(
                        {
                            "wall_clock": datetime.now(UTC).isoformat(),
                            "elapsed_s": round(time.monotonic() - started, 2),
                            "status": status or "unknown",
                            "created_at": state.get("created_at"),
                            "updated_at": state.get("updated_at"),
                        }
                    )
                    last_status = status

                if status in _JOB_SUCCESS_STATUSES:
                    resolved = dict(state)
                    resolved["_pulse_job"] = {
                        "job_id": job_id,
                        "status": status,
                        "poll_started_at": started_at,
                        "poll_completed_at": datetime.now(UTC).isoformat(),
                        "total_elapsed_s": round(time.monotonic() - started, 2),
                        "poll_history": history,
                    }
                    return resolved
                if status in _JOB_FAILURE_STATUSES:
                    raise ProviderPermanentError(
                        f"Pulse {context} job {job_id} ended with status={status}: "
                        f"{_problem_detail(state.get('error'))}",
                        job_id=job_id,
                        debug_payload={
                            "context": context,
                            "job_id": job_id,
                            "state": state,
                            "poll_history": history,
                        },
                    )

                if status not in {"queued", "processing"}:
                    raise ProviderPermanentError(
                        f"Pulse {context} returned an unknown job status: {status!r}", job_id=job_id
                    )
                wait = self._poll_interval
        finally:
            self._clear_job(example_id, control, job_id)

    def _resolve_submission(
        self,
        raw: dict[str, Any],
        *,
        context: str,
        example_id: str,
        control: _AttemptControl,
    ) -> dict[str, Any]:
        endpoint = "parse" if context == "extract" else "extract"
        job_id = raw.get(endpoint + "_id")
        if not isinstance(job_id, str) or not job_id.startswith(endpoint + "-"):
            raise ProviderPermanentError(f"Pulse {context} submission did not return a valid {endpoint}_id")
        emit_provider_event("vendor.job_created", provider="pulse", stage=context, job_id=job_id)
        self._ensure_active(control, context=context, job_id=job_id)
        try:
            status = (
                self._poll_job(job_id, context=context, example_id=example_id, control=control)
                if self._async_run or "code" in raw
                else raw
            )
        except ProviderError as error:
            error.job_id = job_id
            raise
        if context == "extract":
            status[endpoint + "_id"] = job_id
            # Parse result reads can delete the source; downstream work must end first.
            return status
        try:
            result = self._get_job_result(job_id, context=context, control=control)
        except ProviderError as error:
            error.job_id = job_id
            error.debug_payload = {**(error.debug_payload or {}), "state": {"status": "completed"}}
            raise
        if "_pulse_job" in status:
            result["_pulse_job"] = status["_pulse_job"]
        return result

    def _build_extract_fields(self) -> list[tuple[str, tuple[None, str]]]:
        if self._model != "ultra-2":
            raise ProviderConfigError("Pulse API v2 requires model=ultra-2")
        config: dict[str, Any] = {"model": self._model}
        if self._pages is not None:
            config["page_range"] = self._pages
        if self._extensions is not None:
            config["extensions"] = self._extensions
        fields = [("config", (None, json.dumps(config)))]
        if self._async_run:
            fields.append(("async", (None, "true")))
        return fields

    def _extract_file(
        self,
        file_path: Path,
        *,
        example_id: str,
        control: _AttemptControl,
    ) -> dict[str, Any]:
        def submit(timeout: float) -> requests.Response:
            with file_path.open("rb") as f:
                files: list[tuple[str, Any]] = [("file", (file_path.name, f, _content_type_for_path(file_path)))]
                files.extend(self._build_extract_fields())
                return requests.post(
                    f"{self._api_base_url}/parse",
                    headers=self._headers(),
                    files=files,
                    timeout=timeout,
                    allow_redirects=False,
                )

        response = self._submit(
            submit,
            context="extract submission",
            control=control,
        )
        raw = self._handle_response(
            response,
            context="extract submission",
            ambiguous_submission=True,
        )
        return self._resolve_submission(
            raw,
            context="extract",
            example_id=example_id,
            control=control,
        )

    def _apply_schema(
        self,
        parse_id: str,
        schema: dict[str, Any],
        *,
        example_id: str,
        control: _AttemptControl,
    ) -> dict[str, Any]:
        schema_config: dict[str, Any] = {
            "input_schema": schema,
            "effort": "high" if self._schema_effort else "low",
            "format": "all",
        }
        if self._schema_prompt is not None:
            schema_config["prompt"] = self._schema_prompt

        payload: dict[str, Any] = {
            "parse_id": parse_id,
            "config": schema_config,
        }
        if self._async_run:
            payload["async"] = True

        def submit(timeout: float) -> requests.Response:
            return requests.post(
                f"{self._api_base_url}/extract",
                headers={**self._headers(), "Content-Type": "application/json"},
                json=payload,
                timeout=timeout,
                allow_redirects=False,
            )

        response = self._submit(
            submit,
            context="schema submission",
            control=control,
        )
        raw = self._handle_response(
            response,
            context="schema submission",
            ambiguous_submission=True,
        )
        return self._resolve_submission(
            raw,
            context="schema",
            example_id=example_id,
            control=control,
        )

    def run_inference(self, pipeline: PipelineSpec, request: InferenceRequest) -> RawInferenceResult:
        if request.product_type != ProductType.EXTRACT:
            raise ProviderPermanentError(
                f"PulseExtractProvider only supports EXTRACT product type, got {request.product_type}"
            )
        if not request.schema_override:
            raise ProviderPermanentError(
                "schema_override is required for EXTRACT product type. "
                "Provide a JSON schema in InferenceRequest.schema_override"
            )

        file_path = Path(request.source_file_path)
        if not file_path.exists():
            raise ProviderPermanentError(f"File not found: {file_path}")

        started_at = datetime.now(UTC)
        started = time.monotonic()
        control = self._register_request(request.example_id)
        try:
            extract_raw = self._extract_file(
                file_path,
                example_id=request.example_id,
                control=control,
            )
            self._ensure_active(control, context="between extract and schema")
            parse_id = extract_raw.get("parse_id")
            if not isinstance(parse_id, str) or not parse_id:
                raise ProviderPermanentError(f"Pulse /parse result did not include parse_id: {extract_raw}")

            schema_error: ProviderError | None = None
            try:
                schema_raw = self._apply_schema(
                    parse_id=parse_id,
                    schema=request.schema_override,
                    example_id=request.example_id,
                    control=control,
                )
                # Values and citation references are ready; the parse read only resolves their geometry.
                completed_at = datetime.now(UTC)
                inference_completed = time.monotonic()
            except ProviderError as exc:
                schema_error = exc
            debug = _as_mapping(schema_error.debug_payload) if schema_error is not None else {}
            state = _as_mapping(debug.get("state"))
            downstream_ended = (
                schema_error is None
                or (schema_error.job_id is None and debug.get("submission_outcome") != "unknown")
                or state.get("status") in _JOB_SUCCESS_STATUSES | _JOB_FAILURE_STATUSES
            )
            if downstream_ended:
                try:
                    parse_status = extract_raw
                    extract_raw = self._get_job_result(parse_id, context="extract", control=control)
                    if "_pulse_job" in parse_status:
                        extract_raw["_pulse_job"] = parse_status["_pulse_job"]
                except ProviderError as parse_error:
                    if schema_error is None:
                        raise
                    schema_error.debug_payload = {
                        **(schema_error.debug_payload or {}),
                        "parse_result_error": str(parse_error),
                    }
            elif schema_error is not None and schema_error.job_id is not None:
                # A consuming parse read could invalidate work whose status is unknown.
                self._cancel_remote_job(schema_error.job_id)
            if schema_error is not None:
                if isinstance(schema_error, ProviderPermanentError) and _is_retryable_schema_terminal_error(
                    schema_error
                ):
                    raise ProviderTransientError(
                        str(schema_error),
                        job_id=schema_error.job_id,
                        debug_payload=schema_error.debug_payload,
                    ) from schema_error
                raise schema_error
            self._ensure_active(control, context="schema completion")
        except (
            ProviderPermanentError,
            ProviderTransientError,
            ProviderConfigError,
            ProviderRateLimitError,
        ):
            raise
        except requests.Timeout as e:
            raise ProviderTransientError(f"Pulse request timed out: {e}") from e
        except requests.ConnectionError as e:
            raise ProviderTransientError(f"Pulse connection error: {e}") from e
        except Exception as e:
            raise ProviderPermanentError(f"Unexpected error during Pulse extraction: {e}") from e
        finally:
            self._clear_request(request.example_id, control)

        raw_output: dict[str, Any] = {
            "extract": extract_raw,
            "schema": schema_raw,
            "citation_download_latency_in_ms": int((time.monotonic() - inference_completed) * 1000),
            "_config": {
                "model": self._model,
                "pages": self._pages,
                "extensions": self._extensions,
                "schema_prompt": self._schema_prompt,
                "effort": self._schema_effort,
                _API_VERSION_KEY: _API_VERSION,
                "async_run": self._async_run,
                "request_timeout": self._request_timeout,
                "job_timeout": self._job_timeout,
                "run_timeout": self._run_timeout,
                "poll_interval": self._poll_interval,
                "poll_max_interval": self._poll_max_interval,
            },
        }
        schema_job = _as_mapping(schema_raw.get("_pulse_job"))
        if isinstance(schema_job.get("job_id"), str):
            raw_output["job_id"] = schema_job["job_id"]
        _apply_usage_cost_fields(raw_output)

        latency_ms = int((inference_completed - started) * 1000)
        return RawInferenceResult(
            request=request,
            pipeline=pipeline,
            pipeline_name=pipeline.pipeline_name,
            product_type=request.product_type,
            raw_output=raw_output,
            started_at=started_at,
            completed_at=completed_at,
            latency_in_ms=latency_ms,
        )

    def cancel(self, example_id: str) -> bool:
        """Cancel the accepted Pulse job for a runner watchdog timeout."""
        with self._inflight_lock:
            control = self._attempts.get(example_id)
            inflight = self._inflight_jobs.get(example_id)
            job_id = inflight[1] if inflight is not None else None
            if control is not None:
                control.cancelled.set()
        if control is None and job_id is None:
            return False
        if job_id is not None:
            self._cancel_remote_job(job_id)
        return True

    def normalize(self, raw_result: RawInferenceResult) -> InferenceResult:
        if raw_result.product_type != ProductType.EXTRACT:
            raise ProviderPermanentError(
                f"PulseExtractProvider only supports EXTRACT product type, got {raw_result.product_type}"
            )

        _apply_usage_cost_fields(raw_result.raw_output)
        if _as_mapping(raw_result.raw_output.get("_config")).get(_API_VERSION_KEY) == _API_VERSION:
            schema_raw = _as_mapping(raw_result.raw_output.get("schema"))
            extraction = _as_mapping(schema_raw.get("extraction"))
            extracted_data = extraction.get("raw")
            enriched = extraction.get("enriched")
            if not isinstance(extracted_data, dict) or not isinstance(enriched, dict):
                raise ProviderPermanentError("Pulse v2 result requires extraction.raw and extraction.enriched objects")
            parse = _as_mapping(raw_result.raw_output.get("extract"))
            anchor_index = _build_pulse_anchor_index(
                {
                    "elements": parse.get("elements"),
                    "words": _as_mapping(parse.get("extensions")).get("word_level_bounding_boxes"),
                }
            )
            citations = _extract_v2_field_citations(
                enriched,
                anchor_index,
                page_range=_as_mapping(raw_result.raw_output.get("_config")).get("pages"),
            )
        else:
            schema_output = _as_mapping(_as_mapping(raw_result.raw_output.get("schema")).get("schema_output"))
            values = schema_output.get("values", {})
            extracted_data = values if isinstance(values, (dict, list)) else {}

            # Pulse reports per-field citations as element-anchor ids (e.g. "tbl-1-r25c3",
            # "txt-2"), not geometry. The coordinates live separately in the /extract
            # payload's bounding_boxes table. Resolve each anchor id to the box Pulse
            # already reported for it, then reuse the shared citation collector. Boxes
            # are passed through unchanged (no rescaling or reprojection).
            anchor_index = _build_pulse_anchor_index(
                _as_mapping(raw_result.raw_output.get("extract")).get("bounding_boxes")
            )
            resolved_citations = _resolve_pulse_citation_anchors(schema_output.get("citations"), anchor_index)
            citations = _extract_pulse_field_citations(resolved_citations, schema_output.get("confidence"))

        output = ExtractOutput(
            task_type="extract",
            example_id=raw_result.request.example_id,
            pipeline_name=raw_result.pipeline_name,
            extracted_data=extracted_data if isinstance(extracted_data, (dict, list)) else {},
            field_citations=citations,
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


def _problem_detail(error: Any) -> str:
    if isinstance(error, Mapping):
        return str(error.get("detail") or error.get("title") or error.get("code") or "no error detail")
    return str(error or "no error detail")


def _apply_v2_usage_cost_fields(raw_output: dict[str, Any]) -> None:
    credits = []
    for stage in ("extract", "schema"):
        result = _as_mapping(raw_output.get(stage))
        usage = _as_mapping(_as_mapping(result.get("usage")).get("request"))
        cost_credits = _coerce_float(usage.get("credits_used"))
        credits.append(cost_credits)
        if stage == "extract" and (pages := _coerce_int(usage.get("pages_processed"))) is not None:
            raw_output["num_pages"] = pages + len(result.get("failed_pages", []))
        if cost_credits is not None:
            raw_output[stage + "_credits_used"] = cost_credits
            raw_output[stage + "_cost_usd"] = cost_credits * _CREDIT_RATE_USD
            raw_output[stage + "_credits_estimated"] = False
    raw_output[RAW_COST_COMPLETE] = all(value is not None for value in credits)
    if any(value is not None for value in credits):
        total = sum(value for value in credits if value is not None)
        raw_output["credits_used"] = total
        raw_output["cost_usd"] = total * _CREDIT_RATE_USD
        pages = raw_output.get("num_pages")
        if isinstance(pages, int) and pages > 0:
            raw_output["cost_per_page_usd"] = raw_output["cost_usd"] / pages


def _source_page(page: int | None, page_range: str | None) -> int | None:
    """V2 element pages count within the requested page list, starting at one."""
    if page is None or page_range is None:
        return page
    remaining = page
    for segment in page_range.split(","):
        first, separator, last = segment.strip().partition("-")
        last = last.strip()
        start = int(first)
        if last == "end":
            return start + remaining - 1
        length = int(last) - start + 1 if separator == "-" else 1
        if remaining <= length:
            return start + remaining - 1
        remaining -= length
    raise ProviderPermanentError(f"Pulse page {page} is outside configured page_range={page_range!r}")


def _extract_v2_field_citations(
    enriched: Mapping[str, Any],
    anchor_index: Mapping[str, Mapping[str, Any]],
    *,
    page_range: str | None = None,
) -> list[FieldCitation]:
    """Read enriched leaves without confusing user fields named value/citation/confidence."""
    citations: list[FieldCitation] = []

    def visit(node: Any, path: list[str]) -> None:
        if isinstance(node, Mapping):
            leaf = (
                "value" in node
                and isinstance(node.get("citation"), list)
                and "confidence" in node
                and not isinstance(node["confidence"], (Mapping, list))
            )
            if leaf:
                field_path = format_field_path(path)
                confidence = _coerce_probability(node["confidence"])
                before = len(citations)
                for reference in node["citation"]:
                    reference = _as_mapping(reference)
                    anchor = reference.get("sub_element_id", reference.get("element_id"))
                    if isinstance(anchor, str) and (box := anchor_index.get(anchor)) is not None:
                        citation = _citation_from_node(field_path, box)
                        if citation is not None:
                            citations.append(
                                citation.model_copy(
                                    update={
                                        "confidence": confidence,
                                        "page": _source_page(citation.page, page_range),
                                    }
                                )
                            )
                if len(citations) == before and confidence is not None:
                    citations.append(
                        FieldCitation(
                            field_path=field_path, page=None, bbox=None, confidence=confidence, source="pulse"
                        )
                    )
                return
            for key, value in node.items():
                if isinstance(key, str):
                    visit(value, [*path, key])
        elif isinstance(node, list):
            for index, value in enumerate(node):
                visit(value, [*path, f"[{index}]"])
        else:
            raise ProviderPermanentError(f"Malformed Pulse v2 enriched value at {format_field_path(path)}")

    visit(enriched, [])
    return _dedupe(citations)


def _content_type_for_path(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return "application/pdf"
    if suffix in {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff"}:
        return f"image/{'jpeg' if suffix in {'.jpg', '.jpeg'} else suffix.lstrip('.')}"
    if suffix in {".xlsx", ".xlsm", ".xls"}:
        return "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    return "application/octet-stream"


def _is_retryable_schema_terminal_error(exc: ProviderPermanentError) -> bool:
    """A terminal schema failure that Pulse itself asks the caller to resubmit."""
    debug = _as_mapping(exc.debug_payload)
    state = _as_mapping(debug.get("state"))
    status = str(state.get("status") or state.get("job_status") or "").lower()
    if debug.get("context") != "schema" or status not in _JOB_FAILURE_STATUSES:
        return False
    error = _as_mapping(state.get("error"))
    return error.get("retryable") is True


def _apply_usage_cost_fields(raw_output: dict[str, Any]) -> None:
    if _as_mapping(raw_output.get("_config")).get(_API_VERSION_KEY) == _API_VERSION:
        _apply_v2_usage_cost_fields(raw_output)
        return
    extract = _as_mapping(raw_output.get("extract"))
    schema = _as_mapping(raw_output.get("schema"))

    page_count = _coerce_float(extract.get("page_count"))
    plan_info = _as_mapping(extract.get("plan_info") or extract.get("plan-info"))
    pages_used = page_count
    if pages_used is None:
        pages_used = _coerce_float(plan_info.get("pages_used"))

    extract_credits = _coerce_float(extract.get("credits_used"))
    schema_credits = _coerce_float(schema.get("credits_used"))
    config = _as_mapping(raw_output.get("_config"))
    estimate_schema_cost = bool(config.get("estimate_schema_cost", True))
    extract_credits_estimated = False
    schema_credits_estimated = False
    if extract_credits is None and pages_used is not None:
        extract_credits = pages_used
        extract_credits_estimated = True
    if schema_credits is None and pages_used is not None and estimate_schema_cost and config.get("effort"):
        schema_credits = pages_used * 6
        schema_credits_estimated = True
    elif schema_credits is None and pages_used is not None and estimate_schema_cost:
        schema_credits = pages_used
        schema_credits_estimated = True

    if pages_used is not None:
        raw_output["num_pages"] = int(pages_used) if pages_used.is_integer() else pages_used
    if extract_credits is not None:
        raw_output["extract_credits_used"] = extract_credits
        raw_output["extract_cost_usd"] = extract_credits * _CREDIT_RATE_USD
        raw_output["extract_credits_estimated"] = extract_credits_estimated
    if schema_credits is not None:
        raw_output["schema_credits_used"] = schema_credits
        raw_output["schema_cost_usd"] = schema_credits * _CREDIT_RATE_USD
        raw_output["schema_credits_estimated"] = schema_credits_estimated

    total_credits = (extract_credits or 0.0) + (schema_credits or 0.0)
    if total_credits > 0:
        raw_output["credits_used"] = total_credits
        raw_output["cost_usd"] = total_credits * _CREDIT_RATE_USD
        if pages_used and pages_used > 0:
            raw_output["cost_per_page_usd"] = raw_output["cost_usd"] / pages_used


def _extract_pulse_field_citations(citations: Any, confidence: Any = None) -> list[FieldCitation]:
    grounding = _dedupe(_collect_citations(citations, path=[]))
    # Schema confidence follows the extracted field paths. Anchor scores
    # describe the source text or cell and measure a different signal.
    scores = dict(_iter_pulse_field_scores(confidence, path=[]))
    grounded_paths = {citation.field_path for citation in grounding}
    normalized = [
        citation.model_copy(update={"confidence": scores[citation.field_path]})
        if citation.field_path in scores
        else citation
        for citation in grounding
    ]
    normalized.extend(
        FieldCitation(field_path=field_path, page=None, bbox=None, confidence=score, source="pulse")
        for field_path, score in scores.items()
        if field_path not in grounded_paths
    )
    return normalized


def _iter_pulse_field_scores(node: Any, path: list[str]) -> Iterator[tuple[str, float]]:
    if isinstance(node, Mapping):
        for key, value in node.items():
            if isinstance(key, str):
                yield from _iter_pulse_field_scores(value, [*path, key])
    elif isinstance(node, list):
        for index, value in enumerate(node):
            yield from _iter_pulse_field_scores(value, [*path, f"[{index}]"])
    elif len(path) > 0 and (score := _coerce_probability(node)) is not None:
        yield format_field_path(path), score


def _build_pulse_anchor_index(bounding_boxes: Any) -> dict[str, dict[str, Any]]:
    """Map Pulse element-anchor ids to the box Pulse reported for them.

    Pulse's citation payload references elements by id (``tbl-<n>-r<r>c<c>`` for
    table cells, ``txt-<n>`` for text blocks). The geometry for those ids lives in
    the /extract ``bounding_boxes`` payload, keyed the same way. Build a lookup so
    anchor citations can be grounded. Boxes are copied verbatim — the shared
    collector already understands the 8-value normalized-polygon shape, so no
    coordinate transform happens here.
    """
    index: dict[str, dict[str, Any]] = {}
    boxes = _as_mapping(bounding_boxes)

    for table in _as_sequence(boxes.get("Tables")):
        table = _as_mapping(table)
        table_id = _as_mapping(table.get("table_info")).get("id")
        if not isinstance(table_id, str) or not table_id:
            continue
        for cell in _as_sequence(table.get("cell_data")):
            cell = _as_mapping(cell)
            position = _as_mapping(cell.get("position"))
            row = _coerce_int(position.get("row"))
            column = _coerce_int(position.get("column"))
            if row is not None and column is not None:
                _register_pulse_anchor(
                    index,
                    cell,
                    fallback_anchor=f"{table_id}-r{row}c{column}",
                )

    def visit(node: Any) -> None:
        if isinstance(node, Mapping):
            _register_pulse_anchor(index, node)
            for value in node.values():
                visit(value)
        elif isinstance(node, Sequence) and not isinstance(node, (str, bytes, bytearray)):
            for value in node:
                visit(value)

    visit(bounding_boxes)
    return index


def _register_pulse_anchor(
    index: dict[str, dict[str, Any]],
    node: Any,
    *,
    fallback_anchor: str | None = None,
) -> None:
    node = _as_mapping(node)
    anchor = node.get("id") or fallback_anchor
    if not isinstance(anchor, str) or not anchor:
        return

    # Table cells expose location.coordinates; text blocks expose bounding_box.
    location = _as_mapping(node.get("location"))
    coordinates = (
        location.get("coordinates")
        if location
        else node.get("bounding_box") or node.get("bbox_normalized") or node.get("bbox") or node.get("coordinates")
    )
    page = _coerce_int(location.get("page")) or _coerce_int(node.get("page")) or _coerce_int(node.get("page_number"))
    resolved: dict[str, Any] = {}
    if isinstance(coordinates, Sequence) and not isinstance(coordinates, (str, bytes, bytearray)):
        resolved["polygon"] = list(coordinates)
    elif page is None:
        return
    if page is not None:
        resolved["page"] = page
    for text_key in ("text", "content"):
        text = node.get(text_key)
        if isinstance(text, str) and text:
            resolved["text"] = text
            break
    index[anchor] = resolved


def _resolve_pulse_citation_anchors(node: Any, index: dict[str, dict[str, Any]]) -> Any:
    """Replace each anchor-id leaf with its resolved box, preserving field paths.

    The citation tree mirrors the extracted-values tree, so keeping its dict/list
    shape lets the shared collector derive field paths like ``holdings[0].cusip``.
    Anchors that are empty or absent from the index resolve to ``None`` so no
    citation is emitted for that field.
    """
    if isinstance(node, str):
        exact = index.get(node.strip())
        if exact is not None:
            return dict(exact)

        anchor_boxes = [dict(index[anchor]) for part in node.split(",") if (anchor := part.strip()) and anchor in index]
        if not anchor_boxes:
            return None
        return _PulseAnchorGroup(tuple(anchor_boxes))
    if isinstance(node, Mapping):
        if _looks_like_citation(node):
            return dict(node)
        return {
            key: _resolve_pulse_citation_anchors(value, index) for key, value in node.items() if isinstance(key, str)
        }
    if isinstance(node, Sequence) and not isinstance(node, (str, bytes, bytearray)):
        return [_resolve_pulse_citation_anchors(item, index) for item in node]
    return None


def _as_sequence(value: Any) -> Sequence[Any]:
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return value
    return []


def _collect_citations(node: Any, *, path: list[str]) -> list[FieldCitation]:
    if isinstance(node, _PulseAnchorGroup):
        field_path = format_field_path(path)
        if not field_path:
            return []
        return [citation for item in node.boxes if (citation := _citation_from_node(field_path, item)) is not None]

    if isinstance(node, Mapping):
        field_path = format_field_path(path)
        if field_path and _looks_like_citation(node):
            citation = _citation_from_node(field_path, node)
            return [citation] if citation is not None else []

        citations: list[FieldCitation] = []
        for key, value in node.items():
            if not isinstance(key, str):
                continue
            citations.extend(_collect_citations(value, path=[*path, key]))
        return citations

    if isinstance(node, Sequence) and not isinstance(node, (str, bytes, bytearray)):
        citations = []
        for index, item in enumerate(node):
            citations.extend(_collect_citations(item, path=[*path, f"[{index}]"]))
        return citations

    return []


def _looks_like_citation(node: Mapping[str, Any]) -> bool:
    return any(key in node for key in ("bbox", "bounding_box", "boundingBox", "polygon", "page", "page_number"))


def _citation_from_node(field_path: str, node: Mapping[str, Any]) -> FieldCitation | None:
    page = _coerce_int(node.get("page")) or _coerce_int(node.get("page_number"))
    if page is None:
        return None
    bbox, polygon = _extract_bbox_and_polygon(node)
    return FieldCitation(
        field_path=field_path,
        page=page,
        bbox=bbox,
        polygon=polygon,
        reference_text=_reference_text(node),
        source="pulse",
        metadata=_compact_metadata(node),
    )


def _extract_bbox_and_polygon(node: Mapping[str, Any]) -> tuple[list[float] | None, list[list[float]] | None]:
    raw = node.get("bbox", node.get("bounding_box", node.get("boundingBox", node.get("polygon"))))
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes, bytearray)):
        return None, None

    values = [_coerce_float(value) for value in raw]
    if any(value is None for value in values):
        return None, None
    coords = [float(value) for value in values if value is not None]

    if len(coords) == 8:
        points = [[coords[index], coords[index + 1]] for index in range(0, 8, 2)]
        if not _all_normalized(coords):
            return None, None
        xs = [point[0] for point in points]
        ys = [point[1] for point in points]
        left = min(xs)
        top = min(ys)
        bbox = [left, top, max(xs) - left, max(ys) - top]
        return _round_bbox(bbox), [[round(point[0], 8), round(point[1], 8)] for point in points]

    if len(coords) == 4:
        x1, y1, third, fourth = coords
        if not _all_normalized(coords):
            return None, None
        # Pulse schema examples use [x1, y1, x2, y2]. If the last two
        # coordinates cannot be a lower-right corner, fall back to xywh.
        if third > x1 and fourth > y1:
            return _round_bbox([x1, y1, third - x1, fourth - y1]), None
        return _round_bbox([x1, y1, third, fourth]), None

    return None, None


def _reference_text(node: Mapping[str, Any]) -> str | None:
    for key in ("text", "content", "value", "reference_text", "referenceText", "quote"):
        value = node.get(key)
        if isinstance(value, str):
            return value
    return None


def _compact_metadata(node: Mapping[str, Any]) -> dict[str, Any] | None:
    metadata = {
        key: value
        for key, value in node.items()
        if key not in {"bbox", "bounding_box", "boundingBox", "polygon", "page", "page_number"}
    }
    return dict(metadata) if metadata else None


def format_field_path(path: list[str]) -> str:
    rendered = ""
    for token in path:
        if token.startswith("[") and token.endswith("]"):
            rendered += token
        elif rendered:
            rendered += "." + token
        else:
            rendered = token
    return rendered


def _round_bbox(bbox: list[float]) -> list[float] | None:
    if not _valid_normalized_bbox(bbox):
        return None
    return [round(value, 8) for value in bbox]


def _valid_normalized_bbox(bbox: list[float]) -> bool:
    if len(bbox) != 4:
        return False
    x, y, width, height = bbox
    return (
        0 <= x <= 1
        and 0 <= y <= 1
        and 0 < width <= 1
        and 0 < height <= 1
        and x + width <= 1.000001
        and y + height <= 1.000001
    )


def _all_normalized(values: list[float]) -> bool:
    return all(0 <= value <= 1 for value in values)


def _as_mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _coerce_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return None
    return None


def _coerce_probability(value: Any) -> float | None:
    score = _coerce_float(value)
    if score is None or not 0.0 <= score <= 1.0:
        return None
    return score


def _coerce_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            return None
    return None
