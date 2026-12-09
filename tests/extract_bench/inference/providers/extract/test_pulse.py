from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
import requests

from extract_bench.inference.pipelines import get_pipeline
from extract_bench.inference.providers.base import (
    ProviderError,
    ProviderPermanentError,
    ProviderRateLimitError,
    ProviderTransientError,
)
from extract_bench.inference.providers.extract.pulse import (
    PulseExtractProvider,
    _apply_usage_cost_fields,
    _build_pulse_anchor_index,
    _extract_pulse_field_citations,
    _extract_v2_field_citations,
    _resolve_pulse_citation_anchors,
    _source_page,
)
from extract_bench.schemas.pipeline_io import InferenceRequest, RawInferenceResult
from extract_bench.schemas.product import ProductType

_PROMPT = "Extract the document into the provided JSON schema. Use only information present in the document."


class _FakeResponse:
    def __init__(
        self,
        payload: dict[str, Any],
        *,
        status_code: int = 200,
        headers: dict[str, str] | None = None,
    ) -> None:
        self._payload = payload
        self.status_code = status_code
        self.headers = headers or {}
        self.text = json.dumps(payload)

    def json(self) -> dict[str, Any]:
        return self._payload


def _provider(config: dict[str, Any] | None = None) -> PulseExtractProvider:
    return PulseExtractProvider(
        "pulse_extract",
        {
            "api_key": "test-key",
            "api_base_url": "https://pulse.test",
            "request_timeout": 1,
            "job_timeout": 10,
            "poll_interval": 0.001,
            "poll_max_interval": 0.001,
            **(config or {}),
        },
    )


def _request(source: Path, schema: dict[str, Any]) -> InferenceRequest:
    return InferenceRequest(
        example_id="invoice/doc-1",
        source_file_path=str(source),
        product_type=ProductType.EXTRACT,
        schema_override=schema,
    )


def test_submission_transport_failure_is_not_replayed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "invoice.pdf"
    source.write_bytes(b"%PDF-1.4\n")
    provider = _provider({"async_run": True})
    calls = 0

    def fail_post(*_: Any, **__: Any) -> _FakeResponse:
        nonlocal calls
        calls += 1
        raise requests.Timeout("response lost")

    monkeypatch.setattr("extract_bench.inference.providers.extract.pulse.requests.post", fail_post)
    control = provider._register_request("invoice/doc-1")

    with pytest.raises(ProviderPermanentError, match="submission outcome is unknown") as exc_info:
        provider._extract_file(
            source,
            example_id="invoice/doc-1",
            control=control,
        )

    assert calls == 1
    assert exc_info.value.debug_payload == {
        "context": "extract submission",
        "exception_type": "Timeout",
        "exception": "response lost",
        "submission_outcome": "unknown",
    }


def test_rate_limited_submission_raises_without_waiting() -> None:
    provider = _provider({"async_run": True})
    control = provider._register_request("invoice/doc-1")
    calls = 0

    def submit(_: float) -> _FakeResponse:
        nonlocal calls
        calls += 1
        return _FakeResponse({"error": "capacity"}, status_code=429, headers={"Retry-After": "60"})

    response = provider._submit(submit, context="extract submission", control=control)
    with pytest.raises(ProviderRateLimitError, match="rate limit"):
        provider._handle_response(response, context="extract submission", ambiguous_submission=True)

    assert calls == 1


def test_cost_uses_document_page_count_and_official_credit_rates() -> None:
    actual = {
        "extract": {
            "page_count": 2,
            "plan_info": {"pages_used": 999},
            "credits_used": 4,
        },
        "schema": {"credits_used": 10},
        "_config": {"effort": True},
    }
    _apply_usage_cost_fields(actual)

    assert actual["num_pages"] == 2
    assert actual["extract_credits_used"] == 4
    assert actual["schema_credits_used"] == 10
    assert actual["cost_usd"] == pytest.approx(0.21)
    assert actual["cost_per_page_usd"] == pytest.approx(0.105)
    assert actual["extract_credits_estimated"] is False
    assert actual["schema_credits_estimated"] is False

    estimated = {
        "extract": {"page_count": 2},
        "schema": {},
        "_config": {"effort": True},
    }
    _apply_usage_cost_fields(estimated)

    assert estimated["extract_credits_used"] == 2
    assert estimated["schema_credits_used"] == 12
    assert estimated["cost_per_page_usd"] == pytest.approx(0.105)
    assert estimated["extract_credits_estimated"] is True
    assert estimated["schema_credits_estimated"] is True


def test_anchor_index_covers_all_block_categories_and_never_invents_page() -> None:
    boxes = {
        "Title": [
            {"id": "txt-title", "page": 1, "bounding_box": [0.1, 0.1, 0.4, 0.2]},
        ],
        "Footer": [
            {"id": "txt-footer", "page": 2, "bbox_normalized": [0.1, 0.8, 0.4, 0.9]},
        ],
        "Tables": [
            {
                "table_info": {
                    "id": "tbl-1",
                    "location": {"page": 2, "coordinates": [0.1, 0.1, 0.4, 0.4]},
                },
                "cell_data": [
                    {
                        "location": {"page": 2, "coordinates": [0.2, 0.2, 0.3, 0.3]},
                        "position": {"row": 0, "column": 0},
                    }
                ],
            }
        ],
        "FutureCategory": [
            {"id": "txt-future", "page": 3, "coordinates": [0.2, 0.2, 0.3, 0.3]},
        ],
        "Header": [
            {"id": "txt-no-page", "bounding_box": [0.1, 0.1, 0.2, 0.2]},
        ],
        "Words": [{"text": "Invoice", "page": 1, "bounding_box": [0.1, 0.1, 0.2, 0.2]}],
    }

    index = _build_pulse_anchor_index(boxes)
    resolved = _resolve_pulse_citation_anchors(
        {
            "title": "txt-title",
            "footer": "txt-footer",
            "amount": "tbl-1-r0c0",
            "future": "txt-future",
            "missing_page": "txt-no-page",
        },
        index,
    )
    citations = _extract_pulse_field_citations(resolved)

    assert set(index) == {
        "txt-title",
        "txt-footer",
        "tbl-1",
        "tbl-1-r0c0",
        "txt-future",
        "txt-no-page",
    }
    assert {(citation.field_path, citation.page) for citation in citations} == {
        ("title", 1),
        ("footer", 2),
        ("amount", 2),
        ("future", 3),
    }

    composite = _extract_pulse_field_citations(
        _resolve_pulse_citation_anchors(
            {"combined": "txt-title, tbl-1-r0c0, missing-anchor"},
            index,
        )
    )
    assert [(citation.field_path, citation.page) for citation in composite] == [
        ("combined", 1),
        ("combined", 2),
    ]


def test_normalize_uses_schema_confidence_with_and_without_grounding(tmp_path: Path) -> None:
    pipeline = get_pipeline("pulse_schema_effort")
    now = datetime(2026, 1, 1, tzinfo=UTC)
    raw = RawInferenceResult(
        request=_request(tmp_path / "invoice.pdf", {}),
        pipeline=pipeline,
        pipeline_name=pipeline.pipeline_name,
        product_type=ProductType.EXTRACT,
        raw_output={
            "extract": {
                "bounding_boxes": {
                    "Text": [
                        {"id": "txt-1", "page_number": 1, "bounding_box": [0.1, 0.1, 0.2, 0.2], "confidence": 0.9},
                        {
                            "id": "txt-2",
                            "page_number": 2,
                            "bounding_box": [0.2, 0.2, 0.4, 0.4],
                            "average_word_confidence": 0.99,
                        },
                    ]
                }
            },
            "schema": {
                "schema_output": {
                    "values": {
                        "items": [{"amount": 12, "note": "Paid"}, {"amount": None}],
                        "title": "Invoice",
                    },
                    "citations": {
                        "items": [{"amount": "txt-1, txt-2", "note": "missing-anchor"}, {"amount": None}],
                        "title": "txt-1",
                    },
                    "confidence": {"items": [{"amount": 0.0, "note": 0.8}, {"amount": 0.7}]},
                }
            },
        },
        started_at=now,
        completed_at=now,
        latency_in_ms=0,
    )

    output = _provider({"model": "pulse-ultra-2", "extensions": {"altOutputs": {"wlbb": True}}}).normalize(raw).output

    assert [(c.field_path, c.page, c.bbox, c.confidence) for c in output.field_citations] == [
        ("items[0].amount", 1, [0.1, 0.1, 0.1, 0.1], 0.0),
        ("items[0].amount", 2, [0.2, 0.2, 0.2, 0.2], 0.0),
        ("title", 1, [0.1, 0.1, 0.1, 0.1], None),
        ("items[0].note", None, None, 0.8),
        ("items[1].amount", None, None, 0.7),
    ]


def test_cancel_targets_current_remote_job(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = _provider({"async_run": True})
    control = provider._register_request("invoice/doc-1")
    assert provider._register_job("invoice/doc-1", control, "parse-job-1") is True
    calls: list[str] = []

    def fake_delete(url: str, **_: Any) -> _FakeResponse:
        calls.append(url)
        return _FakeResponse({"status": "canceled"})

    monkeypatch.setattr("extract_bench.inference.providers.extract.pulse.requests.delete", fake_delete)

    assert provider.cancel("invoice/doc-1") is True
    assert control.cancelled.is_set()
    assert calls == ["https://pulse.test/parse/parse-job-1"]
    assert provider.cancel("other") is False


def test_replacement_attempt_cannot_be_erased_by_old_attempt_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = _provider({"async_run": True})
    canceled_jobs: list[str] = []
    monkeypatch.setattr(provider, "_cancel_remote_job", canceled_jobs.append)

    old_control = provider._register_request("invoice/doc-1")
    assert provider._register_job("invoice/doc-1", old_control, "parse-old-job") is True

    new_control = provider._register_request("invoice/doc-1")
    assert old_control.cancelled.is_set()
    assert canceled_jobs == ["parse-old-job"]
    assert provider._register_job("invoice/doc-1", new_control, "extract-new-job") is True

    provider._clear_job("invoice/doc-1", old_control, "parse-old-job")
    provider._clear_request("invoice/doc-1", old_control)
    assert provider._attempts["invoice/doc-1"] is new_control
    assert provider._inflight_jobs["invoice/doc-1"] == (new_control, "extract-new-job")


def test_cancelled_attempt_never_submits() -> None:
    provider = _provider({"async_run": True})
    control = provider._register_request("invoice/doc-1")
    control.cancelled.set()
    calls = 0

    def submit(_: float) -> _FakeResponse:
        nonlocal calls
        calls += 1
        return _FakeResponse({"job_id": "should-not-exist"})

    with pytest.raises(ProviderPermanentError, match="cancelled by the benchmark runner"):
        provider._submit(
            submit,
            context="extract submission",
            control=control,
        )

    assert calls == 0


def test_job_accepted_after_runner_cancel_is_immediately_cancelled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = _provider({"async_run": True})
    control = provider._register_request("invoice/doc-1")
    control.cancelled.set()
    canceled_jobs: list[str] = []
    monkeypatch.setattr(provider, "_cancel_remote_job", canceled_jobs.append)

    with pytest.raises(ProviderPermanentError, match="cancelled by the benchmark runner"):
        provider._resolve_submission(
            {"parse_id": "parse-late-job"},
            context="extract",
            example_id="invoice/doc-1",
            control=control,
        )

    assert canceled_jobs == ["parse-late-job"]


def test_async_terminal_failure_includes_job_diagnostics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = _provider({"async_run": True, "poll_interval": 0.001, "poll_max_interval": 0.001})
    monkeypatch.setattr(
        "extract_bench.inference.providers.extract.pulse.requests.get",
        lambda *_args, **_kwargs: _FakeResponse(
            {"status": "failed", "error": {"detail": "dependency unavailable"}, "completed_at": "2026-09-10T00:00:00Z"}
        ),
    )

    control = provider._register_request("invoice/doc-1")
    with pytest.raises(ProviderPermanentError, match="dependency unavailable") as exc_info:
        provider._poll_job(
            "parse-job-1",
            context="schema",
            example_id="invoice/doc-1",
            control=control,
        )

    assert exc_info.value.job_id == "parse-job-1"
    assert exc_info.value.debug_payload["state"]["status"] == "failed"
    assert exc_info.value.debug_payload["poll_history"][0]["status"] == "failed"


def _usage(pages: int, credits: float | None) -> dict[str, Any]:
    return {
        "request": {"pages_processed": pages, "credits_used": credits},
        "org": {"pages_processed": 999_999, "credits_used": 999_999},
    }


@pytest.mark.parametrize("async_run", [False, True])
@pytest.mark.parametrize("effort", [False, True])
def test_v2_flow_downloads_both_results_and_prices_only_request_usage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    async_run: bool,
    effort: bool,
) -> None:
    """V2 must resolve both results without charging citation downloads as extraction latency."""
    source = tmp_path / "invoice.pdf"
    source.write_bytes(b"%PDF-1.4\n")
    schema = {"type": "object", "properties": {"title": {"type": "string"}}}
    pipeline = get_pipeline("pulse_schema_effort" if effort else "pulse_schema_non_effort")
    provider = _provider({**pipeline.config, "async_run": async_run})
    submitted: list[str] = []
    fetched: list[str] = []
    clock = [100.0]
    lifecycle = {"extract_ended": False, "parse_read": False}
    monkeypatch.setattr("extract_bench.inference.providers.extract.pulse.time.monotonic", lambda: clock[0])
    poll_errors = (
        [
            requests.ConnectionError("poll disconnect"),
            _FakeResponse({}, status_code=503),
            _FakeResponse({"status": "processing"}),
        ]
        if async_run
        else []
    )

    def post(url: str, **kwargs: Any) -> _FakeResponse:
        assert kwargs["headers"]["Pulse-Version"] == "2"
        assert kwargs["headers"]["x-api-key"] == "test-key"
        assert kwargs["allow_redirects"] is False
        clock[0] += 1.0
        submitted.append(url)
        if url.endswith("/parse"):
            fields = {name: value[1] for name, value in kwargs["files"] if name != "file"}
            assert json.loads(fields["config"]) == {
                "model": "ultra-2",
                "extensions": {"word_level_bounding_boxes": True},
            }
            assert fields.get("async") == ("true" if async_run else None)
            return _FakeResponse({"parse_id": "parse-1"}, status_code=202 if async_run else 200)
        assert url.endswith("/extract")
        assert lifecycle["parse_read"] is False, "first parse read deletes the source needed by Extract"
        if not async_run:
            lifecycle["extract_ended"] = True
        expected = {
            "parse_id": "parse-1",
            "config": {
                "input_schema": schema,
                "effort": "high" if effort else "low",
                "format": "all",
                "prompt": _PROMPT,
            },
        }
        if async_run:
            expected["async"] = True
        assert kwargs["json"] == expected
        return _FakeResponse({"extract_id": "extract-1"}, status_code=202 if async_run else 200)

    def get(url: str, **kwargs: Any) -> _FakeResponse:
        assert kwargs["headers"]["Pulse-Version"] == "2"
        assert kwargs["allow_redirects"] is False
        fetched.append(url)
        if url.endswith("/parse/parse-1"):
            return _FakeResponse({"parse_id": "parse-1", "status": "completed"})
        if url.endswith("/extract/extract-1"):
            if len(poll_errors) > 0:
                response = poll_errors.pop(0)
                if isinstance(response, requests.RequestException):
                    raise response
                return response
            lifecycle["extract_ended"] = True
            return _FakeResponse({"extract_id": "extract-1", "status": "completed"})
        clock[0] += 1.0
        if url.endswith("/parse/parse-1/result"):
            assert lifecycle["extract_ended"] is True, "parse result must wait for every downstream step"
            lifecycle["parse_read"] = True
            clock[0] += 30.0
            return _FakeResponse(
                {
                    "parse_id": "parse-1",
                    "markdown": "Invoice",
                    "elements": [
                        {
                            "id": "Title-0",
                            "category": "Title",
                            "content": "Invoice",
                            "page": 1,
                            "bbox": [0.1, 0.1, 0.4, 0.1, 0.4, 0.2, 0.1, 0.2],
                        },
                    ],
                    "usage": _usage(2, 2),
                }
            )
        assert url.endswith("/extract/extract-1/result")
        return _FakeResponse(
            {
                "extract_id": "extract-1",
                "extraction": {
                    "raw": {"title": "Invoice"},
                    "enriched": {
                        "title": {"value": "Invoice", "citation": [{"element_id": "Title-0"}], "confidence": 0.0}
                    },
                },
                "usage": _usage(2, 12 if effort else 2),
            }
        )

    monkeypatch.setattr("extract_bench.inference.providers.extract.pulse.requests.post", post)
    monkeypatch.setattr("extract_bench.inference.providers.extract.pulse.requests.get", get)
    raw = provider.run_inference(pipeline, _request(source, schema))
    output = provider.normalize(raw).output
    assert submitted == ["https://pulse.test/parse", "https://pulse.test/extract"]
    assert fetched.count("https://pulse.test/parse/parse-1/result") == 1
    assert fetched.count("https://pulse.test/extract/extract-1/result") == 1
    assert raw.latency_in_ms == 3_000
    assert raw.raw_output["citation_download_latency_in_ms"] == 31_000
    assert raw.raw_output["num_pages"] == 2
    assert raw.raw_output["credits_used"] == (14 if effort else 4)
    assert raw.raw_output["cost_usd"] == pytest.approx(0.21 if effort else 0.06)
    assert raw.raw_output["_cost_complete"] is True
    assert output.extracted_data == {"title": "Invoice"}
    assert [(c.field_path, c.page, c.bbox, c.confidence) for c in output.field_citations] == [
        ("title", 1, [0.1, 0.1, 0.3, 0.1], 0.0),
    ]


def test_v2_citations_resolve_cells_without_confusing_user_field_names() -> None:
    node = {
        "value": {"value": "v", "citation": [], "confidence": 0.5},
        "citation": {
            "value": "c",
            "citation": [{"element_id": "Table-1", "sub_element_id": "Table-1-r0c0"}],
            "confidence": 0.0,
        },
        "confidence": [
            {
                "amount": {
                    "value": 1,
                    "citation": [{"element_id": "Table-1", "sub_element_id": "missing-cell"}],
                    "confidence": 0.7,
                }
            }
        ],
    }
    anchors = _build_pulse_anchor_index(
        [
            {
                "id": "Table-1",
                "page": 2,
                "bbox": [0, 0, 1, 1],
                "cells": [
                    {
                        "id": "Table-1-r0c0",
                        "page": 2,
                        "content": "c",
                        "bbox": [0.2, 0.3, 0.4, 0.3, 0.4, 0.4, 0.2, 0.4],
                    }
                ],
            }
        ]
    )
    citations = _extract_v2_field_citations(node, anchors)
    assert [(c.field_path, c.page, c.bbox, c.confidence) for c in citations] == [
        ("value", None, None, 0.5),
        ("citation", 2, [0.2, 0.3, 0.2, 0.1], 0.0),
        ("confidence[0].amount", None, None, 0.7),
    ]


@pytest.mark.parametrize("schema_credits", [0, None])
def test_v2_zero_and_missing_usage_are_not_replaced_by_list_price(schema_credits: int | None) -> None:
    raw = {
        "_config": {"api_version": 2, "effort": True},
        "extract": {"usage": _usage(2, 0)},
        "schema": {"usage": _usage(2, schema_credits)},
    }
    _apply_usage_cost_fields(raw)
    assert raw["cost_usd"] == 0.0
    assert raw["extract_credits_used"] == 0
    assert raw.get("schema_credits_used") == schema_credits
    assert raw["_cost_complete"] is (schema_credits is not None)


@pytest.mark.parametrize("async_run", [False, True])
def test_downloaded_parse_charge_survives_later_extract_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    async_run: bool,
) -> None:
    from extract_bench.inference.events import bind_provider_event_sink

    source = tmp_path / "invoice.pdf"
    source.write_bytes(b"%PDF-1.4\n")
    pipeline = get_pipeline("pulse_schema_non_effort")
    provider = _provider({**pipeline.config, "async_run": async_run})
    events: list[tuple[str, dict[str, Any]]] = []

    def post(url: str, **kwargs: Any) -> _FakeResponse:
        if url.endswith("/parse"):
            return _FakeResponse({"parse_id": "parse-1"}, status_code=202 if async_run else 200)
        return _FakeResponse({"detail": "invalid schema"}, status_code=400)

    def get(url: str, **kwargs: Any) -> _FakeResponse:
        if url.endswith("/parse/parse-1"):
            return _FakeResponse({"status": "completed"})
        assert url.endswith("/parse/parse-1/result")
        return _FakeResponse({"parse_id": "parse-1", "elements": [], "usage": _usage(2, 9)})

    monkeypatch.setattr("extract_bench.inference.providers.extract.pulse.requests.post", post)
    monkeypatch.setattr("extract_bench.inference.providers.extract.pulse.requests.get", get)
    with bind_provider_event_sink(lambda event, data: events.append((event, data))):
        with pytest.raises(ProviderPermanentError, match="invalid schema"):
            provider.run_inference(
                pipeline, _request(source, {"type": "object", "properties": {"title": {"type": "string"}}})
            )
    charges = [data for event, data in events if event == "stage.completed" and data["stage"] == "extract"]
    assert len(charges) == 1
    assert charges[0]["raw_output"]["usage"]["request"]["credits_used"] == 9
    assert charges[0]["job_id"] == "parse-1"


def test_cancellation_during_v2_result_download_keeps_reported_usage(monkeypatch: pytest.MonkeyPatch) -> None:
    from extract_bench.inference.events import bind_provider_event_sink

    provider = _provider({"async_run": True})
    control = provider._register_request("doc")
    events: list[tuple[str, dict[str, Any]]] = []
    payload = {"parse_id": "parse-1", "usage": _usage(1, 3), "elements": []}

    def get(url: str, **kwargs: Any) -> _FakeResponse:
        if url.endswith("/result"):
            control.cancelled.set()
            return _FakeResponse(payload)
        return _FakeResponse({"status": "completed"})

    monkeypatch.setattr("extract_bench.inference.providers.extract.pulse.requests.get", get)
    monkeypatch.setattr(
        "extract_bench.inference.providers.extract.pulse.requests.delete", lambda *args, **kwargs: _FakeResponse({})
    )
    with bind_provider_event_sink(lambda event, data: events.append((event, data))):
        with pytest.raises(ProviderPermanentError, match="cancelled"):
            provider._get_job_result("parse-1", context="extract", control=control)
    completed = [data for event, data in events if event == "stage.completed"]
    assert completed[0]["raw_output"] == payload


@pytest.mark.parametrize(
    ("page", "selection", "expected"), [(1, "5-7", 5), (4, "1-3,6,8-end", 6), (6, "1-3,6,8-end", 9), (1, "5 - end", 5)]
)
def test_v2_relative_pages_return_to_original_pdf_coordinates(page: int, selection: str, expected: int) -> None:
    assert _source_page(page, selection) == expected


def test_v2_failed_parse_pages_stay_in_document_page_count() -> None:
    raw = {
        "_config": {"api_version": 2},
        "extract": {"usage": _usage(2, 2), "failed_pages": [3]},
        "schema": {"usage": _usage(2, 2)},
    }
    _apply_usage_cost_fields(raw)
    assert raw["num_pages"] == 3
    assert raw["cost_per_page_usd"] == pytest.approx(0.06 / 3)


@pytest.mark.parametrize("retryable", [False, True])
def test_terminal_schema_retry_uses_problem_metadata_not_error_prose(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    retryable: bool,
) -> None:
    source = tmp_path / "invoice.pdf"
    source.write_bytes(b"%PDF-1.4\n")
    pipeline = get_pipeline("pulse_schema_effort")
    provider = _provider(pipeline.config)
    monkeypatch.setattr(provider, "_extract_file", lambda *args, **kwargs: {"parse_id": "parse-1"})
    monkeypatch.setattr(
        provider, "_get_job_result", lambda *args, **kwargs: {"parse_id": "parse-1", "usage": _usage(1, 1)}
    )

    def schema(**kwargs: Any) -> dict[str, Any]:
        raise ProviderPermanentError(
            "schema failed",
            job_id="extract-1",
            debug_payload={
                "context": "schema",
                "state": {
                    "status": "failed",
                    "error": {
                        "code": "PROCESSING_FAILED",
                        "detail": "a summary that may change",
                        "retryable": retryable,
                    },
                },
            },
        )

    monkeypatch.setattr(provider, "_apply_schema", schema)
    expected = ProviderTransientError if retryable else ProviderPermanentError
    with pytest.raises(expected):
        provider.run_inference(
            pipeline, _request(source, {"type": "object", "properties": {"title": {"type": "string"}}})
        )


@pytest.mark.parametrize(
    ("code", "status", "expected"),
    [
        ("CAPACITY_EXCEEDED", 503, ProviderTransientError),
        ("RATE_LIMIT_EXCEEDED", 429, ProviderRateLimitError),
        ("FILE_DOWNLOAD_TIMEOUT", 504, ProviderTransientError),
        ("FILE_SOURCE_UNAVAILABLE", 503, ProviderTransientError),
        ("INTERNAL_ERROR", 503, ProviderPermanentError),
    ],
)
def test_submission_problem_retries_only_documented_no_job_errors(
    code: str,
    status: int,
    expected: type[ProviderError],
) -> None:
    with pytest.raises(expected):
        _provider()._handle_response(
            _FakeResponse({"code": code, "retryable": True, "detail": "temporary failure"}, status_code=status),
            context="extract submission",
            ambiguous_submission=True,
        )


def test_submission_error_with_job_id_polls_existing_job_without_reposting(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "invoice.pdf"
    source.write_bytes(b"%PDF-1.4\n")
    provider = _provider({"async_run": False})
    control = provider._register_request("doc")
    submitted = []
    fetched = []

    def post(url: str, **kwargs: Any) -> _FakeResponse:
        submitted.append(url)
        return _FakeResponse({"code": "PROCESSING_TIMEOUT", "retryable": True, "parse_id": "parse-1"}, status_code=504)

    def get(url: str, **kwargs: Any) -> _FakeResponse:
        fetched.append(url)
        return _FakeResponse({"parse_id": "parse-1", "status": "completed"})

    monkeypatch.setattr("extract_bench.inference.providers.extract.pulse.requests.post", post)
    monkeypatch.setattr("extract_bench.inference.providers.extract.pulse.requests.get", get)
    result = provider._extract_file(source, example_id="doc", control=control)
    assert result["parse_id"] == "parse-1"
    assert submitted == ["https://pulse.test/parse"]
    assert fetched == ["https://pulse.test/parse/parse-1"]


def test_v2_page_citation_survives_a_documented_null_bbox() -> None:
    anchors = _build_pulse_anchor_index([{"id": "Caption-2", "page": 3, "bbox": None, "content": "caption"}])
    citations = _extract_v2_field_citations(
        {"caption": {"value": "caption", "citation": [{"element_id": "Caption-2"}], "confidence": 0.9}},
        anchors,
    )
    assert [(c.page, c.bbox, c.confidence) for c in citations] == [(3, None, 0.9)]


def test_unknown_downstream_status_does_not_consume_parse_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "invoice.pdf"
    source.write_bytes(b"%PDF-1.4\n")
    pipeline = get_pipeline("pulse_schema_non_effort")
    provider = _provider(pipeline.config)
    canceled = []
    monkeypatch.setattr(provider, "_extract_file", lambda *args, **kwargs: {"parse_id": "parse-1"})
    monkeypatch.setattr(provider, "_cancel_remote_job", canceled.append)

    def schema(**kwargs: Any) -> dict[str, Any]:
        raise ProviderPermanentError("cannot poll accepted job", job_id="extract-1")

    def forbidden_read(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raise AssertionError("parse read could delete input while Extract is running")

    monkeypatch.setattr(provider, "_apply_schema", schema)
    monkeypatch.setattr(provider, "_get_job_result", forbidden_read)
    with pytest.raises(ProviderPermanentError, match="cannot poll"):
        provider.run_inference(
            pipeline, _request(source, {"type": "object", "properties": {"title": {"type": "string"}}})
        )
    assert canceled == ["extract-1"]


def test_lost_extract_submission_response_does_not_consume_parse_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A timeout without a job id can still hide a running Extract consumer."""
    source = tmp_path / "invoice.pdf"
    source.write_bytes(b"%PDF-1.4\n")
    pipeline = get_pipeline("pulse_schema_non_effort")
    provider = _provider({**pipeline.config, "async_run": False})
    submitted = []

    def post(url: str, **kwargs: Any) -> _FakeResponse:
        submitted.append(url)
        if url.endswith("/parse"):
            return _FakeResponse({"parse_id": "parse-1"})
        raise requests.Timeout("response was lost")

    def get(url: str, **kwargs: Any) -> _FakeResponse:
        raise AssertionError("a consuming read could destroy the unknown Extract's input")

    monkeypatch.setattr("extract_bench.inference.providers.extract.pulse.requests.post", post)
    monkeypatch.setattr("extract_bench.inference.providers.extract.pulse.requests.get", get)
    with pytest.raises(ProviderPermanentError, match="submission outcome is unknown"):
        provider.run_inference(
            pipeline, _request(source, {"type": "object", "properties": {"title": {"type": "string"}}})
        )
    assert submitted == ["https://pulse.test/parse", "https://pulse.test/extract"]
