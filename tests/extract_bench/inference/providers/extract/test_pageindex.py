"""Offline tests for the PageIndex Page Extract provider: HTTP flow, billing, citations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import requests

from extract_bench.inference.events import bind_provider_event_sink
from extract_bench.inference.limits import ExecutionBudget
from extract_bench.inference.pipelines import get_pipeline
from extract_bench.inference.providers.base import (
    ProviderConfigError,
    ProviderPermanentError,
    ProviderRateLimitError,
    ProviderTransientError,
)
from extract_bench.inference.providers.extract.pageindex import (
    API_URL,
    MAX_POLL_ERRORS,
    PageIndexExtractProvider,
    _citations,
)
from extract_bench.schemas.pipeline import PipelineSpec
from extract_bench.schemas.pipeline_io import InferenceRequest
from extract_bench.schemas.product import ProductType

SCHEMA = {
    "type": "object",
    "properties": {
        "invoice_number": {"type": "string"},
        "rows": {"type": "array", "items": {"type": "object", "properties": {"item": {"type": "string"}}}},
    },
}
RESULT = {"invoice_number": "A-1", "rows": [{"item": "x", "amount": 1}, {"item": "y", "amount": 2}]}
PDF = b"%PDF-1.4\n"
CONFIGURATION = {"data_schema": SCHEMA, "tier": "standard", "cite_sources": True}
V2_CONFIGURATION = {
    "data_schema": SCHEMA,
    "model": "page-extract-2",
    "cite_sources": "box",
    "confidence_scores": True,
}

CREATE = ("POST", f"{API_URL}/extract")
POLL = ("GET", f"{API_URL}/extract/job_1")
CANCEL = ("POST", f"{API_URL}/extract/job_1/cancel")


class _FakeResponse:
    def __init__(self, status_code: int, payload: Any = None):
        self.status_code = status_code
        self.ok = status_code < 400
        self._payload = payload
        self.text = "" if payload is None else str(payload)

    def json(self) -> Any:
        if self._payload is None:
            raise ValueError("no JSON")
        return self._payload


def _job(status: str) -> _FakeResponse:
    job: dict[str, Any] = {"id": "job_1", "status": status, "doc_id": None}
    if status == "completed":
        job["extract_result"] = RESULT
        job["extract_metadata"] = {"field_metadata": {"/rows/1": {"page": 4}}}
        job["usage"] = {"pages": 12, "credits": 36}  # one credit is one US cent
    if status == "failed":
        job["error_code"] = "unfinished"
        job["error_message"] = "The document could not be finished."
    return _FakeResponse(200, job)


class _FakeSession:
    """Scripted API: start the job with the file -> poll (completed).

    ``script[(method, url)]`` holds responses, or exceptions to raise, served first and in order.
    """

    def __init__(self) -> None:
        self.headers: dict[str, str] = {}
        self.calls: list[tuple[str, str]] = []
        self.sent: list[dict[str, Any]] = []
        self.script: dict[tuple[str, str], list[Any]] = {}
        self.on_request: Any = None

    def request(self, method: str, url: str, **kwargs: Any) -> _FakeResponse:
        self.calls.append((method, url))
        self.sent.append(kwargs)
        if self.on_request is not None:
            self.on_request(method, url)
        if self.script.get((method, url)):
            response = self.script[(method, url)].pop(0)
            if isinstance(response, Exception):
                raise response
            return response
        if (method, url) == CREATE:
            return _FakeResponse(202, {"id": "job_1", "status": "pending", "doc_id": None})
        if (method, url) == POLL:
            return _job("completed")
        if (method, url) == CANCEL:
            return _job("cancelled")
        return _FakeResponse(404, {"detail": f"{method} {url}"})


@pytest.fixture
def provider(monkeypatch: pytest.MonkeyPatch) -> tuple[PageIndexExtractProvider, _FakeSession]:
    monkeypatch.setenv("PAGEINDEX_API_KEY", "k")
    prov = PageIndexExtractProvider("pageindex", {"tier": "standard", "poll_interval": 0})
    fake = _FakeSession()
    prov._session = fake  # type: ignore[assignment]
    return prov, fake


def _request(tmp_path: Path) -> tuple[PipelineSpec, InferenceRequest]:
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(PDF)
    pipeline = PipelineSpec(
        pipeline_name="pageindex_test", provider_name="pageindex", product_type=ProductType.EXTRACT, config={}
    )
    request = InferenceRequest(
        example_id="ex1", source_file_path=str(pdf), product_type=ProductType.EXTRACT, schema_override=SCHEMA
    )
    return pipeline, request


@pytest.mark.parametrize(
    ("pipeline_name", "model"),
    [
        ("pageindex_page_extract_2", "page-extract-2"),
        ("pageindex_page_extract_2_pro", "page-extract-2-pro"),
    ],
)
def test_registered_page_extract_2_pipelines(pipeline_name: str, model: str) -> None:
    pipeline = get_pipeline(pipeline_name)
    assert pipeline.provider_name == "pageindex"
    assert pipeline.config == {
        "model": model,
        "cite_sources": "box",
        "confidence_scores": True,
    }


@pytest.mark.parametrize("tier", ["standard", "pro", "max"])
def test_registered_pipeline(tier: str) -> None:
    pipeline = get_pipeline(f"pageindex_extract_{tier}")
    assert pipeline.provider_name == "pageindex"
    assert pipeline.config == {"tier": tier}


def test_empty_model_is_a_config_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PAGEINDEX_API_KEY", "k")
    with pytest.raises(ProviderConfigError, match="model must be a non-empty string"):
        PageIndexExtractProvider("pageindex", {"model": ""})


def test_tier_and_model_together_is_a_config_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PAGEINDEX_API_KEY", "k")
    with pytest.raises(ProviderConfigError, match="Cannot specify both 'tier' and 'model'"):
        PageIndexExtractProvider("pageindex", {"tier": "standard", "model": "page-extract-2"})


def test_unknown_tier_is_a_config_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PAGEINDEX_API_KEY", "k")
    with pytest.raises(ProviderConfigError, match="tier must be one of"):
        PageIndexExtractProvider("pageindex", {"tier": "ultra"})


def test_missing_key_is_a_config_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PAGEINDEX_API_KEY", raising=False)
    with pytest.raises(ProviderConfigError, match="PAGEINDEX_API_KEY"):
        PageIndexExtractProvider("pageindex", {"tier": "standard"})


def test_run_inference_sends_the_file_with_the_job_and_bills_only_the_extraction(
    provider: tuple[PageIndexExtractProvider, _FakeSession], tmp_path: Path
) -> None:
    prov, fake = provider
    fake.script[POLL] = [_job("running")]

    raw = prov.run_inference(*_request(tmp_path))

    assert fake.calls == [CREATE, POLL, POLL]
    assert json.loads(fake.sent[0]["data"]["configuration"]) == CONFIGURATION
    assert "doc_id" not in fake.sent[0]["data"]
    assert fake.sent[0]["files"]["file"][1] == PDF
    assert raw.raw_output["num_pages"] == 12
    assert raw.raw_output["cost_usd"] == pytest.approx(0.36)
    assert raw.raw_output["cost_per_page_usd"] == pytest.approx(0.03)

    normalized = prov.normalize(type(raw).model_validate_json(raw.model_dump_json()))
    assert normalized.output.extracted_data == RESULT
    assert {(c.field_path, c.page, c.bbox) for c in normalized.output.field_citations} == {
        ("rows[1].item", 4, None),
        ("rows[1].amount", 4, None),
    }


def test_failed_job_is_retried_from_the_first_start(
    provider: tuple[PageIndexExtractProvider, _FakeSession], tmp_path: Path
) -> None:
    prov, fake = provider
    fake.script[POLL] = [_job("failed")]
    with pytest.raises(ProviderTransientError, match="could not be finished") as failed:
        prov.run_inference(*_request(tmp_path))
    # The failed job is not charged.
    assert failed.value.debug_payload["cost_accounting"] == {"known_cost_usd": 0.0, "complete": True}

    # The runner's retry sends the file again, which starts a new job.
    first_start = prov._started["ex1"]
    raw = prov.run_inference(*_request(tmp_path))
    assert fake.calls.count(CREATE) == 2
    assert raw.started_at == first_start
    assert raw.raw_output["cost_usd"] == pytest.approx(0.36)
    assert "ex1" not in prov._started


def test_each_job_is_recorded_when_it_starts_and_billed_when_it_ends(
    provider: tuple[PageIndexExtractProvider, _FakeSession], tmp_path: Path
) -> None:
    prov, fake = provider
    fake.script[POLL] = [_job("failed")]
    events: list[tuple[str, dict[str, Any]]] = []
    with bind_provider_event_sink(lambda event, payload: events.append((event, dict(payload)))):
        with pytest.raises(ProviderTransientError):
            prov.run_inference(*_request(tmp_path))
        prov.run_inference(*_request(tmp_path))
    bills = [(p["component_id"], p["cost_usd"], p["usage"]) for e, p in events if e == "cost.component"]
    assert bills == [
        ("pageindex/extract/job_1", None, {}),
        ("pageindex/extract/job_1", 0.0, {"status": "failed", "error_code": "unfinished"}),
        ("pageindex/extract/job_1", None, {}),
        ("pageindex/extract/job_1", pytest.approx(0.36), {"pages": 12, "credits": 36}),
    ]


def test_cancelled_job_is_permanent(provider: tuple[PageIndexExtractProvider, _FakeSession], tmp_path: Path) -> None:
    prov, fake = provider
    fake.script[POLL] = [_job("cancelled")]
    with pytest.raises(ProviderPermanentError, match="cancelled"):
        prov.run_inference(*_request(tmp_path))


@pytest.mark.parametrize(
    ("response", "error"),
    [
        (_FakeResponse(503, {"detail": "The job could not be queued. Try again."}), ProviderTransientError),
        (_FakeResponse(429), ProviderRateLimitError),
        # The job may have started: a retry would bill a second one.
        (_FakeResponse(502), ProviderPermanentError),
        (_FakeResponse(500), ProviderPermanentError),
        (requests.ReadTimeout("slow"), ProviderPermanentError),
        (requests.ConnectionError("reset"), ProviderPermanentError),
        (_FakeResponse(402, {"detail": "insufficient_credits"}), ProviderPermanentError),
        (_FakeResponse(400, {"detail": "The PDF is encrypted."}), ProviderPermanentError),
    ],
)
def test_job_start_errors(
    provider: tuple[PageIndexExtractProvider, _FakeSession], tmp_path: Path, response: Any, error: type
) -> None:
    prov, fake = provider
    fake.script[CREATE] = [response]
    with pytest.raises(error):
        prov.run_inference(*_request(tmp_path))
    assert POLL not in fake.calls


def test_polling_rides_out_transient_errors(
    provider: tuple[PageIndexExtractProvider, _FakeSession], tmp_path: Path
) -> None:
    prov, fake = provider
    fake.script[POLL] = [requests.ConnectionError("reset"), _FakeResponse(502), _FakeResponse(429)]
    raw = prov.run_inference(*_request(tmp_path))
    assert raw.raw_output["job"]["status"] == "completed"
    assert fake.calls.count(CREATE) == 1


def test_polling_errors_in_a_row_cancel_the_job(
    provider: tuple[PageIndexExtractProvider, _FakeSession], tmp_path: Path
) -> None:
    prov, fake = provider
    fake.script[POLL] = [_FakeResponse(503)] * MAX_POLL_ERRORS
    with pytest.raises(ProviderPermanentError, match="Polling job job_1 failed"):
        prov.run_inference(*_request(tmp_path))
    assert fake.calls[-1] == CANCEL


def test_deadline_cancels_the_job(provider: tuple[PageIndexExtractProvider, _FakeSession], tmp_path: Path) -> None:
    prov, fake = provider
    budget = ExecutionBudget(3600)
    fake.script[POLL] = [_job("running")]
    # The runner's per-file timeout fires while the job is still running.
    fake.on_request = lambda method, url: budget.cancel() if (method, url) == POLL else None
    with budget.activate(), pytest.raises(TimeoutError):
        prov.run_inference(*_request(tmp_path))
    assert fake.calls[-1] == CANCEL


def test_missing_result_is_a_failure(provider: tuple[PageIndexExtractProvider, _FakeSession], tmp_path: Path) -> None:
    prov, fake = provider
    raw = prov.run_inference(*_request(tmp_path))
    raw.raw_output["job"]["extract_result"] = None
    with pytest.raises(ProviderPermanentError, match="no JSON object"):
        prov.normalize(raw)


def test_citations_follow_pointers_and_skip_what_they_cannot_place() -> None:
    data = {"a/b": [{"x": 1, "y": {"z": 2}}], "tags": ["t0", "t1"]}
    metadata = {
        "/a~1b/0": {"page": 2},
        "/tags/1": {"page": 5},
        "/tags/9": {"page": 1},  # out of range
        "/missing/0": {"page": 1},
        "/a~1b/0/x": {"page": 0},  # not a page
    }
    assert {(c.field_path, c.page) for c in _citations(data, metadata)} == {
        ("a/b[0].x", 2),
        ("a/b[0].y.z", 2),
        ("tags[1]", 5),
    }
    assert _citations(data, None) == []


def test_a_value_cited_on_its_own_keeps_its_page_over_its_items() -> None:
    data = {"rows": [{"name": "a", "total": 3}], "phone": None}
    metadata = {
        "/rows/0/name": {"page": 4, "box": [0.1, 0.2, 0.35, 0.25], "confidence": 0.91},
        "/rows/0": {"page": 2, "box": [0.05, 0.15, 0.95, 0.3], "confidence": 0.5},  # container box/conf not smeared
        "/phone": {"page": 1},  # a null is cited too, without a box
    }
    citations = _citations(data, metadata)
    assert sorted((c.field_path, c.page, c.bbox, c.confidence) for c in citations) == [
        ("phone", 1, None, None),
        ("rows[0].name", 4, [0.1, 0.2, 0.25, 0.05], 0.91),
        ("rows[0].total", 2, None, None),
    ]


def test_citations_keep_pageless_confidence_and_filter_invalid_values() -> None:
    data = {"rows": [{"a": 1, "b": 2}], "derived": 99, "bad_box": "x", "bad_types": "y"}
    metadata = {
        "/rows/0": {"page": 3},
        "/rows/0/a": {"confidence": 0.82},  # inherits row page and keeps own confidence
        "/rows/0/b": {"box": [0.1, 0.2, 0.3, 0.4], "confidence": 0.75},  # inherits row page + own box & conf
        "/derived": {"confidence": 0.64},  # no page at all, still emits confidence-only citation
        "/bad_box": {"page": 1, "box": [0.5, 0.2, 0.4, 0.3], "confidence": 1.25},  # invalid box dropped, conf clamped
        "/bad_types": {"page": True, "box": [0.1, 0.2, 0.3, 0.4], "confidence": False},  # bools rejected -> omitted
    }
    citations = _citations(data, metadata)
    by_path = {c.field_path: (c.page, c.bbox, c.confidence) for c in citations}
    assert by_path == {
        "rows[0].a": (3, None, 0.82),
        "rows[0].b": (3, [0.1, 0.2, 0.2, 0.2], 0.75),
        "derived": (None, None, 0.64),
        "bad_box": (1, None, 1.0),
    }


def test_v2_sends_model_box_and_confidence_without_tier(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("PAGEINDEX_API_KEY", "k")
    prov = PageIndexExtractProvider(
        "pageindex",
        {"model": "page-extract-2", "cite_sources": "box", "confidence_scores": True, "poll_interval": 0},
    )
    fake = _FakeSession()
    v2_job = _FakeResponse(
        200,
        {
            "id": "job_1",
            "status": "completed",
            "doc_id": None,
            "configuration": {"model": "page-extract-2", "cite_sources": "box", "confidence_scores": True},
            "extract_result": RESULT,
            "extract_metadata": {
                "field_metadata": {
                    "/invoice_number": {"confidence": 0.77},
                    "/rows/1": {"page": 4},
                    "/rows/1/item": {"page": 4, "box": [0.1, 0.2, 0.3, 0.25], "confidence": 0.92},
                    "/rows/1/amount": {"page": 4, "box": [0.7, 0.2, 0.8, 0.25], "confidence": 0.95},
                }
            },
            "usage": {"pages": 12, "credits": 60},
        },
    )
    fake.script[POLL] = [v2_job]
    prov._session = fake  # type: ignore[assignment]

    raw = prov.run_inference(*_request(tmp_path))
    sent_conf = json.loads(fake.sent[0]["data"]["configuration"])
    assert sent_conf == V2_CONFIGURATION
    assert "tier" not in sent_conf
    assert raw.raw_output["model"] == "page-extract-2"
    assert "tier" not in raw.raw_output
    assert raw.raw_output["cost_usd"] == pytest.approx(0.60)
    assert raw.raw_output["cost_per_page_usd"] == pytest.approx(0.05)

    normalized = prov.normalize(type(raw).model_validate_json(raw.model_dump_json()))
    by_path = {c.field_path: (c.page, c.bbox, c.confidence) for c in normalized.output.field_citations}
    assert by_path == {
        "invoice_number": (None, None, 0.77),
        "rows[1].item": (4, [0.1, 0.2, 0.2, 0.05], 0.92),
        "rows[1].amount": (4, [0.7, 0.2, 0.1, 0.05], 0.95),
    }


def test_v2_pro_sends_model_box_and_confidence_without_tier(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("PAGEINDEX_API_KEY", "k")
    prov = PageIndexExtractProvider(
        "pageindex",
        {"model": "page-extract-2-pro", "cite_sources": "box", "confidence_scores": True, "poll_interval": 0},
    )
    fake = _FakeSession()
    fake.script[POLL] = [
        _FakeResponse(
            200,
            {
                "id": "job_1",
                "status": "completed",
                "doc_id": None,
                "configuration": {"model": "page-extract-2-pro", "cite_sources": "box", "confidence_scores": True},
                "extract_result": RESULT,
                "extract_metadata": {"field_metadata": {"/rows/1/item": {"page": 4, "box": [0.1, 0.2, 0.3, 0.25]}}},
                "usage": {"pages": 12, "credits": 144},
            },
        )
    ]
    prov._session = fake  # type: ignore[assignment]

    raw = prov.run_inference(*_request(tmp_path))
    assert fake.calls == [CREATE, POLL]
    sent_conf = json.loads(fake.sent[0]["data"]["configuration"])
    assert sent_conf == {
        "data_schema": SCHEMA,
        "model": "page-extract-2-pro",
        "cite_sources": "box",
        "confidence_scores": True,
    }
    assert "tier" not in sent_conf
    assert raw.raw_output["model"] == "page-extract-2-pro"
    assert "tier" not in raw.raw_output
    assert raw.raw_output["cost_usd"] == pytest.approx(1.44)
    assert raw.raw_output["cost_per_page_usd"] == pytest.approx(0.12)
