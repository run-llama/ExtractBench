"""Offline tests for the Mindcaten extraction provider: HTTP flow, billing, citations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import requests

from extract_bench.inference.limits import ExecutionBudget
from extract_bench.inference.pipelines import get_pipeline
from extract_bench.inference.providers.base import (
    ProviderConfigError,
    ProviderPermanentError,
    ProviderRateLimitError,
    ProviderTransientError,
)
from extract_bench.inference.providers.extract import mindcaten as mindcaten_module
from extract_bench.inference.providers.extract.mindcaten import (
    MAX_POLL_OUTAGE_S,
    MindcatenExtractProvider,
    _citations,
)
from extract_bench.schemas.pipeline import PipelineSpec
from extract_bench.schemas.pipeline_io import InferenceRequest
from extract_bench.schemas.product import ProductType

API_URL = "https://api.example.test"
SCHEMA = {
    "type": "object",
    "properties": {
        "invoice_number": {"type": "string"},
        "rows": {"type": "array", "items": {"type": "object", "properties": {"item": {"type": "string"}}}},
    },
}
RESULT = {"invoice_number": "A-1", "rows": [{"item": "x"}, {"item": "y"}]}
CITATIONS = [
    {"field_path": "invoice_number", "page": 1, "bbox": [0.1, 0.2, 0.3, 0.05], "reference_text": "A-1"},
    {"field_path": "rows[1].item", "page": 4, "bbox": None, "reference_text": None},
]
PDF = b"%PDF-1.4\n"

CREATE = ("POST", f"{API_URL}/v1/extractions")
POLL = ("GET", f"{API_URL}/v1/extractions/ext_1")
CANCEL = ("POST", f"{API_URL}/v1/extractions/ext_1/cancel")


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
    job: dict[str, Any] = {"id": "ext_1", "object": "extraction", "status": status, "model": "m", "error": None}
    if status == "completed":
        job["result"] = {"data": RESULT, "citations": CITATIONS}
        job["usage"] = {"pages": 12, "cost_usd": 0.36}
    if status == "failed":
        job["error"] = {"code": "extraction_failed", "message": "the document could not be extracted"}
        job["usage"] = {"pages": None, "cost_usd": 0.05}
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
            return _FakeResponse(202, {"id": "ext_1", "status": "queued"})
        if (method, url) == POLL:
            return _job("completed")
        if (method, url) == CANCEL:
            return _job("cancelled")
        return _FakeResponse(404, {"error": {"code": "not_found", "message": f"{method} {url}"}})


@pytest.fixture
def provider(monkeypatch: pytest.MonkeyPatch) -> tuple[MindcatenExtractProvider, _FakeSession]:
    monkeypatch.setenv("MINDCATEN_API_KEY", "k")
    monkeypatch.setenv("MINDCATEN_API_URL", API_URL + "/")
    prov = MindcatenExtractProvider("mindcaten", {"poll_interval": 0})
    fake = _FakeSession()
    prov._session = fake  # type: ignore[assignment]
    return prov, fake


def _request(tmp_path: Path) -> tuple[PipelineSpec, InferenceRequest]:
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(PDF)
    pipeline = PipelineSpec(
        pipeline_name="mindcaten_test", provider_name="mindcaten", product_type=ProductType.EXTRACT, config={}
    )
    request = InferenceRequest(
        example_id="ex1", source_file_path=str(pdf), product_type=ProductType.EXTRACT, schema_override=SCHEMA
    )
    return pipeline, request


def test_registered_pipeline() -> None:
    spec = get_pipeline("mindcaten_extract")
    assert spec.provider_name == "mindcaten"
    assert spec.config == {}


def test_missing_key_or_url_is_a_config_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MINDCATEN_API_KEY", raising=False)
    monkeypatch.setenv("MINDCATEN_API_URL", API_URL)
    with pytest.raises(ProviderConfigError):
        MindcatenExtractProvider("mindcaten", {})
    monkeypatch.setenv("MINDCATEN_API_KEY", "k")
    monkeypatch.delenv("MINDCATEN_API_URL")
    with pytest.raises(ProviderConfigError):
        MindcatenExtractProvider("mindcaten", {})
    monkeypatch.setenv("MINDCATEN_API_URL", "api.example.test")
    with pytest.raises(ProviderConfigError):
        MindcatenExtractProvider("mindcaten", {})


def test_the_key_is_sent_as_a_bearer_token_to_the_configured_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MINDCATEN_API_KEY", "k")
    monkeypatch.setenv("MINDCATEN_API_URL", API_URL + "/")
    prov = MindcatenExtractProvider("mindcaten", {})
    assert prov._session.headers["Authorization"] == "Bearer k"
    assert prov._api_url == API_URL


def test_run_inference_sends_the_file_with_the_schema_and_bills_the_job(
    provider: tuple[MindcatenExtractProvider, _FakeSession], tmp_path: Path
) -> None:
    prov, fake = provider
    fake.script[POLL] = [_job("queued"), _job("running")]

    raw = prov.run_inference(*_request(tmp_path))

    assert fake.calls == [CREATE, POLL, POLL, POLL]
    assert json.loads(fake.sent[0]["data"]["schema"]) == SCHEMA
    assert fake.sent[0]["files"]["file"] == ("doc.pdf", PDF, "application/pdf")
    assert raw.raw_output["num_pages"] == 12
    assert raw.raw_output["cost_usd"] == pytest.approx(0.36)
    assert raw.raw_output["cost_per_page_usd"] == pytest.approx(0.03)

    normalized = prov.normalize(type(raw).model_validate_json(raw.model_dump_json()))
    assert normalized.output.extracted_data == RESULT
    assert [(c.field_path, c.page, c.bbox, c.reference_text) for c in normalized.output.field_citations] == [
        ("invoice_number", 1, [0.1, 0.2, 0.3, 0.05], "A-1"),
        ("rows[1].item", 4, None, None),
    ]


def test_failed_job_is_permanent_and_keeps_its_bill(
    provider: tuple[MindcatenExtractProvider, _FakeSession], tmp_path: Path
) -> None:
    prov, fake = provider
    fake.script[POLL] = [_job("failed")]
    with pytest.raises(ProviderPermanentError) as caught:
        prov.run_inference(*_request(tmp_path))
    assert fake.calls == [CREATE, POLL]  # no second job
    assert caught.value.job_id == "ext_1"
    assert caught.value.debug_payload["cost_accounting"] == {"known_cost_usd": 0.05, "complete": True}


def test_cancelled_job_is_permanent(provider: tuple[MindcatenExtractProvider, _FakeSession], tmp_path: Path) -> None:
    prov, fake = provider
    fake.script[POLL] = [_job("cancelled")]
    with pytest.raises(ProviderPermanentError):
        prov.run_inference(*_request(tmp_path))


@pytest.mark.parametrize(
    ("status", "error"),
    [
        (429, ProviderRateLimitError),
        (503, ProviderTransientError),
        (502, ProviderPermanentError),
        (400, ProviderPermanentError),
        (401, ProviderPermanentError),
    ],
)
def test_job_start_errors(
    provider: tuple[MindcatenExtractProvider, _FakeSession], tmp_path: Path, status: int, error: type[Exception]
) -> None:
    prov, fake = provider
    fake.script[CREATE] = [_FakeResponse(status, {"error": {"code": "x", "message": "no"}})]
    with pytest.raises(error):
        prov.run_inference(*_request(tmp_path))
    assert fake.calls == [CREATE]


def test_polling_rides_out_transient_errors(
    provider: tuple[MindcatenExtractProvider, _FakeSession], tmp_path: Path
) -> None:
    prov, fake = provider
    fake.script[POLL] = [requests.ConnectionError("reset"), _FakeResponse(502), _job("running")]
    raw = prov.run_inference(*_request(tmp_path))
    assert raw.raw_output["job"]["status"] == "completed"
    assert CANCEL not in fake.calls


class _Clock:
    """A clock that moves on by ``step`` seconds each time it is read."""

    def __init__(self, step: float) -> None:
        self.now = 0.0
        self.step = step

    def __call__(self) -> float:
        self.now += self.step
        return self.now


def test_polling_rides_out_many_errors_in_a_short_time(
    provider: tuple[MindcatenExtractProvider, _FakeSession], tmp_path: Path
) -> None:
    prov, fake = provider
    fake.script[POLL] = [requests.ConnectionError("down") for _ in range(50)]
    raw = prov.run_inference(*_request(tmp_path))
    assert raw.raw_output["job"]["status"] == "completed"
    assert CANCEL not in fake.calls


def test_polling_errors_that_last_too_long_cancel_the_job(
    provider: tuple[MindcatenExtractProvider, _FakeSession], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prov, fake = provider
    monkeypatch.setattr(mindcaten_module, "monotonic", _Clock(MAX_POLL_OUTAGE_S / 4))
    fake.script[POLL] = [_FakeResponse(500) for _ in range(8)]
    with pytest.raises(ProviderPermanentError):
        prov.run_inference(*_request(tmp_path))
    assert fake.calls.count(POLL) == 5  # the first error, then four more quarters of the limit
    assert fake.calls[-1] == CANCEL


def test_an_answer_between_errors_starts_the_count_again(
    provider: tuple[MindcatenExtractProvider, _FakeSession], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prov, fake = provider
    monkeypatch.setattr(mindcaten_module, "monotonic", _Clock(MAX_POLL_OUTAGE_S / 4))
    down = [requests.ConnectionError("down") for _ in range(7)]
    fake.script[POLL] = [*down[:3], _job("running"), *down[3:]]
    raw = prov.run_inference(*_request(tmp_path))
    assert raw.raw_output["job"]["status"] == "completed"
    assert CANCEL not in fake.calls


def test_polling_stops_at_once_on_an_error_that_will_not_pass(
    provider: tuple[MindcatenExtractProvider, _FakeSession], tmp_path: Path
) -> None:
    prov, fake = provider
    fake.script[POLL] = [_FakeResponse(404, {"error": {"code": "not_found", "message": "no such job"}})]
    with pytest.raises(ProviderPermanentError):
        prov.run_inference(*_request(tmp_path))
    assert fake.calls.count(POLL) == 1
    assert fake.calls[-1] == CANCEL


def test_deadline_cancels_the_job(provider: tuple[MindcatenExtractProvider, _FakeSession], tmp_path: Path) -> None:
    prov, fake = provider
    budget = ExecutionBudget(3600)
    fake.script[POLL] = [_job("running")]
    # The runner's per-file timeout fires while the job is still running.
    fake.on_request = lambda method, url: budget.cancel() if (method, url) == POLL else None
    with budget.activate(), pytest.raises(TimeoutError):
        prov.run_inference(*_request(tmp_path))
    assert fake.calls[-1] == CANCEL


def test_missing_result_is_a_failure(provider: tuple[MindcatenExtractProvider, _FakeSession], tmp_path: Path) -> None:
    prov, fake = provider
    done = _job("completed")
    done._payload["result"] = {"data": None, "citations": []}
    fake.script[POLL] = [done]
    raw = prov.run_inference(*_request(tmp_path))
    with pytest.raises(ProviderPermanentError):
        prov.normalize(raw)


def test_citations_skip_what_they_cannot_place_and_keep_boxes_on_the_page() -> None:
    citations = _citations(
        [
            {"field_path": "a", "page": 2, "bbox": [0.9, 0.9, 0.2, 0.2], "reference_text": "x"},
            {"field_path": "b", "page": 1, "bbox": [0.1, 0.1, 0.0, 0.1]},
            {"field_path": "c", "page": 0, "bbox": [0.1, 0.1, 0.1, 0.1]},
            {"field_path": "", "page": 1},
            {"field_path": "d", "page": True},
            {"field_path": "e", "page": 3, "bbox": [0.1, float("nan"), 0.1, 0.1], "reference_text": 5},
            "not an entry",
        ]
    )
    assert [(c.field_path, c.page, c.bbox, c.reference_text, c.source) for c in citations] == [
        ("a", 2, [0.9, 0.9, 0.1, 0.1], "x", "mindcaten"),
        ("b", 1, None, None, "mindcaten"),
        ("e", 3, None, None, "mindcaten"),
    ]
    assert _citations(None) == []
