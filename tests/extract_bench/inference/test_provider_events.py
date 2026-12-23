"""Provider progress belongs to its attempt even when a paid stage fails."""

import asyncio
import errno
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from extract_bench.inference.events import ProviderEventError, bind_provider_event_sink, emit_provider_event


def test_event_context_survives_worker_handoff_and_is_reset_after_failure() -> None:
    received = []

    def fail() -> None:
        emit_provider_event("vendor.job_created", job_id="accepted")
        raise RuntimeError("poll failed")

    async def run() -> None:
        with bind_provider_event_sink(lambda event, data: received.append((event, data))):
            await asyncio.to_thread(fail)

    with pytest.raises(RuntimeError, match="poll failed"):
        asyncio.run(run())
    emit_provider_event("unbound")
    assert received == [("vendor.job_created", {"job_id": "accepted"})]


def test_sink_failure_waits_for_vendor_work_then_fails_permanently() -> None:
    completed = []

    def record(event: str, payload: object) -> None:
        raise OSError(errno.ENOSPC, "trace disk full")

    with pytest.raises(ProviderEventError) as caught:
        with bind_provider_event_sink(record):
            emit_provider_event("vendor.job_created", job_id="paid-job")
            completed.append("poll completed")
    assert completed == ["poll completed"]
    assert caught.value.debug_payload["provider_event_failure"]["payload"]["job_id"] == "paid-job"
    assert isinstance(caught.value.__cause__, OSError)
    emit_provider_event("unbound")


def test_pulse_trace_disk_failure_does_not_prevent_remote_cancellation(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("requests")
    from extract_bench.inference.providers.extract.pulse import PulseExtractProvider

    provider = PulseExtractProvider("pulse_extract", {"api_key": "test"})
    delete = Mock(return_value=SimpleNamespace(status_code=200))
    monkeypatch.setattr("extract_bench.inference.providers.extract.pulse.requests.delete", delete)

    def record(event: str, payload: object) -> None:
        raise OSError(errno.ENOSPC, "trace disk full")

    with pytest.raises(ProviderEventError) as caught, bind_provider_event_sink(record):
        provider._cancel_remote_job("parse-paid-job")
    assert caught.value.debug_payload["provider_event_failure"]["payload"]["job_id"] == "parse-paid-job"
    delete.assert_called_once()
    assert delete.call_args.args[0].endswith("/parse/parse-paid-job")


@pytest.mark.parametrize("job_id", [None, "current-job"])
def test_sink_failure_does_not_replace_current_error_with_predecessor_job_id(job_id: str | None) -> None:
    from extract_bench.inference.providers.base import ProviderPermanentError

    expected = ProviderPermanentError("new submission rejected", job_id=job_id)

    def record(event: str, payload: object) -> None:
        raise OSError("trace disk full")

    with pytest.raises(ProviderPermanentError) as caught:
        with bind_provider_event_sink(record) as capture:
            emit_provider_event("vendor.cancellation_requested", job_id="previous-job")
            raise expected
    assert caught.value is expected
    assert caught.value.job_id == job_id
    assert capture.failure is not None
    assert capture.failure.debug_payload["provider_event_failure"]["payload"]["job_id"] == "previous-job"
