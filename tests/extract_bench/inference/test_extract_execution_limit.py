"""Extract deadlines must not be multiplied by retries or pipeline overrides."""

from concurrent.futures import Future
from pathlib import Path
from unittest.mock import Mock

import pytest

from extract_bench.inference.limits import EXTRACT_HARD_TIMEOUT_S
from extract_bench.inference.providers.base import ProviderPermanentError
from extract_bench.inference.runner import InferenceRunner
from extract_bench.schemas.pipeline import PipelineSpec
from extract_bench.schemas.pipeline_io import InferenceRequest
from extract_bench.schemas.product import ProductType


@pytest.mark.parametrize(
    "options",
    [
        {"per_file_timeout": EXTRACT_HARD_TIMEOUT_S + 1},
        {"per_file_timeout": float("inf")},
        {"per_file_timeout": float("nan")},
        {"per_file_timeout": 0},
        {"timeout_retries": 1},
    ],
)
def test_extract_cannot_extend_its_budget_with_overrides_or_timeout_retries(tmp_path: Path, options: dict) -> None:
    pipeline = PipelineSpec(pipeline_name="test", provider_name="test", product_type=ProductType.EXTRACT)
    with pytest.raises(ValueError):
        InferenceRunner(provider=Mock(), pipeline=pipeline, output_dir=tmp_path, use_rich=False, **options)


def test_coding_agent_rejects_a_shorter_document_deadline(tmp_path: Path) -> None:
    pipeline = PipelineSpec(pipeline_name="agent", provider_name="codex_glm_extract", product_type=ProductType.EXTRACT)
    with pytest.raises(ValueError, match="document deadline"):
        InferenceRunner(provider=Mock(), pipeline=pipeline, output_dir=tmp_path, per_file_timeout=1800)


def test_cancelled_document_cannot_submit_another_billed_request(tmp_path: Path) -> None:
    provider = Mock()
    pipeline = PipelineSpec(pipeline_name="test", provider_name="test", product_type=ProductType.EXTRACT)
    runner = InferenceRunner(provider=provider, pipeline=pipeline, output_dir=tmp_path, use_rich=False)
    try:
        future: Future = Future()
        runner._signal_cancel_and_cancel_future("doc", future)
        request = InferenceRequest(example_id="doc", source_file_path="unused.pdf", product_type=ProductType.EXTRACT)
        with pytest.raises(ProviderPermanentError, match="deadline exceeded"):
            runner._run_provider_inference(request)
        provider.run_inference.assert_not_called()
        provider.cancel.assert_called_once_with("doc")
    finally:
        runner.shutdown()


def test_registered_extract_pipelines_do_not_shorten_the_shared_deadline() -> None:
    from extract_bench.inference.pipelines.extract import register_extract_pipelines

    pipelines: list[PipelineSpec] = []
    register_extract_pipelines(pipelines.append)
    offenders = {
        p.pipeline_name: p.per_file_timeout
        for p in pipelines
        if p.per_file_timeout not in (None, EXTRACT_HARD_TIMEOUT_S)
    }
    assert offenders == {}


def test_healthy_pending_polls_do_not_back_off(monkeypatch: pytest.MonkeyPatch) -> None:
    import time

    from extract_bench.inference.providers.extract import pulse

    provider = pulse.PulseExtractProvider("pulse_extract", {"api_key": "test", "poll_interval": 2.5})
    control = pulse._AttemptControl(deadline=time.monotonic() + 100)
    waits: list[float] = []

    def wait(control: object, seconds: float, **kwargs: object) -> None:
        waits.append(seconds)

    monkeypatch.setattr(provider, "_interruptible_wait", wait)
    states = iter([{"status": "queued"}] * 4 + [{"status": "completed"}])
    response = Mock(status_code=200)
    response.json.side_effect = lambda: next(states)
    monkeypatch.setattr(pulse.requests, "get", lambda *args, **kwargs: response)
    monkeypatch.setattr(provider, "_register_job", lambda *args: True)
    provider._poll_job("parse-job", context="extract", example_id="doc", control=control)
    assert waits == [2.5] * 5


def test_extract_limit_does_not_change_parse_timeout_policy(tmp_path: Path) -> None:
    from extract_bench.inference.runner import DEFAULT_PER_FILE_TIMEOUT_S

    parse = PipelineSpec(pipeline_name="parse", provider_name="test", product_type=ProductType.PARSE)
    extract = PipelineSpec(pipeline_name="extract", provider_name="test", product_type=ProductType.EXTRACT)
    parse_runner = InferenceRunner(provider=Mock(), pipeline=parse, output_dir=tmp_path / "parse", use_rich=False)
    extract_runner = InferenceRunner(provider=Mock(), pipeline=extract, output_dir=tmp_path / "extract", use_rich=False)
    try:
        assert parse_runner.per_file_timeout == DEFAULT_PER_FILE_TIMEOUT_S
        assert extract_runner.per_file_timeout == EXTRACT_HARD_TIMEOUT_S
        assert extract_runner.per_file_timeout > parse_runner.per_file_timeout
    finally:
        parse_runner.shutdown()
        extract_runner.shutdown()


def test_cancellation_stops_async_vendor_polling_and_releases_client() -> None:
    import asyncio

    from extract_bench.inference.limits import ExecutionBudget

    async def exercise_cancellation() -> None:
        budget = ExecutionBudget()
        started = asyncio.Event()
        released = asyncio.Event()

        async def poll() -> None:
            try:
                started.set()
                await asyncio.Event().wait()
            finally:
                released.set()

        task = asyncio.create_task(budget.run_async(poll()))
        await started.wait()
        budget.cancel()
        with pytest.raises(TimeoutError, match="deadline exceeded"):
            await task
        assert released.is_set()

    asyncio.run(exercise_cancellation())


def test_provider_stages_and_retries_share_remaining_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from extract_bench.inference import limits

    now = 100.0
    monkeypatch.setattr(limits.time, "monotonic", lambda: now)
    pipeline = PipelineSpec(pipeline_name="test", provider_name="test", product_type=ProductType.EXTRACT)
    runner = InferenceRunner(provider=Mock(), pipeline=pipeline, output_dir=tmp_path, use_rich=False)
    request = InferenceRequest(example_id="doc", source_file_path="unused.pdf", product_type=ProductType.EXTRACT)
    try:
        with runner._execution_budget_context(request):
            first = limits.execution_budget()
        now += 17
        with runner._execution_budget_context(request):
            second = limits.execution_budget()
            assert second is first
            assert second.remaining() == runner.per_file_timeout - 17
        runner._signal_cancel_and_cancel_future("doc", Future())
        with pytest.raises(TimeoutError, match="deadline exceeded"):
            second.remaining()
    finally:
        runner.shutdown()


@pytest.mark.parametrize("key", ["timeout", "timeout_s"])
@pytest.mark.parametrize("seconds", [3600, 14400])
def test_pipeline_factory_rejects_provider_budget_that_conflicts_with_runner(key: str, seconds: int) -> None:
    from extract_bench.inference.pipelines.extract import _pipeline_spec

    with pytest.raises(ValueError, match=f"{key} must equal"):
        _pipeline_spec(pipeline_name="test", provider_name="test", config={key: seconds})


@pytest.mark.parametrize("interval", [None, "unused"])
def test_non_polling_parse_ignores_poll_config(tmp_path: Path, interval: str | None) -> None:
    PdfWriter = pytest.importorskip("pypdf", reason="local provider extra required").PdfWriter

    from extract_bench.inference.providers.parse.pypdf import PyPDFProvider

    pdf = tmp_path / "blank.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=100, height=100)
    writer.write(pdf)
    provider = PyPDFProvider("pypdf", {"poll_interval": interval})
    pipeline = PipelineSpec(pipeline_name="pypdf", provider_name="pypdf", product_type=ProductType.PARSE)
    request = InferenceRequest(example_id="blank", source_file_path=str(pdf), product_type=ProductType.PARSE)
    result = provider.run_inference(pipeline, request)
    assert result.raw_output["pages"] == [{"page_index": 0, "text": ""}]


def test_closed_async_loop_does_not_skip_provider_cancellation(tmp_path: Path) -> None:
    import asyncio

    from extract_bench.inference.limits import ExecutionBudget

    provider = Mock()
    pipeline = PipelineSpec(pipeline_name="test", provider_name="test", product_type=ProductType.EXTRACT)
    runner = InferenceRunner(provider=provider, pipeline=pipeline, output_dir=tmp_path, use_rich=False)
    budget = ExecutionBudget()
    loop = asyncio.new_event_loop()

    async def finished() -> None:
        return None

    task = loop.create_task(finished())
    loop.run_until_complete(task)
    loop.close()
    budget._tasks[task] = loop
    runner._execution_budgets["doc"] = budget
    try:
        runner._signal_cancel_and_cancel_future("doc", Future())
        provider.cancel.assert_called_once_with("doc")
        assert budget.cancelled.is_set()
    finally:
        runner.shutdown()


@pytest.mark.parametrize("test_cases", [False, True])
def test_outer_timeout_waits_for_retrieval_after_inference_completes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    test_cases: bool,
) -> None:
    import asyncio
    from typing import Any

    from extract_bench.inference.limits import ExecutionBudget
    from extract_bench.inference.runner import RunSummary
    from extract_bench.test_cases.schema import ExtractTestCase

    provider = Mock()
    pipeline = PipelineSpec(pipeline_name="test", provider_name="test", product_type=ProductType.EXTRACT)
    runner = InferenceRunner(provider=provider, pipeline=pipeline, output_dir=tmp_path, use_rich=False)
    budget = ExecutionBudget()
    budget.complete_inference()
    runner._execution_budgets["doc"] = budget
    future: Future[Any] = Future()
    future.set_running_or_notify_cancel()
    monkeypatch.setattr(runner, "_submit_attempt", lambda *args: future)
    summary = RunSummary()
    wait_for = asyncio.wait_for

    timed_out = False

    async def timeout_at_retrieval(awaitable: Any, timeout: float) -> Any:
        nonlocal timed_out
        if timed_out:
            return await wait_for(awaitable, timeout=timeout)
        timed_out = True
        # The wrapper times out before the provider returns its completed prediction.
        asyncio.get_running_loop().call_soon(future.set_result, (None, None, None))
        return await wait_for(awaitable, timeout=0)

    monkeypatch.setattr(asyncio, "wait_for", timeout_at_retrieval)

    async def run() -> None:
        if test_cases:
            case = ExtractTestCase(
                test_id="doc", group="", file_path=tmp_path / "doc.pdf", schema={}, expected_output={}
            )
            await runner._process_test_case_with_semaphore(asyncio.Semaphore(1), case, ProductType.EXTRACT, summary)
        else:
            await runner._process_with_semaphore(
                asyncio.Semaphore(1),
                tmp_path / "doc.pdf",
                "doc",
                ProductType.EXTRACT,
                summary,
            )

    try:
        asyncio.run(run())
        assert summary.successful == 1
        assert summary.failed == 0
        assert not future.cancelled()
        assert not budget.cancelled.is_set()
        provider.cancel.assert_not_called()
    finally:
        runner.shutdown()


def test_sync_outer_timeout_waits_for_completed_prediction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from extract_bench.inference.limits import ExecutionBudget
    from extract_bench.test_cases.schema import ExtractTestCase

    provider = Mock()
    pipeline = PipelineSpec(pipeline_name="test", provider_name="test", product_type=ProductType.EXTRACT)
    runner = InferenceRunner(provider=provider, pipeline=pipeline, output_dir=tmp_path, use_rich=False)
    budget = ExecutionBudget()
    budget.complete_inference()
    runner._execution_budgets["doc"] = budget
    future = Mock(spec=Future)
    future.result.side_effect = [TimeoutError(), (None, None, None)]
    executor = Mock()
    executor.submit.return_value = future
    monkeypatch.setattr("concurrent.futures.ThreadPoolExecutor", lambda **kwargs: executor)
    case = ExtractTestCase(
        test_id="doc",
        group="",
        file_path=tmp_path / "doc.pdf",
        schema={},
        expected_output={},
    )
    try:
        summary = runner._run_test_cases_sync([case], ProductType.EXTRACT)
        assert summary.successful == 1
        assert summary.failed == 0
        assert not budget.cancelled.is_set()
        provider.cancel.assert_not_called()
        future.cancel.assert_not_called()
    finally:
        runner.shutdown()


def test_completion_winning_the_watchdog_race_does_not_cancel_prediction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from extract_bench.inference.limits import ExecutionBudget

    provider = Mock()
    pipeline = PipelineSpec(pipeline_name="test", provider_name="test", product_type=ProductType.EXTRACT)
    runner = InferenceRunner(provider=provider, pipeline=pipeline, output_dir=tmp_path, use_rich=False)
    budget = ExecutionBudget()
    runner._execution_budgets["doc"] = budget
    cancel = budget.cancel

    def finish_before_cancel() -> bool:
        budget.complete_inference()
        return cancel()

    monkeypatch.setattr(budget, "cancel", finish_before_cancel)
    future: Future = Future()
    try:
        assert runner._signal_cancel_and_cancel_future("doc", future) is False
        assert "doc" not in runner._cancelled_examples
        assert not budget.cancelled.is_set()
        assert not future.cancelled()
        provider.cancel.assert_not_called()
    finally:
        runner.shutdown()


@pytest.mark.parametrize("endpoint", ["finished", "cancelled", "expired"])
def test_failed_request_records_latency_including_retries_and_cancellation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    endpoint: str,
) -> None:
    from extract_bench.inference.limits import ExecutionBudget
    from extract_bench.inference.runner import RunSummary

    clock = [1000.0]
    monkeypatch.setattr("time.monotonic", lambda: clock[0])
    pipeline = PipelineSpec(pipeline_name="test", provider_name="test", product_type=ProductType.EXTRACT)
    provider = Mock()
    request = InferenceRequest(example_id="doc", source_file_path="unused.pdf", product_type=ProductType.EXTRACT)
    runner = InferenceRunner(provider=provider, pipeline=pipeline, output_dir=tmp_path, use_rich=False)

    def fail(*args: object) -> None:
        clock[0] += 2.5
        raise ProviderPermanentError("vendor failure")

    provider.run_inference.side_effect = fail
    try:
        for _ in range(2):
            with pytest.raises(ProviderPermanentError, match="vendor failure"):
                runner._run_provider_inference(request)
            clock[0] += 1
        expected_ms = 6000.0
        budget = runner._execution_budgets["doc"]
        if endpoint == "cancelled":
            expected_ms = 7000.0
            with budget.activate():
                budget.cancel()
                clock[0] += 10
        elif endpoint == "expired":
            clock[0] = budget.deadline + 1
            expected_ms = (clock[0] - 1000) * 1000
            with pytest.raises(TimeoutError, match="deadline exceeded"):
                runner._run_provider_inference(request)
        summary = RunSummary()
        summary.errors.append({"example_id": "doc", "error": "vendor failure"})
        runner._attach_error_costs(summary)
        assert summary.errors[0]["latency_ms"] == pytest.approx(expected_ms)
        assert summary.errors[0]["execution_timeout_s"] == runner.per_file_timeout
        assert summary.errors[0]["_attempt_accounting"]["cost_complete"] is False
        assert ExecutionBudget().failure_metadata().get("latency_ms") is None
    finally:
        runner.shutdown()
