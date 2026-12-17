"""Paid attempts remain visible even when extraction or a later retry fails."""

import asyncio
import concurrent.futures
import json
import threading
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from extract_bench.evaluation.runner import EvaluationRunner
from extract_bench.evaluation.stats import build_cost_stats, build_failure_stats, build_operational_stats
from extract_bench.inference import runner as runner_module
from extract_bench.inference.agents import runtime
from extract_bench.inference.agents.ledger import AttemptLedger
from extract_bench.inference.cost_contract import (
    ATTEMPT_ACCOUNTING,
    ATTEMPTS,
    COMPLETE,
    COMPONENT_ID,
    COMPONENTS,
    COST_ACCOUNTING,
    COST_ATTEMPT_EVENT,
    COST_COMPLETE,
    COST_COMPONENT_EVENT,
    COST_PER_PAGE_USD,
    COST_USD,
    KNOWN_COST_USD,
    MODEL,
    OUTCOME,
    PROVIDER,
    RAW_COST_COMPLETE,
    SUCCESSFUL_ATTEMPT_COST_USD,
    TOTAL_COST_USD,
    UNREPORTED_CALLS,
    USAGE,
    VENDOR_USAGE_EVENT,
)
from extract_bench.inference.events import emit_provider_event
from extract_bench.inference.providers.base import Provider, ProviderPermanentError, ProviderTransientError
from extract_bench.inference.runner import InferenceRunner, RunSummary
from extract_bench.schemas.evaluation import RunStat
from extract_bench.schemas.extract_output import ExtractOutput
from extract_bench.schemas.pipeline import PipelineSpec
from extract_bench.schemas.pipeline_io import EXECUTION_TIMEOUT_S, InferenceRequest, InferenceResult, RawInferenceResult
from extract_bench.schemas.product import ProductType
from extract_bench.test_cases.schema import ExtractTestCase


class _Provider(Provider):
    provider_name = "cost_test"

    def __init__(self, responses: list[Callable[[], dict[str, Any]]]) -> None:
        self.responses = iter(responses)

    def run_inference(self, pipeline: PipelineSpec, request: InferenceRequest) -> RawInferenceResult:
        raw = next(self.responses)()
        now = datetime.now(UTC)
        return RawInferenceResult(
            request=request,
            pipeline=pipeline,
            pipeline_name=pipeline.pipeline_name,
            product_type=pipeline.product_type,
            raw_output=raw,
            started_at=now,
            completed_at=now,
            latency_in_ms=1,
        )

    def normalize(self, raw_result: RawInferenceResult) -> InferenceResult:
        return InferenceResult.model_validate(
            {
                **raw_result.model_dump(),
                "output": ExtractOutput(
                    example_id=raw_result.request.example_id,
                    pipeline_name=raw_result.pipeline_name,
                    extracted_data=raw_result.raw_output.get("data", {}),
                ),
            }
        )


def _runner(tmp_path: Path, responses: list[Callable[[], dict[str, Any]]]) -> InferenceRunner:
    return InferenceRunner(
        provider=_Provider(responses),
        pipeline=PipelineSpec(pipeline_name="cost_test", provider_name="cost_test", product_type=ProductType.EXTRACT),
        output_dir=tmp_path / "cost_test",
        use_rich=False,
    )


@pytest.mark.parametrize("failed_bill,complete", [(2.0, True), (2.0, False), (None, False)])
def test_retry_cost_includes_failed_attempt_without_assuming_unknown_bill_is_zero(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failed_bill: float | None,
    complete: bool,
) -> None:
    monkeypatch.setattr(runner_module, "INITIAL_BACKOFF_S", 0)

    def fail() -> dict[str, Any]:
        if failed_bill is not None:
            emit_provider_event(COST_COMPONENT_EVENT, **{COMPONENT_ID: "first", COST_USD: failed_bill})
        raise ProviderTransientError(
            "retry", debug_payload={COST_ACCOUNTING: {KNOWN_COST_USD: failed_bill, COMPLETE: complete}}
        )

    runner = _runner(tmp_path, [fail, lambda: {COST_USD: 3.0}])
    source = tmp_path / "doc.pdf"
    source.write_bytes(b"pdf")
    try:
        raw, normalized, error = runner._process_document(source, "doc", ProductType.EXTRACT)
        assert error is None
        assert raw is not None and normalized is not None
        known = 3.0 + (failed_bill or 0)
        stats = {stat.name: stat.value for stat in build_cost_stats(normalized.raw_output)}
        assert stats[KNOWN_COST_USD] == known
        assert stats.get(COST_USD) == (known if complete else None)
        accounting = raw.raw_output[ATTEMPT_ACCOUNTING]
        assert len(accounting[ATTEMPTS]) == 2
        assert accounting[SUCCESSFUL_ATTEMPT_COST_USD] == 3
        assert json.loads((runner.output_dir / "doc.cost.json").read_text(encoding="utf-8")) == accounting
    finally:
        runner.shutdown()


@pytest.mark.parametrize("failure", ["output", "listener", "truncated", "nonzero", "preempted"])
def test_proxy_spend_survives_failed_collection_and_retry(tmp_path: Path, failure: str) -> None:
    def paid(amount: float, fail: bool) -> dict[str, Any]:
        with (
            patch.object(runtime, "resolve_image", return_value="image"),
            patch.object(runtime, "_docker"),
            patch.object(runtime, "_docker_resources"),
            patch.object(runtime.ProxyHost, "listen") as listen,
            patch.object(runtime.subprocess, "Popen") as start,
            patch.object(runtime, "_output") as collect,
        ):
            agent = runtime.IsolatedAgent("image", runner.output_dir / "traces")
            proc = start.return_value.__enter__.return_value
            proc.communicate.return_value = ("", "")
            proc.returncode = int(fail and failure == "nonzero")
            rows = [
                {"request_id": "a", "phase": "start"},
                {"request_id": "a", "phase": "usage", "cost_usd": amount},
                {"request_id": "a", "phase": "end", "reason": None},
            ]
            journal = "".join(json.dumps(row) + "\n" for row in rows)
            if fail and failure == "truncated":
                journal += '{"request_id":'
            agent.journal.write_text(journal, encoding="utf-8")
            if fail and failure == "preempted":

                def checkpoint() -> None:
                    # Replay the exact checkpoint available before listener shutdown.
                    (tmp_path / "checkpoint").write_bytes((runner.output_dir / "doc.cost.json").read_bytes())
                    raise ProviderPermanentError("worker stopped")

                listen.return_value.__exit__.side_effect = lambda *_: checkpoint()
            elif fail and failure == "listener":
                listen.return_value.__exit__.side_effect = ProviderPermanentError("proxy exited")
            elif fail and failure != "nonzero":
                collect.side_effect = ProviderPermanentError("invalid output")
            code, _ = agent.run(
                proxy=runtime.Proxy({}),
                cmd=["agent"],
                env={},
                prompt="",
                workdir=tmp_path,
                inputs=[],
                home_files={},
                outputs=["output.json"],
                lines=[],
            )
            bill = agent.ledger.report(99.0, {}, complete=code == 0)
            if code != 0:
                raise ProviderPermanentError("nonzero exit")
            return bill

    runner = _runner(tmp_path, [lambda: paid(1.25, True), lambda: paid(0.75, False)])
    request = InferenceRequest(
        example_id="doc", source_file_path=str(tmp_path / "doc.pdf"), product_type=ProductType.EXTRACT
    )
    try:
        with pytest.raises(ProviderPermanentError, match="invalid output|proxy exited|nonzero exit|worker stopped"):
            runner._run_provider_inference(request)
        first = json.loads((runner.output_dir / "doc.cost.json").read_text(encoding="utf-8"))
        assert first[KNOWN_COST_USD] == 1.25
        assert first[COST_COMPLETE] is (failure != "truncated")
        if failure == "preempted":
            runner.shutdown()
            (runner.output_dir / "doc.cost.json").write_bytes((tmp_path / "checkpoint").read_bytes())
            runner = _runner(tmp_path, [lambda: paid(0.75, False)])
        raw = runner._run_provider_inference(request)
        bill = raw.raw_output[ATTEMPT_ACCOUNTING]
        assert bill[KNOWN_COST_USD] == 2.0
        assert bill[TOTAL_COST_USD] == (None if failure in {"truncated", "preempted"} else 2.0)
        assert bill[SUCCESSFUL_ATTEMPT_COST_USD] == 0.75
    finally:
        runner.shutdown()


@pytest.mark.parametrize("parse,extraction,snapshot", [(2.0, 3.0, 5.0), (0.1, 0.2, 0.3)])
def test_component_snapshots_and_final_bill_are_not_added_twice(
    tmp_path: Path,
    parse: float,
    extraction: float,
    snapshot: float,
) -> None:
    def paid() -> dict[str, Any]:
        emit_provider_event(COST_COMPONENT_EVENT, **{COMPONENT_ID: "parse", COST_USD: parse / 2})
        emit_provider_event(COST_COMPONENT_EVENT, **{COMPONENT_ID: "parse", COST_USD: parse, USAGE: {"pages": 4}})
        emit_provider_event(
            COST_COMPONENT_EVENT, **{COMPONENT_ID: "extract", COST_USD: extraction, USAGE: {"tokens": 500}}
        )
        emit_provider_event(COST_ATTEMPT_EVENT, **{KNOWN_COST_USD: snapshot, COMPLETE: True})
        return {COST_USD: snapshot}

    runner = _runner(tmp_path, [paid])
    request = InferenceRequest(
        example_id="doc", source_file_path=str(tmp_path / "doc.pdf"), product_type=ProductType.EXTRACT
    )
    Path(request.source_file_path).write_bytes(b"pdf")
    try:
        raw = runner._run_provider_inference(request)
        stats = {stat.name: stat.value for stat in build_cost_stats(raw.raw_output)}
        assert stats[KNOWN_COST_USD] == pytest.approx(parse + extraction)
        assert stats[COST_USD] == pytest.approx(snapshot)
        persisted = json.loads((runner.output_dir / "doc.cost.json").read_text(encoding="utf-8"))
        assert persisted[ATTEMPTS][0][COMPONENTS] == {
            "parse": {COST_USD: parse, COMPLETE: True, USAGE: {"pages": 4}},
            "extract": {COST_USD: extraction, COMPLETE: True, USAGE: {"tokens": 500}},
        }
    finally:
        runner.shutdown()


@pytest.mark.parametrize("bill", [None, 0.0, 2.0])
def test_failure_report_retains_known_cost_and_distinguishes_unbilled_from_free(
    tmp_path: Path, bill: float | None
) -> None:
    def fail() -> dict[str, Any]:
        raise ProviderPermanentError(
            "failed", debug_payload={COST_ACCOUNTING: {KNOWN_COST_USD: bill, COMPLETE: bill is not None}}
        )

    runner = _runner(tmp_path, [fail])
    source = tmp_path / "doc.pdf"
    source.write_bytes(b"pdf")
    try:
        runner._process_document(source, "doc", ProductType.EXTRACT)
        summary = RunSummary(errors=[{"example_id": "doc", "error": "failed"}])
        runner._attach_error_costs(summary)
        (runner.output_dir / "_errors.json").write_text(json.dumps(summary.errors), encoding="utf-8")
        evaluator = EvaluationRunner(output_dir=runner.output_dir)
        entries = evaluator._load_inference_errors(runner.output_dir, pipeline_name=None)
        case = ExtractTestCase(
            test_id="doc", group="g", file_path=source, schema={"type": "object"}, expected_output={}
        )
        results = evaluator._synthesize_failure_results(
            failure_entries=entries,
            evaluated_result_keys=set(),
            test_cases_dict={"doc": case},
            successful_results=[],
            pipeline_name="cost_test",
            product_type="extract",
        )
        stats = {stat.name: stat.value for stat in results[0].stats}
        assert stats.get(KNOWN_COST_USD) == bill
        assert stats.get(COST_USD) == bill
        assert stats[COST_COMPLETE] == float(bill is not None)
    finally:
        runner.shutdown()


@pytest.mark.parametrize("bill_source", ["result", "error", "event"])
def test_contradictory_final_bill_preserves_charges_without_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bill_source: str
) -> None:
    monkeypatch.setattr(runner_module, "INITIAL_BACKOFF_S", 0)
    calls = 0

    def contradictory_bill() -> dict[str, Any]:
        nonlocal calls
        calls += 1
        emit_provider_event(COST_COMPONENT_EVENT, **{COMPONENT_ID: "extract", COST_USD: 2})
        final = {KNOWN_COST_USD: 1, COMPLETE: True}
        if bill_source == "error":
            raise ProviderTransientError("provider failed", debug_payload={COST_ACCOUNTING: final})
        if bill_source == "event":
            emit_provider_event(COST_ATTEMPT_EVENT, **final)
        return {COST_USD: 1}

    runner = _runner(tmp_path, [contradictory_bill, contradictory_bill])
    source = tmp_path / "doc.pdf"
    source.write_bytes(b"pdf")
    try:
        raw, normalized, error = runner._process_document(source, "doc", ProductType.EXTRACT)
        assert raw is None and normalized is None
        assert error is not None and "below recorded component charges" in error[0]
        assert calls == 1
        saved = json.loads((runner.output_dir / "doc.cost.json").read_text(encoding="utf-8"))
        assert saved[ATTEMPTS][0][OUTCOME] == "error"
        assert saved[KNOWN_COST_USD] == 2
        assert saved[TOTAL_COST_USD] is None
    finally:
        runner.shutdown()


def test_cancelled_worker_preserves_stage_charge_before_it_returns(tmp_path: Path) -> None:
    runner = _runner(tmp_path, [])

    def cancel_during_call() -> dict[str, Any]:
        emit_provider_event(COST_COMPONENT_EVENT, **{COMPONENT_ID: "parse", COST_USD: 2})
        runner._signal_cancel_and_cancel_future("doc", concurrent.futures.Future())
        saved = json.loads((runner.output_dir / "doc.cost.json").read_text(encoding="utf-8"))
        assert saved[KNOWN_COST_USD] == 2
        assert saved[TOTAL_COST_USD] is None
        raise ProviderPermanentError("cancelled")

    runner.provider.responses = iter([cancel_during_call])
    source = tmp_path / "doc.pdf"
    source.write_bytes(b"pdf")
    try:
        _, _, error = runner._process_document(source, "doc", ProductType.EXTRACT)
        assert error is not None
        assert runner._cost_snapshot("doc")[ATTEMPTS][0][OUTCOME] == "cancelled"
    finally:
        runner.shutdown()


def test_report_does_not_publish_billed_subset_as_complete_run_cost(tmp_path: Path) -> None:
    from extract_bench.schemas.evaluation import EvaluationResult

    evaluator = EvaluationRunner(output_dir=tmp_path)
    results = [
        EvaluationResult(
            test_id=str(index),
            example_id=str(index),
            pipeline_name="cost_test",
            product_type="extract",
            success=True,
            stats=build_cost_stats(raw),
        )
        for index, raw in enumerate([{COST_USD: 3}, {COST_USD: 2, RAW_COST_COMPLETE: False}])
    ]
    stats = evaluator._aggregate_stats(results)
    assert COST_USD not in stats
    assert stats[KNOWN_COST_USD]["total"] == 5
    assert stats[COST_COMPLETE]["avg"] == 0.5


@pytest.mark.parametrize("crashed", [False, True])
def test_restarted_runner_keeps_paid_attempts_and_does_not_complete_interrupted_work(
    tmp_path: Path,
    crashed: bool,
) -> None:
    source = tmp_path / "doc.pdf"
    source.write_bytes(b"pdf")
    checkpoint: str | None = None
    cost_path = tmp_path / "cost_test/doc.cost.json"

    def first_attempt() -> dict[str, Any]:
        nonlocal checkpoint
        emit_provider_event(COST_COMPONENT_EVENT, **{COMPONENT_ID: "extract", COST_USD: 2, USAGE: {"tokens": 20}})
        emit_provider_event(COST_ATTEMPT_EVENT, **{KNOWN_COST_USD: 2, COMPLETE: True})
        checkpoint = cost_path.read_text(encoding="utf-8")
        saved = json.loads(checkpoint)
        assert saved[COST_COMPLETE] is False
        assert saved[ATTEMPTS][0][COST_COMPLETE] is False
        raise ProviderPermanentError("failed")

    runner = _runner(tmp_path, [first_attempt])
    try:
        runner._process_document(source, "doc", ProductType.EXTRACT)
    finally:
        runner.shutdown()
    if crashed:
        assert checkpoint is not None
        # Replay the last artifact available when a process dies before returning.
        cost_path.write_text(checkpoint, encoding="utf-8")
    restarted = _runner(tmp_path, [lambda: {COST_USD: 3}])
    try:
        raw, _, error = restarted._process_document(source, "doc", ProductType.EXTRACT)
        assert error is None and raw is not None
        assert raw.raw_output[COST_USD] == 5
        assert raw.raw_output[RAW_COST_COMPLETE] is (not crashed)
        previous = raw.raw_output[ATTEMPT_ACCOUNTING][ATTEMPTS][0]
        assert previous[COMPONENTS]["extract"][USAGE] == {"tokens": 20}
        assert previous[OUTCOME] == ("interrupted" if crashed else "error")
        assert json.loads(cost_path.read_text(encoding="utf-8"))[KNOWN_COST_USD] == 5
    finally:
        restarted.shutdown()


@pytest.mark.parametrize("contradictory,late_success", [(False, False), (True, False), (False, True)])
def test_cancellation_hook_costs_are_captured_from_controller_thread(
    tmp_path: Path, contradictory: bool, late_success: bool
) -> None:
    started = threading.Event()
    release = threading.Event()

    def wait_for_cancel() -> dict[str, Any]:
        started.set()
        assert release.wait(timeout=10)
        if late_success:
            return {COST_USD: 8}
        raise ProviderPermanentError("cancelled", debug_payload={COST_ACCOUNTING: {KNOWN_COST_USD: 7, COMPLETE: True}})

    runner = _runner(tmp_path, [wait_for_cancel])

    def cancel(example_id: str) -> None:
        emit_provider_event(COST_COMPONENT_EVENT, **{COMPONENT_ID: "cancelled_job", COST_USD: 7})
        emit_provider_event(COST_ATTEMPT_EVENT, **{KNOWN_COST_USD: 6 if contradictory else 7, COMPLETE: True})

    runner.provider.cancel = cancel
    source = tmp_path / "doc.pdf"
    source.write_bytes(b"pdf")
    try:
        future = runner._submit_attempt(runner._process_document, source, "doc", ProductType.EXTRACT)
        assert started.wait(timeout=10)
        runner._signal_cancel_and_cancel_future("doc", future)
        saved = json.loads((runner.output_dir / "doc.cost.json").read_text(encoding="utf-8"))
        assert saved[KNOWN_COST_USD] == 7
        assert saved[COST_COMPLETE] is False
        release.set()
        raw, normalized, error = future.result(timeout=10)
        assert error is not None
        if late_success:
            assert raw is not None and normalized is not None
        else:
            assert raw is None and normalized is None
            assert not any(path.exists() for path in runner._get_result_paths("doc"))
        if contradictory:
            assert "below recorded component charges" in error[0]
        settled = runner._cost_snapshot("doc")
        expected_bill = 8 if late_success else 7
        assert settled[KNOWN_COST_USD] == expected_bill
        assert settled[TOTAL_COST_USD] == (None if contradictory else expected_bill)
        assert settled[ATTEMPTS][0][OUTCOME] == "cancelled"
    finally:
        release.set()
        runner.shutdown()


@pytest.mark.parametrize("timing", ["on_time", "provider", "normalization"])
def test_retained_prediction_and_bill_survive_execution_cancellation_and_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, timing: str
) -> None:
    expected = {"answer": 42}
    data = tmp_path / "dataset"
    source = data / "g" / "doc.pdf"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"pdf")
    source.with_suffix(".test.json").write_text(
        json.dumps({"data_schema": {"type": "object"}, "expected_output": expected}), encoding="utf-8"
    )
    case = ExtractTestCase(
        test_id="g/doc", group="g", file_path=source, schema={"type": "object"}, expected_output=expected
    )

    def complete() -> dict[str, Any]:
        if timing == "provider":
            runner._execution_budgets[case.test_id].deadline = 0
        return {COST_USD: 8, "data": expected}

    runner = _runner(tmp_path, [complete])
    runner.max_concurrent = 1
    normalize = runner.provider.normalize

    def normalize_response(raw: RawInferenceResult) -> InferenceResult:
        if timing == "normalization":
            runner._execution_budgets[case.test_id].deadline = 0
        if timing == "provider":
            assert runner._get_result_paths(case.test_id)[0].is_file()
        return normalize(raw)

    monkeypatch.setattr(runner.provider, "normalize", normalize_response)
    try:
        live = asyncio.run(runner.run_test_cases([case], ProductType.EXTRACT, data))
    finally:
        runner.shutdown()

    late = timing != "on_time"
    assert (live.successful, live.failed) == ((0, 1) if late else (1, 0))
    raw_path, result_path = runner._get_result_paths(case.test_id)
    raw = json.loads(raw_path.read_text(encoding="utf-8"))
    result = json.loads(result_path.read_text(encoding="utf-8"))
    assert raw["raw_output"]["data"] == result["output"]["extracted_data"] == expected
    for payload in (raw, result):
        assert payload["latency_in_ms"] == 1
        assert payload["raw_output"].get(EXECUTION_TIMEOUT_S) == (runner.per_file_timeout if late else None)
        accounting = payload["raw_output"][ATTEMPT_ACCOUNTING]
        assert accounting[TOTAL_COST_USD] == 8
        assert accounting[ATTEMPTS][0][OUTCOME] == ("cancelled" if late else "success")

    evaluator = EvaluationRunner(runner.output_dir, data)
    report = evaluator.run_evaluation(product_type="extract", max_workers=1)
    assert (report.successful, report.failed) == (1, 0)
    (runner.output_dir / "_errors.json").unlink(missing_ok=True)
    (runner.output_dir / f"{case.test_id}.cost.json").unlink()
    replay = evaluator.run_evaluation(product_type="extract", max_workers=1)
    (row,) = replay.per_example_results
    metrics = {metric.metric_name: metric.value for metric in row.metrics}
    assert metrics["extract_unified_value_f1"] == metrics["extract_unified_value_f1@30m"] == 1.0
    assert metrics["extract_unified_value_f1@3h"] == 1.0
    assert replay.aggregate_metrics == report.aggregate_metrics
    stats = {stat.name: stat.value for stat in row.stats}
    assert stats[COST_USD] == 8
    assert stats["latency_ms"] == 1
    assert row.error is None

    def unexpected_retry() -> dict[str, Any]:
        pytest.fail("resume called the provider for a saved attempt")

    resumed_runner = _runner(tmp_path, [unexpected_retry])
    try:
        resumed = asyncio.run(resumed_runner.run_test_cases([case], ProductType.EXTRACT, data))
        assert resumed.skipped == 1
        assert json.loads(result_path.read_text(encoding="utf-8")) == result
    finally:
        resumed_runner.shutdown()


@pytest.mark.parametrize("content", ["{", "{}", '{"known_cost_usd": 2, "cost_complete": "yes"}'])
def test_malformed_cost_sidecar_preserves_prediction_and_failure_rows(tmp_path: Path, content: str) -> None:
    runner = _runner(tmp_path, [lambda: {COST_USD: 2}])
    source = tmp_path / "doc.pdf"
    source.write_bytes(b"pdf")
    try:
        runner._process_document(source, "doc", ProductType.EXTRACT)
        (runner.output_dir / "doc.cost.json").write_text(content, encoding="utf-8")
        evaluator = EvaluationRunner(output_dir=runner.output_dir)
        with pytest.warns(UserWarning, match="Unable to read cost accounting"):
            result = evaluator._load_inference_result(runner.output_dir / "doc.result.json")
        assert result is not None
        stats = {stat.name: stat.value for stat in build_operational_stats(result)}
        assert stats[KNOWN_COST_USD] == 2
        assert COST_USD not in stats
        (runner.output_dir / "_errors.json").write_text('[{"example_id": "doc", "error": "failed"}]', encoding="utf-8")
        with pytest.warns(UserWarning, match="Unable to read cost accounting"):
            errors = evaluator._load_inference_errors(runner.output_dir, pipeline_name=None)
        assert errors[0]["error"] == "failed"
    finally:
        runner.shutdown()


def test_parse_provider_keeps_existing_raw_costs_and_does_not_create_extract_accounting(tmp_path: Path) -> None:
    from extract_bench.schemas.parse_output import ParseOutput

    runner = _runner(tmp_path, [lambda: {COST_USD: 2, COST_PER_PAGE_USD: 0.1}])
    runner.pipeline = runner.pipeline.model_copy(update={"product_type": ProductType.PARSE})
    source = tmp_path / "doc.pdf"
    source.write_bytes(b"pdf")
    try:
        raw = runner._run_provider_inference(
            InferenceRequest(example_id="doc", source_file_path=str(source), product_type=ProductType.PARSE)
        )
        assert raw.raw_output == {COST_USD: 2, COST_PER_PAGE_USD: 0.1}
        result = InferenceResult.model_validate(
            {
                **raw.model_dump(),
                "output": ParseOutput(example_id="doc", pipeline_name="cost_test", markdown="", pages=[]),
            }
        )
        stats = {stat.name: stat.value for stat in build_operational_stats(result)}
        assert stats == {"latency_ms": 1, COST_USD: 2, COST_PER_PAGE_USD: 0.1}
        assert not (runner.output_dir / "doc.cost.json").exists()
    finally:
        runner.shutdown()


def test_revised_component_bill_replaces_estimate_without_poisoning_completeness(tmp_path: Path) -> None:
    def revised_bill() -> dict[str, Any]:
        emit_provider_event(COST_COMPONENT_EVENT, **{COMPONENT_ID: "extract", COST_USD: 2})
        emit_provider_event(COST_ATTEMPT_EVENT, **{KNOWN_COST_USD: 2, COMPLETE: True})
        emit_provider_event(COST_COMPONENT_EVENT, **{COMPONENT_ID: "extract", COST_USD: 1})
        emit_provider_event(COST_ATTEMPT_EVENT, **{KNOWN_COST_USD: 1, COMPLETE: True})
        return {COST_USD: 1}

    runner = _runner(tmp_path, [revised_bill])
    source = tmp_path / "doc.pdf"
    source.write_bytes(b"pdf")
    try:
        raw, _, error = runner._process_document(source, "doc", ProductType.EXTRACT)
        assert error is None and raw is not None
        assert raw.raw_output[COST_USD] == 1
        assert raw.raw_output[RAW_COST_COMPLETE] is True
        assert runner._cost_snapshot("doc")[TOTAL_COST_USD] == 1
    finally:
        runner.shutdown()


@pytest.mark.parametrize("event", [COST_COMPONENT_EVENT, VENDOR_USAGE_EVENT])
def test_unpriced_usage_survives_later_failure_without_inventing_a_zero_bill(tmp_path: Path, event: str) -> None:
    def failed() -> dict[str, Any]:
        for tokens in (10, 15):
            emit_provider_event(
                event,
                **{
                    COMPONENT_ID: "codegen",
                    PROVIDER: "test_vendor",
                    MODEL: "unpriced",
                    COST_USD: None,
                    USAGE: {"input_tokens": tokens},
                },
            )
        raise ProviderPermanentError("later API call failed")

    runner = _runner(tmp_path, [failed])
    source = tmp_path / "doc.pdf"
    source.write_bytes(b"pdf")
    try:
        runner._process_document(source, "doc", ProductType.EXTRACT)
        accounting = json.loads((runner.output_dir / "doc.cost.json").read_text(encoding="utf-8"))
        component = accounting[ATTEMPTS][0][COMPONENTS]["codegen"]
        assert component == {
            PROVIDER: "test_vendor",
            MODEL: "unpriced",
            COST_USD: None,
            COMPLETE: False,
            USAGE: {"input_tokens": 15},
        }
        assert accounting[KNOWN_COST_USD] is None
        assert accounting[TOTAL_COST_USD] is None
        assert accounting[COST_COMPLETE] is False
    finally:
        runner.shutdown()


@pytest.mark.parametrize("usage_first", [False, True])
@pytest.mark.parametrize("resolved_bill", [False, True])
def test_partial_component_coverage_survives_usage_order_and_terminal_failure(
    tmp_path: Path,
    usage_first: bool,
    resolved_bill: bool,
) -> None:
    def failed() -> dict[str, Any]:
        events = [
            (VENDOR_USAGE_EVENT, {COMPONENT_ID: "codegen", USAGE: {UNREPORTED_CALLS: 1}}),
            (COST_COMPONENT_EVENT, {COMPONENT_ID: "codegen", COST_USD: 2, COMPLETE: False}),
        ]
        for event, payload in events if usage_first else reversed(events):
            emit_provider_event(event, **payload)
        if resolved_bill:
            # A subsequent full bill resolves unknown pricing; the omitted flag defaults to complete.
            emit_provider_event(COST_COMPONENT_EVENT, **{COMPONENT_ID: "codegen", COST_USD: 3})
        raise ProviderPermanentError(
            "later API failure",
            debug_payload={COST_ACCOUNTING: {KNOWN_COST_USD: 3 if resolved_bill else 2, COMPLETE: True}},
        )

    runner = _runner(tmp_path, [failed])
    source = tmp_path / "doc.pdf"
    source.write_bytes(b"pdf")
    try:
        runner._process_document(source, "doc", ProductType.EXTRACT)
        accounting = runner._cost_snapshot("doc")
        assert accounting[KNOWN_COST_USD] == (3 if resolved_bill else 2)
        assert accounting[COST_COMPLETE] is resolved_bill
        assert accounting[TOTAL_COST_USD] == (3 if resolved_bill else None)
        assert accounting[ATTEMPTS][0][COMPONENTS]["codegen"][USAGE][UNREPORTED_CALLS] == 1
    finally:
        runner.shutdown()


def test_saved_latency_without_a_bill_marks_failure_cost_incomplete() -> None:
    timing = RunStat(name="latency_ms", value=2500, unit="ms")
    stats = build_failure_stats({}, stats=[timing])
    assert {stat.name: stat.value for stat in stats} == {"latency_ms": 2500, COST_COMPLETE: 0}


@pytest.mark.parametrize("latency", [True, -1, float("nan")])
def test_failure_stats_reject_invalid_measured_latency(latency: object) -> None:
    with pytest.raises(ValueError, match="latency_ms"):
        build_failure_stats({"latency_ms": latency})


def test_output_error_keeps_the_independent_bill_in_the_attempt_audit(tmp_path: Path) -> None:
    from extract_bench.inference.cost_accounting import preserve_cost_on_error

    def fail() -> dict[str, Any]:
        journal = tmp_path / "attempt.requests.jsonl"
        journal.write_text(
            '{"phase":"start","request_id":"a"}\n'
            '{"phase":"usage","request_id":"a","cost_usd":1.25}\n'
            '{"phase":"end","request_id":"a","reason":null}\n',
            encoding="utf-8",
        )
        usage = {"input_tokens": 3}
        ledger = AttemptLedger(journal)
        with ledger.measure():
            pass
        accounting = ledger.report(99, usage, complete=True)
        with preserve_cost_on_error({**accounting, USAGE: usage}):
            raise ProviderPermanentError("invalid output")

    runner = _runner(tmp_path, [fail])
    request = InferenceRequest(
        example_id="doc", source_file_path=str(tmp_path / "doc.pdf"), product_type=ProductType.EXTRACT
    )
    try:
        with pytest.raises(ProviderPermanentError, match="invalid output"):
            runner._run_provider_inference(request)
        attempt = json.loads((runner.output_dir / "doc.cost.json").read_text(encoding="utf-8"))[ATTEMPTS][0]
        audit = attempt[USAGE]["proxy"]
        assert audit["observed_usd"] == 1.25 and audit["cli_usd"] == 99 and not audit["agreement"]
    finally:
        runner.shutdown()
