"""Offline tests for synchronous InferenceRunner progress reporting (Rich TTY and plain fallback)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest
from rich.console import Console
from rich.progress import Progress

from extract_bench.inference import renormalize
from extract_bench.inference.providers.base import Provider, ProviderPermanentError
from extract_bench.inference.runner import InferenceRunner
from extract_bench.schemas.pipeline import PipelineSpec
from extract_bench.schemas.pipeline_io import ExtractOutput, InferenceRequest, InferenceResult, RawInferenceResult
from extract_bench.schemas.product import ProductType
from extract_bench.test_cases.schema import ExtractTestCase


class _FakeProvider(Provider):
    """Minimal offline provider for testing sync runner progress output."""

    def __init__(self, fail_ids: set[str] | None = None, interrupt_ids: set[str] | None = None) -> None:
        super().__init__("fake_provider", {})
        self._fail_ids = fail_ids or set()
        self._interrupt_ids = interrupt_ids or set()

    def run_inference(self, pipeline: PipelineSpec, request: InferenceRequest) -> RawInferenceResult:
        if request.example_id in self._interrupt_ids:
            raise KeyboardInterrupt()
        if request.example_id in self._fail_ids:
            raise ProviderPermanentError(f"boom on {request.example_id}")
        now = datetime.now(UTC)
        return RawInferenceResult(
            request=request,
            pipeline=pipeline,
            pipeline_name=pipeline.pipeline_name,
            product_type=pipeline.product_type,
            raw_output={"ok": True},
            started_at=now,
            completed_at=now,
            latency_in_ms=120,
        )

    def normalize(self, raw_result: RawInferenceResult) -> InferenceResult:
        return InferenceResult.model_validate(
            {
                **raw_result.model_dump(),
                "output": ExtractOutput(
                    example_id=raw_result.request.example_id,
                    pipeline_name=raw_result.pipeline_name,
                    extracted_data={"field": "value"},
                ),
            }
        )


def _pipeline() -> PipelineSpec:
    return PipelineSpec(
        pipeline_name="fake_extract_pipeline",
        provider_name="fake_provider",
        product_type=ProductType.EXTRACT,
        config={},
    )


def _make_cases(tmp_path: Path, test_ids: list[str]) -> list[ExtractTestCase]:
    cases: list[ExtractTestCase] = []
    for tid in test_ids:
        pdf = tmp_path / f"{tid.replace('/', '_')}.pdf"
        pdf.write_bytes(b"%PDF-1.4\n")
        cases.append(
            ExtractTestCase(
                test_id=tid,
                group=tid.split("/", 1)[0],
                file_path=pdf,
                schema={"type": "object", "properties": {"field": {"type": "string"}}},
            )
        )
    return cases


def test_sync_test_cases_starts_and_closes_rich_progress_in_tty(tmp_path: Path) -> None:
    cases = _make_cases(tmp_path, ["short/doc1", "short/doc2"])
    runner = InferenceRunner(
        provider=_FakeProvider(),
        pipeline=_pipeline(),
        output_dir=tmp_path / "out",
        max_concurrent=1,
        use_rich=True,
    )
    console = Console(force_terminal=True, record=True, width=120)
    runner.console = console
    try:
        summary = runner._run_test_cases_sync(cases, ProductType.EXTRACT, tmp_path)
        assert summary.successful == 2
        assert summary.failed == 0
        rendered = console.export_text()
        assert "100%" in rendered
        assert "2/2" in rendered
        assert "Processed fake_extract_pipeline" in rendered
    finally:
        runner.shutdown()


def test_sync_test_cases_prints_plain_lines_when_not_tty(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cases = _make_cases(tmp_path, ["short/ok_doc", "short/bad_doc"])
    runner = InferenceRunner(
        provider=_FakeProvider(fail_ids={"short/bad_doc"}),
        pipeline=_pipeline(),
        output_dir=tmp_path / "out_nontty",
        max_concurrent=1,
        use_rich=True,
    )
    runner.console = Console(force_terminal=False, width=120)
    try:
        summary = runner._run_test_cases_sync(cases, ProductType.EXTRACT, tmp_path)
        assert summary.successful == 1
        assert summary.failed == 1
        out = capsys.readouterr().out
        assert "[1/2] ok short/ok_doc" in out
        assert "[2/2] fail short/bad_doc" in out
        assert "\x1b[" not in out
    finally:
        runner.shutdown()


def test_sync_test_cases_prints_skip_and_ok_when_use_rich_false(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cases = _make_cases(tmp_path, ["short/cached", "short/fresh"])
    out_dir = tmp_path / "out_skip"
    cached_result = out_dir / "short" / "cached.result.json"
    cached_result.parent.mkdir(parents=True, exist_ok=True)
    cached_result.write_text('{"request": {}, "output": {}}', encoding="utf-8")

    runner = InferenceRunner(
        provider=_FakeProvider(),
        pipeline=_pipeline(),
        output_dir=out_dir,
        max_concurrent=1,
        force=False,
        use_rich=False,
    )
    try:
        summary = runner._run_test_cases_sync(cases, ProductType.EXTRACT, tmp_path)
        assert summary.skipped == 1
        assert summary.successful == 1
        out = capsys.readouterr().out
        assert "[1/2] skip short/cached (ok=0 fail=0 skip=1)" in out
        assert "[2/2] ok short/fresh" in out
    finally:
        runner.shutdown()


def test_sync_progress_context_stops_cleanly_on_keyboard_interrupt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cases = _make_cases(tmp_path, ["short/interrupt_doc"])
    runner = InferenceRunner(
        provider=_FakeProvider(),
        pipeline=_pipeline(),
        output_dir=tmp_path / "out_interrupt",
        max_concurrent=1,
        use_rich=True,
    )
    console = Console(force_terminal=True, record=True, width=120)
    runner.console = console

    created: list[Progress] = []
    orig_create = runner._create_sync_progress

    def _capture_progress() -> Progress:
        p = orig_create()
        created.append(p)
        return p

    monkeypatch.setattr(runner, "_create_sync_progress", _capture_progress)
    monkeypatch.setattr(
        runner,
        "_process_test_case",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(KeyboardInterrupt()),
    )
    try:
        with pytest.raises(KeyboardInterrupt):
            runner._run_test_cases_sync(cases, ProductType.EXTRACT, tmp_path)
        assert len(created) == 1
        assert created[0].live.is_started is False
    finally:
        runner.shutdown()


def test_renormalize_counts_unreadable_result_and_finishes_batch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = _FakeProvider()
    pipeline = _pipeline()
    monkeypatch.setattr(renormalize, "get_pipeline", lambda name: pipeline)
    monkeypatch.setattr(renormalize, "create_provider", lambda spec: provider)
    for name in ("blocked", "valid"):
        request = InferenceRequest(example_id=name, source_file_path=f"{name}.pdf", product_type=ProductType.EXTRACT)
        raw = provider.run_inference(pipeline, request)
        (tmp_path / f"{name}.raw.json").write_text(raw.model_dump_json(), encoding="utf-8")
    (tmp_path / "blocked.result.json").mkdir()

    assert renormalize.renormalize_results(tmp_path, pipeline.pipeline_name) == 1
    result = InferenceResult.model_validate_json((tmp_path / "valid.result.json").read_bytes())
    assert result.request.example_id == "valid"
