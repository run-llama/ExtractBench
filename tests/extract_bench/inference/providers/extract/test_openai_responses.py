from __future__ import annotations

from copy import deepcopy
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("openai", reason="dev and runners extras required; run: uv sync --extra dev --extra runners")

import httpx2 as httpx
from openai import APIStatusError

from extract_bench.data.pdf_preflight import PDF_PREFLIGHT_METADATA
from extract_bench.evaluation.stats import build_operational_stats
from extract_bench.inference import renormalize
from extract_bench.inference.providers.extract import openai_responses
from extract_bench.schemas.pipeline import PipelineSpec
from extract_bench.schemas.pipeline_io import InferenceRequest, InferenceResult, RawInferenceResult
from extract_bench.schemas.product import ProductType


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("gpt-4.1-mini-2025-04-14", 0.00056),
        ("gpt-5-nano-2025-08-07", 0.00009),
        ("gpt-5.4-nano-2026-03-17", 0.000325),
    ],
)
def test_replay_resolves_dated_responses_models(model: str, expected: float) -> None:
    provider = openai_responses.OpenAIResponsesExtractProvider("openai_extract", {"model": model, "api_key": "fixture"})
    replay = provider.repriced_output({"usage": {"input_tokens": 1000, "output_tokens": 100}})
    assert replay["cost_usd"] == pytest.approx(expected)


def test_every_registered_openai_extract_pipeline_has_a_pricing_row() -> None:
    from extract_bench.inference.pipelines import get_pipeline, list_pipelines
    from extract_bench.utils.model_prices import openai_plan

    provider_cls = openai_responses.OpenAIResponsesExtractProvider
    unpriced = []
    for name in list_pipelines():
        spec = get_pipeline(name)
        if spec.provider_name != "openai_extract":
            continue
        config = spec.config or {}
        if "input_price_per_1m" in config and "output_price_per_1m" in config:
            continue
        model = config.get("model", provider_cls.DEFAULT_MODEL)
        if openai_plan(model) is None:
            unpriced.append(f"{name} (model={model})")

    assert not unpriced, "openai_extract pipelines whose model has no pricing row: " + ", ".join(unpriced)


class _FakeResponses:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return SimpleNamespace(
            output_text='{"invoice_number": "INV-001"}',
            usage=SimpleNamespace(input_tokens=1000, output_tokens=200, total_tokens=1200),
        )


class _FakeFiles:
    def __init__(self) -> None:
        self.created: list[Any] = []

    def create(self, **kwargs: Any) -> Any:
        self.created.append(kwargs)
        return SimpleNamespace(id="file-123")

    def delete(self, file_id: str, **kwargs: Any) -> None:
        pass


@pytest.mark.parametrize(
    ("base_url", "reject_original", "uploads"),
    [
        (None, False, ("document.pdf",)),
        ("https://api.openai.com/v1", False, ("document.pdf",)),
        ("http://gateway.invalid/openai/v1", False, ("original.pdf",)),
        ("http://gateway.invalid/openai/v1", True, ("original.pdf", "document.pdf")),
    ],
)
def test_openai_gateway_uses_prepared_pdf_only_after_upload_rejection(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    base_url: str | None,
    reject_original: bool,
    uploads: tuple[str, ...],
) -> None:
    if base_url is None:
        monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    else:
        monkeypatch.setenv("OPENAI_BASE_URL", base_url)
    pikepdf = pytest.importorskip("pikepdf", reason="PDF preparation dependencies required")
    source = tmp_path / "original.pdf"
    with pikepdf.Pdf.new() as pdf:
        for _ in range(2):
            page = pdf.add_blank_page(page_size=(72, 72))
            page.Contents = pikepdf.Stream(pdf, b"q Q\n" * 4000)
        pdf.save(source, compress_streams=False)
    monkeypatch.setattr(openai_responses, "FIFTY_MB", source.stat().st_size // 2)

    class Files(_FakeFiles):
        def create(self, **kwargs: Any) -> Any:
            result = super().create(**kwargs)
            if reject_original and Path(kwargs["file"].name) == source:
                response = httpx.Response(413, request=httpx.Request("POST", "http://gateway.invalid/openai/v1/files"))
                raise APIStatusError("Payload too large", response=response, body=None)
            return result

    files = Files()
    monkeypatch.setattr(
        openai_responses,
        "OpenAI",
        lambda **_: SimpleNamespace(responses=_FakeResponses(), files=files),
    )
    pipeline = PipelineSpec(
        pipeline_name="preflight",
        provider_name="openai_extract",
        product_type=ProductType.EXTRACT,
        config={"api_key": "test"},
    )
    provider = openai_responses.OpenAIResponsesExtractProvider(pipeline.provider_name, pipeline.config)
    raw = provider.run_inference(
        pipeline,
        InferenceRequest(
            example_id="invoice",
            source_file_path=str(source),
            product_type=ProductType.EXTRACT,
            schema_override={"type": "object", "properties": {"invoice_number": {"type": "string"}}},
        ),
    )

    assert tuple(Path(upload["file"].name).name for upload in files.created) == uploads
    assert (PDF_PREFLIGHT_METADATA in raw.raw_output) is ("document.pdf" in uploads)
    if reject_original:
        assert raw.raw_output["pages_truncated"] == 0
        assert raw.raw_output.get("truncated", False) is False


class _FakeParseSource:
    def __init__(self, parsed: Any):
        self.parsed = parsed
        self.requests: list[InferenceRequest] = []

    def parse(self, request: InferenceRequest) -> Any:
        self.requests.append(request)
        return self.parsed


def test_recompute_cost_reprices_a_saved_run_from_its_recorded_usage(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A stale run must be fixable by re-normalizing, not only by re-running inference.

    The GPT-5.6 one-shot pipelines ran while their model had no pricing row and
    recorded cost_usd 0.00. Cost is derived from usage and the pricing table, so
    correcting the table and re-running `extract-bench inference renormalize --force`
    re-prices those runs; evaluation reads the cost off the normalized result.
    """
    monkeypatch.setattr(openai_responses, "OpenAI", lambda **kwargs: SimpleNamespace())
    provider = openai_responses.OpenAIResponsesExtractProvider(
        "openai_extract", {"api_key": "test-key", "model": "gpt-5.6-terra"}
    )
    pipeline = PipelineSpec(
        pipeline_name="openai_gpt_5_6_terra_extract",
        provider_name="openai_extract",
        product_type=ProductType.EXTRACT,
        config={"model": "gpt-5.6-terra"},
    )
    request = InferenceRequest(
        example_id="example-1",
        source_file_path="/nonexistent/invoice.pdf",
        product_type=ProductType.EXTRACT,
    )
    # As written to .raw.json by the unpriced run.
    raw_result = RawInferenceResult(
        request=request,
        pipeline=pipeline,
        pipeline_name=pipeline.pipeline_name,
        product_type=ProductType.EXTRACT,
        raw_output={
            "data": {"invoice_number": "INV-001"},
            "usage": {"input_tokens": 20_000, "output_tokens": 1_000, "total_tokens": 21_000},
            "num_pages": 4,
            "cost_usd": 0.0,
            "cost_per_page_usd": 0.0,
            "_config": {"input_price_per_1m": 0.0, "output_price_per_1m": 0.0},
        },
        started_at=datetime(2026, 8, 19, 12, 0, 0),
        completed_at=datetime(2026, 8, 19, 12, 0, 30),
        latency_in_ms=30_000,
    )

    monkeypatch.setattr(renormalize, "get_pipeline", lambda name: pipeline)
    monkeypatch.setattr(renormalize, "create_provider", lambda spec: provider)
    raw_file = tmp_path / "example-1.raw.json"
    raw_file.write_text(raw_result.model_dump_json(), encoding="utf-8")
    assert renormalize.renormalize_results(tmp_path, pipeline.pipeline_name) == 0
    result = InferenceResult.model_validate_json((tmp_path / "example-1.result.json").read_bytes())

    expected = (20_000 * 2.00 + 1_000 * 12.00) / 1_000_000
    assert result.raw_output["cost_usd"] == pytest.approx(expected)
    assert result.raw_output["cost_per_page_usd"] == pytest.approx(expected / 4)
    # The recorded rates move with the cost they explain.
    assert result.raw_output["_config"]["input_price_per_1m"] == 2.00
    assert result.raw_output["_config"]["output_price_per_1m"] == 12.00
    # Cost lands where evaluation/stats.py reads it.
    stats = {stat.name: stat.value for stat in build_operational_stats(result)}
    assert stats["cost_usd"] == pytest.approx(expected)


def test_recompute_cost_leaves_cost_alone_when_a_raw_artifact_has_no_usage(monkeypatch: pytest.MonkeyPatch) -> None:
    """Re-pricing an artifact that predates token accounting would zero a real number."""
    monkeypatch.setattr(openai_responses, "OpenAI", lambda **kwargs: SimpleNamespace())
    provider = openai_responses.OpenAIResponsesExtractProvider(
        "openai_extract", {"api_key": "test-key", "model": "gpt-5.6-terra"}
    )
    raw = {"data": {}, "cost_usd": 1.23}
    assert provider.repriced_output(raw) == {"data": {}, "cost_usd": 1.23}


def test_repricing_preserves_original_cost_and_nested_configuration(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(openai_responses, "OpenAI", lambda **kwargs: SimpleNamespace())
    provider = openai_responses.OpenAIResponsesExtractProvider(
        "openai_extract",
        {"api_key": "test-key", "model": "gpt-5.6-terra"},
    )
    raw = {
        "usage": {"input_tokens": 1_000_000, "output_tokens": 0},
        "parse_cost_usd": 1.5,
        "cost_usd": 1.5,
        "_config": {"input_mode": "parsed_text", "input_price_per_1m": 0.0},
    }
    original = deepcopy(raw)
    repriced = provider.repriced_output(raw)
    assert raw == original
    assert repriced["extract_cost_usd"] == 4.0
    assert repriced["cost_usd"] == 5.5
    assert repriced["_config"] == {
        "input_mode": "parsed_text",
        "input_price_per_1m": 4.0,
        "output_price_per_1m": 18.0,
    }
    assert provider.repriced_output(repriced) == repriced


@pytest.mark.parametrize(
    "prompt,expected",
    [(272_000, 0.625), (272_001, 1.200004)],
)
def test_sol_tier_counts_cached_tokens_and_prices_the_entire_request(
    prompt: int,
    expected: float,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(openai_responses, "OpenAI", lambda **kwargs: SimpleNamespace())
    provider = openai_responses.OpenAIResponsesExtractProvider(
        "openai_extract",
        {"api_key": "test", "model": "gpt-6.1-sol"},
    )
    raw = {
        "usage": {"input_tokens": prompt, "cached_input_tokens": 10_000, "output_tokens": 10_000},
        "num_pages": 2,
        "_config": {},
    }
    result = provider.repriced_output(raw)
    assert result["cost_usd"] == pytest.approx(expected)
    assert result["cost_per_page_usd"] == pytest.approx(expected / 2)
    assert provider.repriced_output(result) == result


def test_inconsistent_cache_count_cannot_create_a_negative_charge(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(openai_responses, "OpenAI", lambda **kwargs: SimpleNamespace())
    provider = openai_responses.OpenAIResponsesExtractProvider(
        "openai_extract",
        {"api_key": "test", "model": "gpt-6.1-sol"},
    )
    result = provider.repriced_output(
        {"usage": {"input_tokens": 100, "cached_input_tokens": 200, "output_tokens": 1}},
    )
    assert result["cost_usd"] is None
    assert result["_cost_complete"] is False


@pytest.mark.parametrize("prompt,multiplier", [(272_000, 1.0), (272_001, 2.0)])
def test_cache_writes_are_a_subset_of_input_at_both_lifetimes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    prompt: int,
    multiplier: float,
) -> None:
    usage = SimpleNamespace(
        input_tokens=prompt,
        output_tokens=0,
        input_tokens_details=SimpleNamespace(
            cached_tokens=50_000,
            cache_write_tokens=150_000,
            cache_write_tokens_details=SimpleNamespace(ttl_30m_tokens=100_000, ttl_12h_tokens=50_000),
        ),
    )
    response = SimpleNamespace(output_text="{}", usage=usage)
    client = SimpleNamespace(responses=SimpleNamespace(create=lambda **kwargs: response), files=_FakeFiles())
    monkeypatch.setattr(openai_responses, "OpenAI", lambda **kwargs: client)
    provider = openai_responses.OpenAIResponsesExtractProvider(
        "openai_extract",
        {"api_key": "test", "model": "gpt-6-astra"},
    )
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.7")
    raw = provider._call_api({}, source_path=pdf)
    expected = ((prompt - 200_000) * 10 + 50_000 + 100_000 * 12.5 + 50_000 * 25) * multiplier / 1e6
    assert raw["cost_usd"] == pytest.approx(expected)
    assert provider.repriced_output({**raw, "cost_usd": 0})["cost_usd"] == pytest.approx(expected)


def test_direct_replay_matches_agent_rates_for_every_standard_model() -> None:
    from extract_bench.inference.agents.meter import Meter
    from extract_bench.utils.model_prices import OPENAI_STANDARD_PER_M, codex_plan

    for model in OPENAI_STANDARD_PER_M:
        provider = openai_responses.OpenAIResponsesExtractProvider(
            "openai_extract", {"model": model, "api_key": "fixture"}
        )
        for prompt in (272_000, 272_001):
            usage = {"input_tokens": prompt, "cached_input_tokens": 500, "output_tokens": 100}
            replay = provider.repriced_output({"usage": usage, "num_pages": 2, "cost_usd": 0.0})
            meter = Meter(codex_plan("codex_code_extract", model, {}))
            charge = meter.charge({"input": prompt - 500, "cached": 500, "output": 100})
            assert replay["cost_usd"] == pytest.approx(charge["cost_usd"]), (model, prompt)
            assert replay["cost_per_page_usd"] == pytest.approx(charge["cost_usd"] / 2)


def test_unlisted_endpoint_needs_explicit_rates_to_report_complete_cost() -> None:
    config = {"model": "gpt-5.4-unlisted", "api_key": "fixture"}
    raw = {
        "usage": {"input_tokens": 1000, "output_tokens": 100, "cached_input_tokens": 500},
        "num_pages": 2,
        "_cost_complete": True,
    }
    provider = openai_responses.OpenAIResponsesExtractProvider("openai_extract", config)
    unknown = provider.repriced_output(raw)
    assert unknown["cost_usd"] is None
    assert unknown["_cost_complete"] is False
    priced = openai_responses.OpenAIResponsesExtractProvider(
        "openai_extract", {**config, "input_price_per_1m": 2, "output_price_per_1m": 10}
    )
    assert priced.repriced_output(raw)["cost_usd"] == pytest.approx(0.003)
