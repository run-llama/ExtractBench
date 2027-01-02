from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("pypdf", reason="dev and runners extras required; run: uv sync --extra dev --extra runners")

from extract_bench.inference.pipelines import get_pipeline
from extract_bench.inference.providers.base import ProviderConfigError
from extract_bench.inference.providers.extract import gemini_direct
from extract_bench.schemas.pipeline import PipelineSpec
from extract_bench.schemas.pipeline_io import InferenceRequest
from extract_bench.schemas.product import ProductType


def _pipeline(model: str = "gemini-3.6-flash", thinking_level: str | None = "medium") -> PipelineSpec:
    return PipelineSpec(
        pipeline_name=f"test_{model.replace('.', '_')}",
        provider_name="gemini_extract",
        product_type=ProductType.EXTRACT,
        config={"model": model, "additional_properties_false": True, "thinking_level": thinking_level},
    )


def _request(source_file_path: str) -> InferenceRequest:
    return InferenceRequest(
        example_id="example-1",
        source_file_path=source_file_path,
        product_type=ProductType.EXTRACT,
        schema_override={
            "type": "object",
            "properties": {"invoice_number": {"type": "string"}},
        },
    )


def _response(
    data: dict[str, Any] | None = None,
    finish_reason: str = "STOP",
) -> SimpleNamespace:
    payload = json.dumps(data if data is not None else {"invoice_number": "INV-001"})
    candidate = SimpleNamespace(
        finish_reason=SimpleNamespace(name=finish_reason),
        content=SimpleNamespace(parts=[SimpleNamespace(text=payload)]),
    )
    usage = SimpleNamespace(
        prompt_token_count=1000,
        candidates_token_count=200,
        thoughts_token_count=100,
        total_token_count=1300,
    )
    return SimpleNamespace(
        candidates=[candidate],
        text=payload,
        usage_metadata=usage,
    )


class _FakeModels:
    def __init__(self, response: Any | None = None, error: Exception | None = None):
        self.response = response or _response()
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def generate_content(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.response


class _FakeClient:
    def __init__(self, models: _FakeModels):
        self.models = models


def _patch_client(
    monkeypatch: pytest.MonkeyPatch,
    models: _FakeModels,
) -> None:
    fake_client = _FakeClient(models)

    from google import genai

    monkeypatch.setattr(genai, "Client", lambda **kwargs: fake_client)


def test_gemini_direct_init_raises_without_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GOOGLE_GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    with pytest.raises(ProviderConfigError, match="Gemini API key is required"):
        gemini_direct.GeminiDirectExtractProvider("gemini_extract")


def test_gemini_direct_returns_normalized_extract_output(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("GOOGLE_GEMINI_API_KEY", "test-key")
    fake_models = _FakeModels()
    _patch_client(monkeypatch, fake_models)

    img_path = tmp_path / "doc.png"
    img_path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 50)

    provider = gemini_direct.GeminiDirectExtractProvider(
        "gemini_extract",
        base_config={"model": "gemini-3.6-flash", "thinking_level": "medium"},
    )
    pipeline = _pipeline(model="gemini-3.6-flash", thinking_level="medium")
    request = _request(str(img_path))

    raw_result = provider.run_inference(pipeline, request)
    normalized = provider.normalize(raw_result)

    assert normalized.output.task_type == "extract"
    assert normalized.output.example_id == "example-1"
    assert normalized.output.extracted_data == {"invoice_number": "INV-001"}

    # Cost calculation: 1000 input tokens * $1.50/M + (200 output + 100 thinking) * $7.50/M
    # = 0.0015 + 0.00225 = 0.00375
    assert raw_result.raw_output["cost_usd"] == pytest.approx(0.00375)
    assert len(fake_models.calls) == 1
    call = fake_models.calls[0]
    assert call["model"] == "gemini-3.6-flash"
    thinking_level = call["config"].thinking_config.thinking_level
    assert getattr(thinking_level, "value", str(thinking_level)).upper() == "MEDIUM"


@pytest.mark.parametrize("explicit_limit", [None, 128])
def test_gemini_requests_only_explicit_output_limits(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    explicit_limit: int | None,
) -> None:
    models = _FakeModels()
    _patch_client(monkeypatch, models)
    pipeline = get_pipeline("gemini_3_6_flash_extract")
    config = {**pipeline.config, "api_key": "test"}
    if explicit_limit is not None:
        config["max_tokens"] = explicit_limit
    provider = gemini_direct.GeminiDirectExtractProvider(pipeline.provider_name, config)
    source = tmp_path / "example.pdf"
    source.touch()
    provider._call_api({}, source_path=source)
    request = models.calls[0]["config"].model_dump(exclude_unset=True)
    if explicit_limit is None:
        assert "max_output_tokens" not in request
    else:
        assert request["max_output_tokens"] == explicit_limit


def test_gemini_direct_schema_preparation() -> None:
    provider = gemini_direct.GeminiDirectExtractProvider(
        "gemini_extract",
        base_config={"api_key": "test-key", "additional_properties_false": True},
    )
    schema = {
        "type": "object",
        "properties": {"items": {"type": "array"}},
    }
    prepared = provider._prepare_schema(schema)
    assert prepared["additionalProperties"] is False


def test_missing_page_counter_preserves_paid_pdf_prediction(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _patch_client(monkeypatch, _FakeModels())
    monkeypatch.setitem(sys.modules, "pypdf", None)
    pdf = tmp_path / "invoice.pdf"
    pdf.touch()
    provider = gemini_direct.GeminiDirectExtractProvider("gemini_extract", {"api_key": "test"})
    result = provider.run_inference_normalized(_pipeline(), _request(str(pdf)))
    assert result.output.extracted_data == {"invoice_number": "INV-001"}
    assert result.raw_output["cost_usd"] > 0
    assert "cost_per_page_usd" not in result.raw_output


@pytest.mark.parametrize(
    ("pipeline_name", "prompt", "expected"),
    [
        ("gemini_3_1_pro_extract", 200_000, 0.3856),
        ("gemini_3_1_pro_extract", 200_001, 0.769404),
        ("gemini_3_6_flash_extract", 20_000, 0.01875),
        ("gemini_3_7_flash_extract", 20_000, 0.01875),
        ("gemini_3_8_flash_extract", 20_000, 0.01875),
    ],
)
def test_list_price_includes_cached_input_and_thinking_on_live_and_saved_results(
    pipeline_name: str,
    prompt: int,
    expected: float,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    response = _response()
    response.usage_metadata.prompt_token_count = prompt
    response.usage_metadata.cached_content_token_count = 10_000
    response.usage_metadata.total_token_count = prompt + 300
    _patch_client(monkeypatch, _FakeModels(response))
    pipeline = get_pipeline(pipeline_name)
    provider = gemini_direct.GeminiDirectExtractProvider(pipeline.provider_name, {**pipeline.config, "api_key": "test"})
    image = tmp_path / "document.png"
    image.write_bytes(b"image")
    raw = provider.run_inference(pipeline, _request(str(image))).raw_output
    assert raw["cost_usd"] == pytest.approx(expected)
    assert provider.repriced_output({**raw, "cost_usd": 0}) == raw


@pytest.mark.parametrize("model", ["gemini-4-neon-high", "gemini-4-argon", "gemini-4-hydrogen"])
def test_direct_gemini_replay_matches_cli_cache_and_thinking(model: str) -> None:
    from extract_bench.inference.agents.meter import Meter
    from extract_bench.utils.model_prices import PricePlan

    provider = gemini_direct.GeminiDirectExtractProvider("gemini_extract", {"api_key": "fixture", "model": model})
    usage = {"input_tokens": 1000, "cached_input_tokens": 500, "thinking_tokens": 70, "output_tokens": 30}
    replay = provider.repriced_output({"usage": usage, "cost_usd": 0.0})
    charge = Meter(PricePlan({})).charge({"input": 500, "cached": 500, "output": 100}, model=model)
    assert replay["cost_usd"] == pytest.approx(charge["cost_usd"])


def test_unpriced_gemini_variant_does_not_report_complete_cost() -> None:
    provider = gemini_direct.GeminiDirectExtractProvider(
        "gemini_extract", {"api_key": "fixture", "model": "gemini-3.8-flash-tts"}
    )
    replay = provider.repriced_output({"usage": {"input_tokens": 100, "output_tokens": 10}, "_cost_complete": True})
    assert replay["cost_usd"] is None
    assert replay["_cost_complete"] is False
