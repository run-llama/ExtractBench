"""Paid malformed responses must retain their bill before validation rejects them."""

from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

pytest.importorskip("pypdf", reason="dev and runners extras required")

from extract_bench.inference.cost_accounting import AttemptCost, record_response_cost
from extract_bench.inference.cost_contract import (
    COMPLETE,
    COMPONENT_ID,
    COST_ACCOUNTING,
    COST_ATTEMPT_EVENT,
    COST_COMPONENT_EVENT,
    COST_USD,
    KNOWN_COST_USD,
    RAW_COST_COMPLETE,
)
from extract_bench.inference.events import bind_provider_event_sink
from extract_bench.inference.providers.base import Provider, ProviderError, ProviderPermanentError
from extract_bench.inference.providers.extract.anthropic_direct import AnthropicDirectExtractProvider
from extract_bench.inference.providers.extract.chat_extract import ChatExtractProvider
from extract_bench.inference.providers.extract.deepseek_oneshot_extract import DeepSeekPDFExtractProvider
from extract_bench.inference.providers.extract.gemini_direct import GeminiDirectExtractProvider
from extract_bench.inference.providers.extract.glm_zai_extract import GLMZaiExtractProvider
from extract_bench.inference.providers.extract.kimi_extract import KimiMoonshotExtractProvider
from extract_bench.inference.providers.extract.openai_responses import OpenAIResponsesExtractProvider


def _use_response(provider: Any, response: SimpleNamespace, chat_stream: Any) -> Mock:
    api = Mock(return_value=chat_stream(response) if isinstance(provider, ChatExtractProvider) else response)
    provider._client = SimpleNamespace(
        messages=SimpleNamespace(create=api),
        responses=SimpleNamespace(create=api),
        models=SimpleNamespace(generate_content=api),
        chat=SimpleNamespace(completions=SimpleNamespace(create=api)),
    )
    provider._build_file_blocks = lambda path: []
    return api


@pytest.fixture
def source_image(tmp_path: Path) -> Path:
    source = tmp_path / "document.png"
    source.write_bytes(b"document")
    return source


def _request(provider: Provider, source_image: Path, schema: dict[str, Any]) -> dict[str, Any]:
    if isinstance(
        provider, (AnthropicDirectExtractProvider, GeminiDirectExtractProvider, OpenAIResponsesExtractProvider)
    ):
        return provider._call_api(schema, source_path=source_image)
    assert isinstance(provider, ChatExtractProvider)
    return provider._call_api(schema, source_image)


@pytest.mark.parametrize(
    "provider_class",
    [
        AnthropicDirectExtractProvider,
        GeminiDirectExtractProvider,
        OpenAIResponsesExtractProvider,
        GLMZaiExtractProvider,
        DeepSeekPDFExtractProvider,
    ],
)
def test_truncated_answer_keeps_completed_fields_from_one_call(
    provider_class: type[Provider],
    chat_stream: Any,
    source_image: Path,
) -> None:
    provider = provider_class("test", {"api_key": "test"})
    content = '{"first":"retained","second":'
    response = SimpleNamespace(
        stop_reason="max_tokens",
        content=[SimpleNamespace(type="text", text=content)],
        output_text=content,
        text=content,
        incomplete_details=SimpleNamespace(reason="max_output_tokens"),
        choices=[SimpleNamespace(finish_reason="length", message=SimpleNamespace(content=content))],
        candidates=[SimpleNamespace(finish_reason="MAX_TOKENS")],
        usage=None,
        usage_metadata=None,
    )
    api = _use_response(provider, response, chat_stream)
    result = _request(provider, source_image, {"type": "object", "properties": {"first": {"type": "string"}}})
    assert result["data"] == {"first": "retained"}
    assert result["truncated"] and result["json_repaired"]
    assert api.call_count == 1


@pytest.mark.parametrize(
    "provider_class",
    [
        AnthropicDirectExtractProvider,
        GeminiDirectExtractProvider,
        OpenAIResponsesExtractProvider,
        GLMZaiExtractProvider,
        DeepSeekPDFExtractProvider,
        KimiMoonshotExtractProvider,
    ],
)
@pytest.mark.parametrize("reported_tokens", [None, 0, 120])
def test_paid_invalid_response_preserves_cost_and_missing_usage_stays_unknown(
    provider_class: type[Provider],
    source_image: Path,
    reported_tokens: int | None,
    chat_stream: Any,
) -> None:
    provider = provider_class("test", {"api_key": "test", "input_price_per_1m": 1, "output_price_per_1m": 1})
    response = SimpleNamespace(
        id="sdk-response",
        response_id="sdk-response",
        stop_reason="max_tokens",
        output_text="not json",
        text="not json",
        choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content="not json"))],
        candidates=[SimpleNamespace(finish_reason="MAX_TOKENS")],
        usage=None
        if reported_tokens is None
        else SimpleNamespace(
            input_tokens=reported_tokens,
            prompt_tokens=reported_tokens,
            output_tokens=0,
            completion_tokens=0,
            total_tokens=reported_tokens,
        ),
        usage_metadata=None
        if reported_tokens is None
        else SimpleNamespace(prompt_token_count=reported_tokens, candidates_token_count=0),
    )
    api = _use_response(provider, response, chat_stream)
    events = []
    schema = {"type": "object", "properties": {"answer": {"type": "string"}}}
    with bind_provider_event_sink(lambda event, payload: events.append((event, payload))):
        with pytest.raises(ProviderError) as failure:
            _request(provider, source_image, schema)
    assert api.call_count == 1
    assert failure.value.debug_payload is not None
    snapshot = failure.value.debug_payload[COST_ACCOUNTING]
    components = [payload for event, payload in events if event == COST_COMPONENT_EVENT]
    assert len(components) == 1
    assert components[0][COMPONENT_ID] == "test/sdk-response"
    assert components[0][COST_USD] == snapshot[KNOWN_COST_USD]
    assert components[0][COMPLETE] is snapshot[COMPLETE]
    accounting = AttemptCost()
    for event, payload in events:
        accounting.observe(event, payload)
    assert accounting.complete is False
    accounting.observe(COST_ATTEMPT_EVENT, snapshot)
    assert accounting.known_cost_usd == snapshot[KNOWN_COST_USD]
    assert accounting.complete is snapshot[COMPLETE]
    if reported_tokens is None:
        assert snapshot[KNOWN_COST_USD] is None
        assert snapshot[COMPLETE] is False
    else:
        assert snapshot[KNOWN_COST_USD] == pytest.approx(reported_tokens / 1_000_000)
        assert snapshot[COMPLETE] is True


@pytest.mark.parametrize("failed_cost", [None, 0.0, 0.5])
@pytest.mark.parametrize("both_fail", [False, True])
def test_collaboration_retains_failed_stage_bill_and_marks_unknown_stage_incomplete(
    monkeypatch: pytest.MonkeyPatch,
    failed_cost: float | None,
    both_fail: bool,
) -> None:
    from extract_bench.inference.providers.extract.collaborative_direct import CollaborativeDirectExtractProvider
    from extract_bench.schemas.pipeline import PipelineSpec
    from extract_bench.schemas.pipeline_io import InferenceRequest, RawInferenceResult
    from extract_bench.schemas.product import ProductType

    stage = {"provider_name": "fake", "config": {}}
    provider = CollaborativeDirectExtractProvider(
        "collaborative_extract",
        {
            "first_stage": {**stage, "pipeline_name": "first"},
            "second_stage": {**stage, "pipeline_name": "second"},
        },
    )
    pipeline = PipelineSpec(
        pipeline_name="test", provider_name="collaborative_extract", product_type=ProductType.EXTRACT
    )
    request = InferenceRequest(
        example_id="test",
        source_file_path="unused.pdf",
        product_type=ProductType.EXTRACT,
        schema_override={"type": "object"},
    )

    accounting = AttemptCost()

    def run_stage(stage: PipelineSpec, request: InferenceRequest) -> RawInferenceResult:
        assert accounting.complete is False
        amount = 0.25 if stage.pipeline_name == "first" else failed_cost
        record_response_cost(amount, {}, component_id=stage.pipeline_name)
        if both_fail or stage.pipeline_name == "second":
            raise ProviderPermanentError(
                "invalid output",
                debug_payload={
                    COST_ACCOUNTING: {
                        KNOWN_COST_USD: amount,
                        COMPLETE: amount is not None,
                    }
                },
            )
        return RawInferenceResult(
            request=request,
            pipeline=stage,
            pipeline_name=stage.pipeline_name,
            product_type=ProductType.EXTRACT,
            raw_output={"data": {"answer": 1}, COST_USD: amount},
            started_at=datetime.now(UTC),
            completed_at=datetime.now(UTC),
            latency_in_ms=1,
        )

    monkeypatch.setattr(provider, "_run_stage", run_stage)
    expected = 0.25 + (failed_cost if failed_cost is not None else 0)
    with bind_provider_event_sink(accounting.observe):
        if both_fail:
            with pytest.raises(ProviderError) as failure:
                provider.run_inference(pipeline, request)
            assert failure.value.debug_payload is not None
            snapshot = failure.value.debug_payload[COST_ACCOUNTING]
        else:
            raw = provider.run_inference(pipeline, request).raw_output
            assert raw["data"] == {"answer": 1}
            snapshot = {KNOWN_COST_USD: raw[COST_USD], COMPLETE: raw[RAW_COST_COMPLETE]}
    assert accounting.complete is False
    accounting.observe(COST_ATTEMPT_EVENT, snapshot)
    assert accounting.known_cost_usd == expected
    assert accounting.complete is (failed_cost is not None)


@pytest.mark.parametrize("counters", [{}, {"prompt_token_count": 120}, {"candidates_token_count": 120}])
def test_partial_gemini_sdk_usage_keeps_known_subtotal_incomplete(
    source_image: Path,
    counters: dict[str, int],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from google.genai import types

    provider = GeminiDirectExtractProvider(
        "gemini_extract",
        {"api_key": "test", "input_price_per_1m": 1, "output_price_per_1m": 1},
    )
    response = SimpleNamespace(
        usage_metadata=types.GenerateContentResponseUsageMetadata.model_validate(counters),
        candidates=[SimpleNamespace(finish_reason="MAX_TOKENS")],
    )
    monkeypatch.setattr(provider._client.models, "generate_content", Mock(return_value=response))
    with pytest.raises(ProviderError) as failure:
        provider._call_api({"type": "object"}, source_path=source_image)
    assert failure.value.debug_payload is not None
    snapshot = failure.value.debug_payload[COST_ACCOUNTING]
    assert snapshot[COMPLETE] is False
    if len(counters) == 0:
        assert snapshot[KNOWN_COST_USD] is None
    else:
        assert snapshot[KNOWN_COST_USD] == pytest.approx(0.00012)


def test_deepseek_scores_wrong_keys_from_first_completion(chat_stream, source_image: Path) -> None:
    provider = DeepSeekPDFExtractProvider("test", {"api_key": "test"})
    response = SimpleNamespace(
        choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content='{"type":"json_object"}'))]
    )
    api = _use_response(provider, response, chat_stream)
    raw = _request(provider, source_image, {"type": "object", "properties": {"amount": {"type": "number"}}})
    assert raw["data"] == {"type": "json_object"}
    assert api.call_count == 1
